"""Transformer world model on the aggregate state (B1).

A causal transformer over tokens [y_t, u_{t+1}] predicts a diagonal Gaussian
for y_{t+1} (symlog space). Rollouts are autoregressive with a sliding context.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .common import Y_DIM, U_DIM, symlog, symexp, Standardizer, make_windows, outcomes_from_y, HURDLE_DIMS, hurdle_nll, hurdle_sample


@dataclass
class TWMConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    seq_len: int = 48
    batch: int = 32
    steps: int = 1500
    lr: float = 5e-4
    seed: int = 0


class TransformerWM(nn.Module):
    def __init__(self, cfg: TWMConfig):
        super().__init__()
        self.cfg = cfg
        self.inp = nn.Linear(Y_DIM + U_DIM, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(1, 512, cfg.d_model))
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, 4 * cfg.d_model, dropout=0.0, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers)
        self.head = nn.Linear(cfg.d_model, 2 * Y_DIM + len(HURDLE_DIMS))
        self.zero_level = torch.zeros(len(HURDLE_DIMS))

    def forward(self, y, u_next):
        """y: [B, L, Y], u_next: [B, L, U] (inputs of the step being predicted). Returns mean, log_sigma of y_{t+1}."""
        L = y.shape[1]
        h = self.inp(torch.cat([y, u_next], -1)) + self.pos[:, :L]
        mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)
        h = self.enc(h, mask=mask)
        out = self.head(h)
        return out[..., :Y_DIM], out[..., Y_DIM: 2 * Y_DIM].clamp(-7, 3), out[..., 2 * Y_DIM:]

    def nll(self, y, u, is_zero):
        mean, ls, logit_pos = self(y[:, :-1], u[:, 1:])
        return hurdle_nll(mean, ls, logit_pos, y[:, 1:], is_zero[:, 1:]).mean()


class TransformerBaseline:
    name = "transformer"

    def __init__(self, cfg: TWMConfig = TWMConfig()):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = TransformerWM(cfg)
        self.std = None

    def fit(self, series: list, verbose: bool = False, val_series: list | None = None):
        y_all = np.concatenate([s[0] for s in series]); u_all = np.concatenate([s[1] for s in series])
        self.std = Standardizer(symlog(y_all), u_all)
        ys, us = [], []
        for y, u in series:
            a, b = make_windows(self.std.y(symlog(y)), self.std.u(u), self.cfg.seq_len)
            ys.append(a); us.append(b)
        Y, U = torch.tensor(np.concatenate(ys)), torch.tensor(np.concatenate(us))
        Z = torch.tensor(self.std.is_zero(Y.numpy()))
        self.model.zero_level = self.std.zero_level
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed)
        Yv = Uv = Zv = None
        if val_series:
            a = [make_windows(self.std.y(symlog(y)), self.std.u(u), self.cfg.seq_len) for y, u in val_series]
            Yv, Uv = torch.tensor(np.concatenate([x[0] for x in a])), torch.tensor(np.concatenate([x[1] for x in a]))
            Zv = torch.tensor(self.std.is_zero(Yv.numpy()))
        best, best_state = np.inf, None
        self.val_history = []
        for step in range(self.cfg.steps):
            idx = rng.choice(len(Y), min(self.cfg.batch, len(Y)), replace=False)
            loss = self.model.nll(Y[idx], U[idx], Z[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(), 10.0); opt.step()
            if verbose and step % 200 == 0:
                print(f"transformer step {step} nll {float(loss):.3f}")
            if Yv is not None and (step % 100 == 99 or step == self.cfg.steps - 1):
                with torch.no_grad():
                    vnll = self.model.nll(Yv, Uv, Zv)
                self.val_history.append((step, float(vnll)))
                if float(vnll) < best:
                    best, best_state = float(vnll), {k: v.clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.val_nll = best if Yv is not None else None
        return self

    @torch.no_grad()
    def _rollout(self, y_ctx, u_ctx, u_future, n_samples, seed):
        gen = torch.Generator().manual_seed(seed)
        L = self.cfg.seq_len
        yc = torch.tensor(self.std.y(symlog(y_ctx)), dtype=torch.float32)
        uc = torch.tensor(self.std.u(u_ctx), dtype=torch.float32)
        uf = torch.tensor(self.std.u(u_future), dtype=torch.float32)
        out = []
        for s in range(n_samples):
            ys, us = list(yc[-L:]), list(uc[-L:])
            traj = []
            for t in range(uf.shape[0]):
                y_in = torch.stack(ys[-L:])[None]; u_in = torch.cat([torch.stack(us[-L:])[1:], uf[t: t + 1]])[None]
                mean, ls, lp = self.model(y_in, u_in)
                y_next = hurdle_sample(mean[0, -1], ls[0, -1], lp[0, -1], self.model.zero_level, gen)
                y_next = torch.maximum(torch.minimum(y_next, torch.tensor(self.std.hi, dtype=torch.float32)), torch.tensor(self.std.lo, dtype=torch.float32))
                ys.append(y_next); us.append(uf[t]); traj.append(y_next)
            out.append(torch.stack(traj).numpy())
        return np.array(out)

    def predict_outcomes(self, y_ctx, u_ctx, u_future, debt0, n_samples=50, seed=0):
        traj = self._rollout(y_ctx, u_ctx, u_future, n_samples, seed)
        return np.array([outcomes_from_y(symexp(self.std.y_inv(traj[s])), debt0) for s in range(n_samples)])

    def sample_series(self, y_ctx, u_ctx, u_future, n_samples=20, seed=0):
        traj = self._rollout(y_ctx, u_ctx, u_future, n_samples, seed)
        return np.array([symexp(self.std.y_inv(traj[s])) for s in range(n_samples)])
