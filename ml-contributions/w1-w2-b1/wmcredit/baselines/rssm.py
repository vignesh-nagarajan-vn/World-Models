"""DreamerV3-style recurrent world model (RSSM) on the aggregate state (B1).

Scaled down to the aggregate series: a GRU deterministic state h_t, a
categorical stochastic state z_t (G groups x C classes, 1% unimix), an
encoder MLP on the aggregate observation, a Gaussian decoder on the symlog of
the observation, KL balancing (dyn 0.5, rep 0.1) with free bits 1 nat, as in
Hafner et al. (2023/2025). Conditioning inputs u_t (exogenous inputs and
protocol parameters) play the role of actions. Rollouts sample z from the
prior ("imagination"). It sees only aggregates, so by M1 Proposition 4 it
cannot distinguish books with the same aggregates and different cascades.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Y_DIM, U_DIM, symlog, symexp, Standardizer, make_windows, outcomes_from_y, HURDLE_DIMS, hurdle_nll, hurdle_sample


@dataclass
class RSSMConfig:
    hidden: int = 128
    groups: int = 8
    classes: int = 8
    embed: int = 64
    seq_len: int = 48
    batch: int = 32
    steps: int = 1500
    lr: float = 1e-3
    free_bits: float = 1.0
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    unimix: float = 0.01
    seed: int = 0


class RSSM(nn.Module):
    def __init__(self, cfg: RSSMConfig):
        super().__init__()
        self.cfg = cfg
        H, G, C, E = cfg.hidden, cfg.groups, cfg.classes, cfg.embed
        self.zdim = G * C
        self.enc = nn.Sequential(nn.Linear(Y_DIM, E), nn.SiLU(), nn.Linear(E, E), nn.SiLU())
        self.gru = nn.GRUCell(self.zdim + U_DIM, H)
        self.prior = nn.Sequential(nn.Linear(H, E), nn.SiLU(), nn.Linear(E, self.zdim))
        self.post = nn.Sequential(nn.Linear(H + E, E), nn.SiLU(), nn.Linear(E, self.zdim))
        self.dec = nn.Sequential(nn.Linear(H + self.zdim, E), nn.SiLU(), nn.Linear(E, Y_DIM + len(HURDLE_DIMS)))
        self.log_sigma = nn.Parameter(torch.zeros(Y_DIM))
        self.zero_level = torch.zeros(len(HURDLE_DIMS))

    def _dist(self, logits):
        G, C = self.cfg.groups, self.cfg.classes
        logits = logits.view(-1, G, C)
        p = F.softmax(logits, -1)
        p = (1 - self.cfg.unimix) * p + self.cfg.unimix / C
        return p

    def _sample(self, p, gen=None):
        C = p.shape[-1]
        idx = torch.multinomial(p.reshape(-1, C), 1, generator=gen).view(p.shape[0], -1)
        oh = F.one_hot(idx, self.cfg.classes).float()
        return (oh + p - p.detach()).view(p.shape[0], -1)       # straight-through

    @staticmethod
    def _kl(p, q):
        return (p * (torch.log(p + 1e-8) - torch.log(q + 1e-8))).sum(-1).sum(-1)

    def loss(self, y, u, is_zero):
        """y, u: [B, L+1, .] standardized; the model predicts y_{t} given h_t."""
        B, L1, _ = y.shape
        h = torch.zeros(B, self.cfg.hidden)
        z = torch.zeros(B, self.zdim)
        nll = kl_dyn = kl_rep = 0.0
        for t in range(L1):
            h = self.gru(torch.cat([z, u[:, t]], -1), h)
            pri = self._dist(self.prior(h))
            e = self.enc(y[:, t])
            pos = self._dist(self.post(torch.cat([h, e], -1)))
            z = self._sample(pos)
            out = self.dec(torch.cat([h, z], -1))
            mean, logit_pos = out[..., :Y_DIM], out[..., Y_DIM:]
            nll = nll + hurdle_nll(mean, self.log_sigma, logit_pos, y[:, t], is_zero[:, t]).mean()
            kl_dyn = kl_dyn + torch.clamp(self._kl(pos.detach(), pri), min=self.cfg.free_bits).mean()
            kl_rep = kl_rep + torch.clamp(self._kl(pos, pri.detach()), min=self.cfg.free_bits).mean()
        return (nll + self.cfg.dyn_scale * kl_dyn + self.cfg.rep_scale * kl_rep) / L1, nll / L1

    @torch.no_grad()
    def rollout(self, y_ctx, u_ctx, u_future, n_samples, gen):
        """Condition on a context window (posterior), then imagine forward."""
        out = []
        for s in range(n_samples):
            h = torch.zeros(1, self.cfg.hidden); z = torch.zeros(1, self.zdim)
            for t in range(y_ctx.shape[0]):
                h = self.gru(torch.cat([z, u_ctx[t: t + 1]], -1), h)
                pos = self._dist(self.post(torch.cat([h, self.enc(y_ctx[t: t + 1])], -1)))
                z = self._sample(pos, gen)
            traj = []
            for t in range(u_future.shape[0]):
                h = self.gru(torch.cat([z, u_future[t: t + 1]], -1), h)
                z = self._sample(self._dist(self.prior(h)), gen)
                dec_out = self.dec(torch.cat([h, z], -1))
                traj.append(hurdle_sample(dec_out[..., :Y_DIM], self.log_sigma, dec_out[..., Y_DIM:], self.zero_level, gen))
            out.append(torch.cat(traj, 0))
        return torch.stack(out)


class RSSMBaseline:
    name = "rssm"

    def __init__(self, cfg: RSSMConfig = RSSMConfig()):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = RSSM(cfg)
        self.std: Standardizer | None = None

    def fit(self, series: list, verbose: bool = False, val_series: list | None = None):
        """series: list of (y, u) training regimes; val_series: held-out
        pre-crisis windows for early stopping on the hurdle NLL."""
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
            loss, nll = self.model.loss(Y[idx], U[idx], Z[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(), 100.0); opt.step()
            if verbose and step % 200 == 0:
                print(f"rssm step {step} loss {float(loss):.3f} nll {float(nll):.3f}")
            if Yv is not None and (step % 100 == 99 or step == self.cfg.steps - 1):
                with torch.no_grad():
                    _, vnll = self.model.loss(Yv, Uv, Zv)
                self.val_history.append((step, float(vnll)))
                if float(vnll) < best:      # early stopping on held-out NLL
                    best, best_state = float(vnll), {k: v.clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.val_nll = best if Yv is not None else None
        return self

    def predict_outcomes(self, y_ctx: np.ndarray, u_ctx: np.ndarray, u_future: np.ndarray, debt0: float,
                         n_samples: int = 50, seed: int = 0) -> np.ndarray:
        gen = torch.Generator().manual_seed(seed)
        yc = torch.tensor(self.std.y(symlog(y_ctx)), dtype=torch.float32)
        uc = torch.tensor(self.std.u(u_ctx), dtype=torch.float32)
        uf = torch.tensor(self.std.u(u_future), dtype=torch.float32)
        traj = self.model.rollout(yc, uc, uf, n_samples, gen).numpy()
        out = []
        for s in range(n_samples):
            y = symexp(self.std.y_inv(self.std.clip(traj[s])))
            out.append(outcomes_from_y(y, debt0))
        return np.array(out)

    def sample_series(self, y_ctx, u_ctx, u_future, n_samples=20, seed=0) -> np.ndarray:
        gen = torch.Generator().manual_seed(seed)
        yc = torch.tensor(self.std.y(symlog(y_ctx)), dtype=torch.float32)
        uc = torch.tensor(self.std.u(u_ctx), dtype=torch.float32)
        uf = torch.tensor(self.std.u(u_future), dtype=torch.float32)
        traj = self.model.rollout(yc, uc, uf, n_samples, gen).numpy()
        return np.array([symexp(self.std.y_inv(self.std.clip(traj[s]))) for s in range(n_samples)])
