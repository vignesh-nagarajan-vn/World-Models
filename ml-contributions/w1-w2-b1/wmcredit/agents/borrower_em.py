"""The borrower layer of W2 fitted on its own, for real data.

`JointTrainer` fits all four consumers together and needs the liquidator, the
arbitrageur and the price series. On real data the borrower can be fitted
first: its data (per-address daily actions, `eval/action_panel.py`) is ready,
while the arbitrageur waits on exchange prices. `BorrowerEM` runs the same EM
as `JointTrainer`, with its E-step, initialisation and loss reused unchanged,
and leaves the other consumers out. Its gate sees only the borrower's inputs.

Evaluation is per row and at the address level, as in `JointTrainer.held_out_nll`:
for each address, log sum_k w_k prod_t p_k(a_t, f_t | o_t), divided by the
number of rows, with w the mixing weights for an address the model has not
seen and the training posterior for one it has.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .borrower import N_ACTIONS, BorrowerPolicy
from .exogate import SparseGate
from .train import JointTrainer, TrainConfig, _t
from ..sim.simulator import ActionDataset


class BorrowerEM:
    e_step = JointTrainer.e_step
    init_responsibilities = JointTrainer.init_responsibilities
    _borrower_nll = JointTrainer._borrower_nll
    _env_terms = JointTrainer._env_terms

    def __init__(self, cfg: TrainConfig, x_dim: int, z_dim: int = 9):
        self.cfg = cfg
        self.z_dim = z_dim
        torch.manual_seed(cfg.seed)
        self.gate = SparseGate(x_dim, mode=cfg.gate_mode, init_logit=1.0)
        self.borrower = BorrowerPolicy(z_dim=z_dim, K=cfg.K, hidden=cfg.hidden, x_dim=x_dim)
        self.resp: Optional[np.ndarray] = None
        self.history = []

    def fit(self, ds: ActionDataset) -> "BorrowerEM":
        best, best_ll = None, -np.inf
        for r in range(max(1, self.cfg.restarts if self.cfg.K > 1 else 1)):
            cand = BorrowerEM(TrainConfig(**{**self.cfg.__dict__, "seed": self.cfg.seed + 17 * r}), self.gate.x_dim, self.z_dim)
            cand._fit_once(ds)
            ll = -cand.marginal_nll(ds, prior_logp=None)
            if self.cfg.verbose:
                print(f"  restart {r}: marginal loglik per row {ll:.5f}, type counts {np.bincount(cand.resp.argmax(1), minlength=self.cfg.K)}", flush=True)
            if ll > best_ll:
                best, best_ll = cand, ll
        self.__dict__.update(best.__dict__)
        return self

    def _fit_once(self, ds: ActionDataset) -> "BorrowerEM":
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        self.borrower.set_normalisation(ds.z)
        self.resp = self.init_responsibilities(ds)
        opt = torch.optim.Adam([{"params": list(self.borrower.parameters()), "lr": cfg.lr},
                                {"params": [self.gate.logits["borrower"]], "lr": cfg.gate_lr}])
        n = len(ds)
        for rnd in range(cfg.em_rounds):
            resp_t = _t(self.resp)
            for _ in range(cfg.epochs_per_round):
                perm = rng.permutation(n)
                for lo in range(0, n, cfg.batch):
                    ib = perm[lo: lo + cfg.batch]
                    m, v = self._env_terms(self._borrower_nll(ds, ib, resp_t), ds.regime[ib])
                    loss = m
                    if cfg.gate_mode == "sparse":
                        loss = loss + cfg.lambda_sparse * torch.sigmoid(self.gate.logits["borrower"]).sum() + cfg.lambda_inv * v
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                mix = self.resp.mean(0) + cfg.mix_floor
                self.borrower.log_mix.copy_(torch.log(_t(mix / mix.sum())))
            temp = cfg.anneal[rnd] if rnd < len(cfg.anneal) else 1.0
            self.resp = self.e_step(ds, temp)
            rec = {"round": rnd, "loss": float(loss.detach()), "gate": self.gate.selection()["borrower"],
                   "type_counts": np.bincount(self.resp.argmax(1), minlength=cfg.K).tolist()}
            self.history.append(rec)
        self.gate.hard = True
        return self

    # ---- evaluation ------------------------------------------------------------
    @torch.no_grad()
    def _lp_sum(self, ds: ActionDataset) -> torch.Tensor:
        n_addr = int(ds.address.max()) + 1
        lp_sum = torch.zeros(n_addr, self.cfg.K)
        for lo in range(0, len(ds), self.cfg.batch):
            sl = slice(lo, lo + self.cfg.batch)
            x = self.gate.mask(_t(ds.x[sl]), "borrower")
            lp = self.borrower.log_prob(_t(ds.z[sl]), x, _t(ds.action[sl], torch.long), _t(ds.frac[sl]))
            lp_sum.index_add_(0, _t(ds.address[sl], torch.long), lp)
        return lp_sum

    def prior(self, n_addr: int, known: Optional[np.ndarray] = None) -> torch.Tensor:
        """[n_addr, K] log prior per address: the training posterior where `known[i]` >= 0, else the mixing weights."""
        lp = F.log_softmax(self.borrower.log_mix.detach(), 0).expand(n_addr, -1).clone()
        if known is not None:
            k = known >= 0
            lp[_t(k, torch.bool)] = torch.log(_t(self.resp[known[k]]) + 1e-12)
        return lp

    @torch.no_grad()
    def marginal_nll(self, ds: ActionDataset, prior_logp: Optional[torch.Tensor]) -> float:
        lp_sum = self._lp_sum(ds)
        if prior_logp is None:
            prior_logp = torch.log(_t(self.resp) + 1e-12) if self.resp is not None and len(self.resp) == lp_sum.shape[0] else \
                self.prior(lp_sum.shape[0])
        return float(-torch.logsumexp(lp_sum + prior_logp, 1).sum() / len(ds))

    @torch.no_grad()
    def action_probs(self, ds: ActionDataset, prior_logp: torch.Tensor, sequential: bool = False) -> np.ndarray:
        """[N, 5] predicted action probabilities per row, mixing the types by each address's prior weights
        (`sequential=False`) or, with `sequential=True`, by the posterior given that address's
        earlier rows in `ds` only (rows must be in time order within an address)."""
        out = np.zeros((len(ds), N_ACTIONS))
        w_log = prior_logp.clone()
        for lo in range(0, len(ds), self.cfg.batch):
            sl = slice(lo, lo + self.cfg.batch)
            x = self.gate.mask(_t(ds.x[sl]), "borrower")
            probs = F.softmax(self.borrower.logits(_t(ds.z[sl]), x), -1)           # [n, K, 5]
            addr = _t(ds.address[sl], torch.long)
            if not sequential:
                w = F.softmax(w_log[addr], 1)
                out[sl] = torch.einsum("nk,nka->na", w, probs).numpy()
            else:
                lp = self.borrower.log_prob(_t(ds.z[sl]), x, _t(ds.action[sl], torch.long), _t(ds.frac[sl]))
                for i in range(lp.shape[0]):
                    a = int(addr[i])
                    w = F.softmax(w_log[a], 0)
                    out[lo + i] = (w[:, None] * probs[i]).sum(0).numpy()
                    w_log[a] = w_log[a] + lp[i]
        return out


def frequency_baseline(train: ActionDataset):
    """Unconditional action frequencies and one Beta per action by moments: the floor any policy must beat."""
    p = np.bincount(train.action, minlength=N_ACTIONS) / len(train)
    ab = np.ones((N_ACTIONS, 2))
    for a in range(1, N_ACTIONS):
        f = np.clip(train.frac[train.action == a], 1e-3, 1 - 1e-3)
        if len(f) > 10:
            m, v = f.mean(), f.var()
            c = max(m * (1 - m) / max(v, 1e-6) - 1, 1e-2)
            ab[a] = (m * c, (1 - m) * c)
    return p, ab


def frequency_nll(p: np.ndarray, ab: np.ndarray, ds: ActionDataset) -> float:
    from scipy.special import betaln
    lp = np.log(np.maximum(p[ds.action], 1e-12))
    m = ds.action > 0
    f = np.clip(ds.frac[m], 1e-3, 1 - 1e-3)
    a, b = ab[ds.action[m], 0], ab[ds.action[m], 1]
    lp[m] += (a - 1) * np.log(f) + (b - 1) * np.log1p(-f) - betaln(a, b)
    return float(-lp.mean())
