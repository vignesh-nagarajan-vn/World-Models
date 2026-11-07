"""Training of the learned layers (W2).

JointTrainer fits, from per-address data only:
  - the borrower policy with latent types by EM (E-step: per-address
    posteriors over types; M-step: weighted maximum likelihood),
  - the liquidator's cost parameters by logistic regression on eligible
    position-steps,
  - the arbitrageur's closing fraction by Gaussian regression on the gap series,
  - the price process by heteroskedastic Gaussian likelihood,
  - the sparse exogenous gate jointly with all four, across environments, with
    the L1 sparsity and V-REx invariance penalties (exogate.py).
The three arms (none / dense / sparse) share everything except the gate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .borrower import BorrowerPolicy
from .liquidator import LiquidatorPolicy
from .arbitrageur import ArbitrageurPolicy
from .price_process import PriceProcess
from .exogate import SparseGate, CONSUMERS
from ..sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset


@dataclass
class TrainConfig:
    K: int = 3
    hidden: int = 32
    em_rounds: int = 8
    epochs_per_round: int = 3
    batch: int = 16384
    lr: float = 3e-3
    lambda_sparse: float = 2e-3
    lambda_inv: float = 1.0
    gate_mode: str = "sparse"
    seed: int = 0
    verbose: bool = False
    anneal: tuple = (0.25, 0.5, 0.75)   # E-step temperatures for the first rounds (deterministic annealing)
    mix_floor: float = 0.03             # Dirichlet-style floor on mixing weights, stops a type from dying
    restarts: int = 3                   # EM restarts (different initial splits); best marginal likelihood wins
    gate_lr: float = 1e-2               # learning rate of the gate logits


def _t(a, dtype=torch.float32):
    return torch.tensor(np.asarray(a), dtype=dtype)


class JointTrainer:
    def __init__(self, cfg: TrainConfig, x_dim: int = 6):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.gate = SparseGate(x_dim, mode=cfg.gate_mode, init_logit=1.0)   # start open: a closed gate gets no data gradient
        self.borrower = BorrowerPolicy(K=cfg.K, hidden=cfg.hidden, x_dim=x_dim)
        self.liquidator = LiquidatorPolicy(x_dim)
        self.arbitrageur = ArbitrageurPolicy(x_dim)
        self.price = PriceProcess(x_dim)
        self.resp: Optional[np.ndarray] = None        # [n_addresses, K]
        self.history: List[dict] = []

    # ---- E-step ----------------------------------------------------------------
    @torch.no_grad()
    def e_step(self, ds: ActionDataset, temperature: float = 1.0) -> np.ndarray:
        n_addr = int(ds.address.max()) + 1
        lp_sum = torch.zeros(n_addr, self.cfg.K)
        for lo in range(0, len(ds), self.cfg.batch):
            sl = slice(lo, lo + self.cfg.batch)
            x = self.gate.mask(_t(ds.x[sl]), "borrower")
            lp = self.borrower.log_prob(_t(ds.z[sl]), x, _t(ds.action[sl], torch.long), _t(ds.frac[sl]))
            lp_sum.index_add_(0, _t(ds.address[sl], torch.long), lp)
        log_post = temperature * lp_sum + F.log_softmax(self.borrower.log_mix, 0)
        return F.softmax(log_post, 1).numpy()

    def init_responsibilities(self, ds: ActionDataset) -> np.ndarray:
        """k-means on per-address action rates conditioned on the health
        factor (rates when log HF is below / above its median), which separates
        responsiveness to risk, not only activity."""
        rng = np.random.default_rng(self.cfg.seed)
        n_addr = int(ds.address.max()) + 1
        low = ds.z[:, 0] < np.median(ds.z[:, 0])
        freq = np.zeros((n_addr, 10)); cnt = np.zeros((n_addr, 2))
        np.add.at(freq, (ds.address, ds.action + 5 * (~low)), 1.0)
        np.add.at(cnt, (ds.address, (~low).astype(int)), 1.0)
        freq[:, :5] /= np.maximum(cnt[:, :1], 1); freq[:, 5:] /= np.maximum(cnt[:, 1:], 1)
        freq = freq[:, [1, 2, 3, 4, 6, 7, 8, 9]]            # drop "nothing"
        freq = (freq - freq.mean(0)) / (freq.std(0) + 1e-9)
        best_lab, best_inertia = None, np.inf
        for restart in range(10):
            centres = freq[rng.choice(n_addr, self.cfg.K, replace=False)]
            for _ in range(30):
                lab = np.argmin(((freq[:, None] - centres[None]) ** 2).sum(2), 1)
                for k in range(self.cfg.K):
                    if (lab == k).any():
                        centres[k] = freq[lab == k].mean(0)
            inertia = ((freq - centres[lab]) ** 2).sum()
            if inertia < best_inertia:
                best_lab, best_inertia = lab, inertia
        lab = best_lab
        r = np.full((n_addr, self.cfg.K), 0.1 / self.cfg.K)
        r[np.arange(n_addr), lab] += 0.9
        return r

    # ---- objectives ------------------------------------------------------------
    def _borrower_nll(self, ds: ActionDataset, idx: np.ndarray, resp_t: torch.Tensor):
        x = self.gate.mask(_t(ds.x[idx]), "borrower")
        lp = self.borrower.log_prob(_t(ds.z[idx]), x, _t(ds.action[idx], torch.long), _t(ds.frac[idx]))
        r = resp_t[_t(ds.address[idx], torch.long)]
        return -(r * lp).sum(1)                       # per row

    def _liquidator_nll(self, ds: LiquidationDataset, idx: np.ndarray):
        x = self.gate.mask(_t(ds.x[idx]), "liquidator")
        logit = self.liquidator.logit(_t(ds.net[idx]), _t(ds.gas_unit[idx]), x)
        return F.binary_cross_entropy_with_logits(logit, _t(ds.liquidated[idx]), reduction="none")

    def _arb_nll(self, ds: SeriesDataset, idx: np.ndarray):
        gap, gas, trade = _t(ds.gap[idx]), _t(ds.gas[idx]), _t(ds.arb_trade[idx])
        x = self.gate.mask(_t(ds.x[idx]), "arbitrageur")
        # observed closed fraction: the realised DEX log move of the arbitrage
        # leg over the pre-trade gap (exact for sales and purchases alike)
        move = _t(ds.dex_log_move[idx])
        closed = torch.where(gap.abs() > 1e-9, -move / gap, torch.zeros_like(gap))
        active = (gap.abs() > torch.exp(self.arbitrageur.log_threshold)).float()
        pred = self.arbitrageur.fraction(gas, x)
        ls = self.arbitrageur.log_noise
        # Gaussian likelihood of the closed fraction on active rows (a zero trade
        # on an active row is an observed closed fraction of 0); inactive rows
        # are a point mass at 0 and contribute nothing. The threshold itself is
        # set from the data as the smallest gap at which trades occur.
        nll = 0.5 * ((closed.clamp(-0.5, 1.5) - pred) / torch.exp(ls)) ** 2 + ls
        return nll * active

    def _price_nll(self, ds: SeriesDataset, idx: np.ndarray):
        x = self.gate.mask(_t(ds.x[idx]), "price")
        return -self.price.log_prob(_t(ds.ret[idx]), _t(ds.flow_in[idx]), x)

    def _env_terms(self, per_row: torch.Tensor, env: np.ndarray):
        envs = np.unique(env)
        means = torch.stack([per_row[_t(env == e, torch.bool)].mean() for e in envs])
        return means.mean(), (means.var(unbiased=False) if len(envs) > 1 else torch.tensor(0.0))

    # ---- fit -------------------------------------------------------------------
    def fit(self, actions: ActionDataset, liq: LiquidationDataset, series: SeriesDataset) -> "JointTrainer":
        """EM with restarts: each restart re-initialises the type split and the
        networks; the restart with the highest in-sample marginal likelihood
        of the borrower data is kept."""
        best, best_ll = None, -np.inf
        for r in range(max(1, self.cfg.restarts)):
            cand = JointTrainer(TrainConfig(**{**self.cfg.__dict__, "seed": self.cfg.seed + 17 * r}), self.gate.x_dim)
            cand._fit_once(actions, liq, series)
            ll = -cand.held_out_nll(actions, liq, series)["borrower"]
            if self.cfg.verbose:
                print(f"restart {r}: borrower marginal loglik {ll:.5f}, type counts {np.bincount(cand.types(), minlength=self.cfg.K)}")
            if ll > best_ll:
                best, best_ll = cand, ll
        self.__dict__.update(best.__dict__)
        return self

    def _fit_once(self, actions: ActionDataset, liq: LiquidationDataset, series: SeriesDataset) -> "JointTrainer":
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        self.borrower.set_normalisation(actions.z)
        self.liquidator.bonus = 0.05
        # arbitrage threshold from data: smallest |gap| with a nonzero trade
        traded = series.arb_trade != 0
        if traded.any():
            with torch.no_grad():
                self.arbitrageur.log_threshold.fill_(math.log(max(np.abs(series.gap[traded]).min(), 1e-5)))
        self.resp = self.init_responsibilities(actions)
        params = list(self.borrower.parameters()) + list(self.liquidator.parameters()) + \
            list(self.arbitrageur.parameters()) + list(self.price.parameters())
        # the gate logits get a larger step so a gate can close within a short
        # training budget (Adam moves a logit by about lr per step)
        opt = torch.optim.Adam([{"params": params, "lr": cfg.lr}, {"params": list(self.gate.parameters()), "lr": cfg.gate_lr}])
        n_b, n_l, n_s = len(actions), len(liq), len(series.ret)
        for rnd in range(cfg.em_rounds):
            resp_t = _t(self.resp)
            for ep in range(cfg.epochs_per_round):
                perm = rng.permutation(n_b)
                for lo in range(0, n_b, cfg.batch):
                    ib = perm[lo: lo + cfg.batch]
                    il = rng.choice(n_l, min(n_l, 4096), replace=False) if n_l else np.zeros(0, int)
                    is_ = rng.choice(n_s, min(n_s, 4096), replace=False)
                    loss = torch.tensor(0.0); inv = torch.tensor(0.0)
                    m, v = self._env_terms(self._borrower_nll(actions, ib, resp_t), actions.regime[ib]); loss = loss + m; inv = inv + v
                    if n_l:
                        m, v = self._env_terms(self._liquidator_nll(liq, il), liq.regime[il]); loss = loss + m; inv = inv + v
                    m, v = self._env_terms(self._arb_nll(series, is_), series.regime[is_]); loss = loss + m; inv = inv + v
                    m, v = self._env_terms(self._price_nll(series, is_), series.regime[is_]); loss = loss + m; inv = inv + v
                    if cfg.gate_mode == "sparse":
                        loss = loss + cfg.lambda_sparse * self.gate.l1() + cfg.lambda_inv * inv
                    opt.zero_grad(); loss.backward(); opt.step()
            # mixing weights from responsibilities (floored), then an annealed E-step
            with torch.no_grad():
                mix = self.resp.mean(0) + cfg.mix_floor
                self.borrower.log_mix.copy_(torch.log(_t(mix / mix.sum())))
            temp = cfg.anneal[rnd] if rnd < len(cfg.anneal) else 1.0
            self.resp = self.e_step(actions, temp)
            rec = {"round": rnd, "loss": float(loss.detach()), "gate": self.gate.selection(),
                   "type_counts": np.bincount(self.resp.argmax(1), minlength=cfg.K).tolist()}
            self.history.append(rec)
            if cfg.verbose:
                print(rec)
        self.gate.hard = True
        return self

    # ---- evaluation ------------------------------------------------------------
    @torch.no_grad()
    def held_out_nll(self, actions: ActionDataset, liq: LiquidationDataset, series: SeriesDataset,
                     resp: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Per-consumer held-out negative log-likelihood per row. The borrower
        term is the address-level marginal: for each address, log sum_k pi_k
        prod_t p_k(a_t | o_t), with pi the mixing weights (unseen addresses) or
        the given responsibilities (known addresses)."""
        out = {}
        n_addr = int(actions.address.max()) + 1
        lp_sum = torch.zeros(n_addr, self.cfg.K)
        for lo in range(0, len(actions), self.cfg.batch):
            sl = slice(lo, lo + self.cfg.batch)
            x = self.gate.mask(_t(actions.x[sl]), "borrower")
            lp = self.borrower.log_prob(_t(actions.z[sl]), x, _t(actions.action[sl], torch.long), _t(actions.frac[sl]))
            lp_sum.index_add_(0, _t(actions.address[sl], torch.long), lp)
        prior = F.log_softmax(self.borrower.log_mix, 0).expand(n_addr, -1) if resp is None else torch.log(_t(resp) + 1e-12)
        ll = torch.logsumexp(lp_sum + prior, 1).sum()
        out["borrower"] = float(-ll / len(actions))
        if len(liq):
            out["liquidator"] = float(self._liquidator_nll(liq, np.arange(len(liq))).mean())
        out["arbitrageur"] = float(self._arb_nll(series, np.arange(len(series.ret))).mean())
        out["price"] = float(self._price_nll(series, np.arange(len(series.ret))).mean())
        return out

    def types(self) -> np.ndarray:
        return self.resp.argmax(1)
