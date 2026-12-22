"""Size calibration of the fitted borrower policies (protocol v6, wmcredit/agents/calibration.py).

    python experiments/run_w2_calibration_real.py --actions ACT_DIR --protocol aave_v2

For every borrower checkpoint a rollout can load (the chosen K, every arm, the main fit and the yearly refits), fits one
logit offset per action and debt size on the rows that checkpoint trained on: before its cutoff, outside the crisis
windows, without the held-out fifth of addresses. Writes results/w2_real/calib_{checkpoint}.npz.

The check compares action rates by debt size on the held-out addresses before 2022, which neither the policy nor the
offsets saw. Writes results/w2_real/w2_calibration_{protocol}.json; `--render` writes w2_calibration_real.md from both.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w2_borrower_real import GAS_CSV, OUT, TEST_START, _held_out, crisis_mask, history_features  # noqa: E402
from wmcredit.agents.borrower import BorrowerPolicy  # noqa: E402
from wmcredit.agents.calibration import fit_offsets, size_group  # noqa: E402
from wmcredit.agents.exogate import SparseGate  # noqa: E402
from wmcredit.agents.flow_sizes import DEBT_EDGES, N_DEBT  # noqa: E402
from wmcredit.eval.action_panel import build_exogenous  # noqa: E402

MAX_ROWS = 60_000                                  # per debt size, drawn at random; all rows of the larger sizes


def subsample(rows: np.ndarray, group: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for g in range(N_DEBT):
        r = rows[group[rows] == g]
        out.append(np.sort(rng.choice(r, MAX_ROWS, replace=False)) if len(r) > MAX_ROWS else r)
    return np.concatenate(out)


class Fitted:
    def __init__(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.ck, self.K, self.hist = ck, int(ck["K"]), bool(ck.get("history_features"))
        self.p = BorrowerPolicy(z_dim=int(ck.get("z_dim", 9)), x_dim=len(ck["x_names"]), K=self.K, hidden=int(ck["borrower"]["trunk.0.weight"].shape[0]))
        self.p.load_state_dict(ck["borrower"])
        self.gate = SparseGate(len(ck["x_names"]), mode=ck.get("gate_mode", "sparse")); self.gate.load_state_dict(ck["gate"]); self.gate.hard = True

    @torch.no_grad()
    def logits(self, z, h, x_day, day) -> np.ndarray:
        x = ((x_day - self.ck["x_mean"]) / self.ck["x_std"]).astype(np.float32)
        x = np.stack([self.gate.apply(v, "borrower") for v in x])[day]
        return self.p.logits(torch.tensor(np.concatenate([z, h], 1) if self.hist else z, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)).numpy()

    def types(self, user, n_users) -> np.ndarray:
        """Type probabilities of each row's address: the posterior of a training address, the mixing weights otherwise."""
        t = np.tile(torch.softmax(self.p.log_mix, 0).detach().numpy(), (n_users, 1))
        if self.ck.get("resp") is not None and self.ck.get("train_users") is not None:
            t[np.asarray(self.ck["train_users"], int)] = self.ck["resp"] / self.ck["resp"].sum(1, keepdims=True)
        return t[user]


def expected(lg, resp, off) -> np.ndarray:
    e = lg + off[:, None, :]
    p = np.exp(e - e.max(2, keepdims=True)); p /= p.sum(2, keepdims=True)
    return (p * resp[:, :, None]).sum(1)


def run(protocol: str, path: str, out: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in ("days", "users", "eth_usd", "usdc_usd", "day", "user", "z", "action", "days_since_action", "age_days")}
    days, day, user, act = a["days"], a["day"], a["user"], a["action"].astype(int)
    _, x_day = build_exogenous(days, a["eth_usd"], a["usdc_usd"], GAS_CSV)
    h, group = history_features(a), size_group(a["z"])
    held = np.array([_held_out(str(u)) for u in a["users"]])[user]
    calm = ~crisis_mask(days)[day]
    val = subsample(np.flatnonzero(calm & held & (days[day] < TEST_START)), group)
    tags = {}
    for tag in ("", "_history", "_history_dense", "_history_none"):
        chosen = next(r for r in json.load(open(os.path.join(OUT, f"w2_borrower_real{tag}.json"))) if r["protocol"] == protocol)["chosen_K"]
        for p in sorted(glob.glob(os.path.join(OUT, f"borrower_{protocol}_K{chosen}{tag}.pt")) + glob.glob(os.path.join(OUT, f"borrower_{protocol}_K{chosen}{tag}_before*.pt"))):
            tags[p] = tag
    tags[os.path.join(OUT, f"borrower_{protocol}_K1_history.pt")] = "_history_K1"          # the pooled-policy row of the ablations
    res = {}
    for p, tag in tags.items():
        name = os.path.basename(p)[:-3]
        cut = re.search(r"_before(\d{4})$", name)
        cut = f"{cut.group(1)}-01-01" if cut else TEST_START
        rows = subsample(np.flatnonzero(calm & ~held & (days[day] < cut)), group)
        m = Fitted(p)
        off = fit_offsets(m.logits(a["z"][rows], h[rows], x_day, day[rows]), m.types(user[rows], len(a["users"])), act[rows], group[rows])
        np.savez_compressed(os.path.join(out, f"calib_{name}.npz"), offsets=off, debt_edges=np.array(DEBT_EDGES), before=cut)
        res[name] = {"before": cut, "rows": int(len(rows)), "offsets": off.round(3).tolist()}
        if cut == TEST_START and tag == "_history":
            lg, r = m.logits(a["z"][val], h[val], x_day, day[val]), m.types(user[val], len(a["users"]))
            tab = []
            for g in range(N_DEBT):
                k = group[val] == g
                if k.sum() < 300:
                    continue
                tab.append({"debt_from": float(([0.0] + list(DEBT_EDGES))[g]), "rows": int(k.sum()),
                            "real": (np.bincount(act[val][k], minlength=5)[1:] / k.sum()).tolist(),
                            "policy": expected(lg[k], r[k], np.zeros((k.sum(), 5))).mean(0)[1:].tolist(),
                            "calibrated": expected(lg[k], r[k], np.tile(off[g], (k.sum(), 1))).mean(0)[1:].tolist()})
            res[name]["held_out_check"] = tab
        print(name, "done", flush=True)
    json.dump(res, open(os.path.join(out, f"w2_calibration_{protocol}.json"), "w"), indent=1)
    return res


def render(out: str) -> None:
    L = ["# Action rates of the fitted borrowers by position size", "",
         "Held-out addresses before 2022, outside crisis windows: percent of days with each action (top up, repay, borrow, withdraw). "
         "The offsets are fitted on the training addresses.", ""]
    for protocol in ("aave_v2", "compound_v2"):
        res = json.load(open(os.path.join(out, f"w2_calibration_{protocol}.json")))
        for name, v in res.items():
            if "held_out_check" in v and not name.endswith("before2022"):
                L += [f"## {protocol}", "", "| Debt from | Rows | Real | Policy as fitted | With the size calibration |", "| --- | --- | --- | --- | --- |"]
                f = lambda q: ", ".join(f"{100 * c:.2f}" for c in q)
                L += [f"| ${t['debt_from']:,.0f} | {t['rows']} | {f(t['real'])} | {f(t['policy'])} | {f(t['calibrated'])} |" for t in v["held_out_check"]] + [""]
    text = "\n".join(L)
    open(os.path.join(out, "w2_calibration_real.md"), "w", encoding="utf-8").write(text)
    print(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--actions")
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2"))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.render:
        render(a.out)
        return 0
    torch.set_num_threads(4)
    run(a.protocol, os.path.join(a.actions, f"{a.protocol}_actions.npz"), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
