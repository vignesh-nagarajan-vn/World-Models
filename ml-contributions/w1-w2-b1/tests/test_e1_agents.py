"""E1's rollouts start every sample from the window's own agents (types and history), on factual and counterfactual paths."""
import types

import numpy as np

from wmcredit.agents.price_process import ReplayPriceProcess
from wmcredit.eval.intervention import Window, place_agents


class Borrower:
    def __init__(self):
        self.calls = []; self.rng = np.random.default_rng(0); self._init = None

    def set_positions(self, users, date):
        self.calls.append(date); self.types = self.rng.integers(0, 9, len(users)); self._init = (self.types.copy(),)

    def reset(self):
        self.types = self._init[0].copy()


def test_replay_reset_puts_the_borrower_back():
    b = Borrower(); b.set_positions(["a"] * 5, "d"); start = b.types.copy()
    p = ReplayPriceProcess([0.1, 0.2], 0.0, b.reset); p.sample(None, 0.0, None); b.types += 1
    p.reset()
    assert p.t == 0 and (b.types == start).all()
    ReplayPriceProcess([0.1]).reset()                          # no borrower: still fine


def test_place_agents_draws_once_per_window():
    b = Borrower(); m = types.SimpleNamespace(borrower=b)
    w1, w2 = (Window(None, None, None, None, None, None, users=["a"] * n, date=d) for n, d in ((6, "x"), (4, "y")))
    place_agents(m, w1); first = b.types.copy(); place_agents(m, w2); assert len(b.types) == 4
    place_agents(m, w1)
    assert (b.types == first).all() and b.calls == ["x", "y"]
    place_agents(m, Window(None, None, None, None, None, None)); assert (b.types == first).all()      # no users: untouched


def test_active_rows_drops_closed_and_insolvent_positions():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from run_real_e1 import active_rows
    from wmcredit.agents.features import Z_DIM
    z = np.zeros((5, Z_DIM)); z[:, 4] = 0.8; z[:, 7] = np.log([1e4, 1e4, 1e-6, 1e4, 10.0]); z[:, 0] = [0.5, -1.0, 3.0, 3.0, 3.0]
    w = types.SimpleNamespace(state=types.SimpleNamespace(price=np.array([2000.0, 1.0])))
    assert active_rows(z, w).tolist() == [True, False, False, True, False]
