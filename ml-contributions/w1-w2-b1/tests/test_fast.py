"""Float fast path against the exact engines."""
import numpy as np

from wmcredit.protocol import fast
from wmcredit.protocol.fixedpoint import WAD, RAY, EXP_SCALE
from tests.test_aave_v2 import make_pool, E18, E6
from tests.test_compound_v2 import make as make_comp


def test_aave_hf_and_liquidation_match_exact():
    p = make_pool()
    p.deposit("lp", "USDC", 1_000_000 * E6)
    rng = np.random.default_rng(0)
    users, coll, debt = [], [], []
    for i in range(30):
        u = f"u{i}"
        c = int(rng.integers(1, 50)) * E18
        d = int(rng.integers(100, 30_000)) * E6
        p.deposit(u, "WETH", c)
        try:
            p.borrow(u, "USDC", d)
        except Exception:
            d = 0
        users.append(u); coll.append(c); debt.append(d)
    for usdc_price in (5 * 10**14, 10**15, 2 * 10**15):
        p.set_price("USDC", usdc_price)
        price = np.array([1.0, usdc_price / 1e18])
        C = np.array([[c / 1e18, 0.0] for c in coll])
        D = np.array([[0.0, d / 1e6] for d in debt])
        hf = fast.health_factor(C, D, price, np.array([0.825, 0.85]))
        for i, u in enumerate(users):
            ex = p.user_account_data(u).health_factor
            if debt[i] == 0:
                assert np.isinf(hf[i])
            else:
                assert abs(hf[i] - ex / WAD) <= 1e-9 * max(1.0, hf[i])
                if ex < WAD:
                    err, actual, c_ex, _ = p.preview_liquidation("WETH", "USDC", u, 2**255)
                    seized = fast.collateral_seized(np.array([actual / 1e6]), price[1], price[0], 0.05)[0]
                    assert abs(seized - c_ex / 1e18) <= 1e-9 * max(1.0, seized)


def test_aave_rates_match_exact():
    p = make_pool()
    r = p.reserves["USDC"]
    mp = fast.MarketParams(["USDC"], np.array([0.8]), np.array([0.85]), np.array([0.05]), 0.5,
                           np.array([0.9]), np.array([0.0]), np.array([0.04]), np.array([0.6]), np.array([0.1]))
    for u in (0.1, 0.5, 0.9, 0.95, 0.99):
        var, liq = fast.aave_rates(np.array([u]), mp)
        l_ex, s_ex, v_ex = r.strategy.rates(int((1 - u) * 1e12), 0, int(u * 1e12), 0, 1000)
        assert abs(var[0] - v_ex / RAY) < 1e-9 and abs(liq[0] - l_ex / RAY) < 1e-9


def test_compound_rates_match_exact():
    c = make_comp()
    m = c.markets["cUSDC"].model
    bpy = 2_102_400
    for u in (0.1, 0.5, 0.8, 0.9):
        cash, borrows = int((1 - u) * 1e12), int(u * 1e12)
        br, _ = fast.compound_rates(np.array([u]), 0.0, 0.05 / 0.8 / bpy, 1.09 / bpy, 0.8, 0.075)
        assert abs(br[0] - m.borrow_rate(cash, borrows, 0) / EXP_SCALE) < 1e-9 * br[0]


def test_liquidation_drop_identity():
    C = np.array([[10.0, 0.0]]); D = np.array([[0.0, 8.0]])
    price = np.array([1.0, 1.0]); lt = np.array([0.825, 0.85])
    x = fast.liquidation_drop(C, D, price, lt, asset=0)
    hf = fast.health_factor(C, D, price, lt)
    assert np.isclose(x[0], np.log(hf[0]))
    # after that drop HF is exactly 1
    price2 = price.copy(); price2[0] *= np.exp(-x[0])
    assert np.isclose(fast.health_factor(C, D, price2, lt)[0], 1.0)
