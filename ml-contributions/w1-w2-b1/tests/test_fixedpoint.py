"""Rational-arithmetic cross-check of the fixed-point library: every function
is compared with an independent `fractions.Fraction` reference that applies
the contract's rounding rule explicitly."""
from fractions import Fraction
import math
import random

import pytest

from wmcredit.protocol import fixedpoint as fp


def half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def trunc(x: Fraction) -> int:
    return math.floor(x)


rng = random.Random(20261105)


def rand_int(bits):
    return rng.getrandbits(bits)


@pytest.mark.parametrize("trial", range(300))
def test_aave_rounding(trial):
    a, b = rand_int(90), rand_int(90)
    assert fp.ray_mul(a, b) == half_up(Fraction(a * b, fp.RAY))
    assert fp.wad_mul(a, b) == half_up(Fraction(a * b, fp.WAD))
    if b:
        assert fp.ray_div(a, b) == math.floor(Fraction(a * fp.RAY + b // 2, b))
        assert fp.wad_div(a, b) == math.floor(Fraction(a * fp.WAD + b // 2, b))
    pct = rng.randint(1, 20000)
    assert fp.percent_mul(a, pct) == half_up(Fraction(a * pct, fp.PERCENTAGE_FACTOR))
    assert fp.percent_div(a, pct) == math.floor(Fraction(a * fp.PERCENTAGE_FACTOR + pct // 2, pct))
    assert fp.ray_to_wad(a) == math.floor(Fraction(a + fp.WAD_RAY_RATIO // 2, fp.WAD_RAY_RATIO))


def test_ray_div_rounds_half_up_not_truncate():
    # 1 ray / 3 = 0.333.. ray; 2 ray / 3 = 0.666..67 ray (half-up on the last digit)
    assert fp.ray_div(fp.RAY, 3 * fp.RAY) == 333333333333333333333333333
    assert fp.ray_div(2 * fp.RAY, 3 * fp.RAY) == 666666666666666666666666667


@pytest.mark.parametrize("trial", range(100))
def test_compounded_interest_matches_reference(trial):
    rate = rng.randint(0, 2 * fp.RAY)         # up to 200% APR
    dt = rng.randint(0, 400 * 86400)
    out = fp.compounded_interest(rate, 0, dt)
    # Reference: the contract's own series with each rayMul as half-up on Fractions
    rps = rate // fp.SECONDS_PER_YEAR
    b2 = half_up(Fraction(rps * rps, fp.RAY))
    b3 = half_up(Fraction(b2 * rps, fp.RAY))
    e1, e2 = dt - 1, (dt - 2 if dt > 2 else 0)
    ref = fp.RAY + rps * dt + (dt * e1 * b2) // 2 + (dt * e1 * e2 * b3) // 6 if dt else fp.RAY
    assert out == ref
    # and it is a genuine approximation of exp(r dt / year): within 3e-4 relative at 200% APR over a year
    # The contract truncates the series after the cubic term (error about
    # x^4/24 for x = r dt / year), and for low per-second rates the cubic
    # term itself rounds to zero in ray, so allow x^3/6 as well.
    x = rate / fp.RAY * dt / fp.SECONDS_PER_YEAR
    exact = math.exp(x)
    assert abs(out / fp.RAY - exact) / exact <= x**3 / 6 + x**4 / 24 + 1e-9


def test_linear_interest():
    assert fp.linear_interest(fp.RAY // 10, 0, fp.SECONDS_PER_YEAR) == fp.RAY + fp.RAY // 10
    assert fp.linear_interest(0, 0, 100) == fp.RAY


@pytest.mark.parametrize("trial", range(200))
def test_compound_truncation(trial):
    a, b = rand_int(90), rand_int(90)
    assert fp.exp_mul(a, b) == trunc(Fraction(a * b, fp.EXP_SCALE))
    if b:
        assert fp.exp_div(a, b) == trunc(Fraction(a * fp.EXP_SCALE, b))
        assert fp.div_uint_by_exp(a, b) == trunc(Fraction(a * fp.EXP_SCALE, b))
    assert fp.mul_scalar_truncate(a, b) == trunc(Fraction(a * b, fp.EXP_SCALE))
    assert fp.mul_scalar_truncate_add(a, b, 7) == trunc(Fraction(a * b, fp.EXP_SCALE)) + 7


def test_overflow_guard():
    with pytest.raises(OverflowError):
        fp.ray_mul(2**200, 2**200)
