"""Integer fixed-point arithmetic matching the Solidity libraries used by
Aave v2 (WadRayMath, PercentageMath, MathUtils) and Compound v2 (Exponential,
ExponentialNoError).

Every function here takes and returns Python ints and reproduces the EVM
result bit for bit, including rounding (half-up in Aave's libraries; truncation
in Compound's ExponentialNoError, half-up in the older Exponential.mulExp). The learned layers never call these; they are the ground truth
that the float fast path in `aave_v2.py` / `compound_v2.py` is tested against.

References (contract source, checked from memory of the verified mainnet code):
  Aave protocol-v2: contracts/protocol/libraries/math/{WadRayMath,PercentageMath,MathUtils}.sol
  Compound: contracts/{Exponential,ExponentialNoError,CarefulMath}.sol
"""

# ----------------------------------------------------------------------------
# Aave v2
# ----------------------------------------------------------------------------
WAD = 10**18
HALF_WAD = WAD // 2
RAY = 10**27
HALF_RAY = RAY // 2
WAD_RAY_RATIO = 10**9
PERCENTAGE_FACTOR = 10**4
HALF_PERCENT = PERCENTAGE_FACTOR // 2
SECONDS_PER_YEAR = 365 * 24 * 3600
UINT256_MAX = 2**256 - 1


def _chk(x: int) -> int:
    if x < 0 or x > UINT256_MAX:
        raise OverflowError("uint256 overflow")
    return x


def wad_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _chk((a * b + HALF_WAD) // WAD)


def wad_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("wadDiv by zero")
    return _chk((a * WAD + b // 2) // b)


def ray_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _chk((a * b + HALF_RAY) // RAY)


def ray_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("rayDiv by zero")
    return _chk((a * RAY + b // 2) // b)


def ray_to_wad(a: int) -> int:
    return (a + WAD_RAY_RATIO // 2) // WAD_RAY_RATIO


def wad_to_ray(a: int) -> int:
    return _chk(a * WAD_RAY_RATIO)


def percent_mul(value: int, pct: int) -> int:
    if value == 0 or pct == 0:
        return 0
    return _chk((value * pct + HALF_PERCENT) // PERCENTAGE_FACTOR)


def percent_div(value: int, pct: int) -> int:
    if pct == 0:
        raise ZeroDivisionError("percentDiv by zero")
    return _chk((value * PERCENTAGE_FACTOR + pct // 2) // pct)


def linear_interest(rate_ray: int, last_ts: int, now_ts: int) -> int:
    """MathUtils.calculateLinearInterest: 1 + rate * dt / year, in ray."""
    if now_ts < last_ts:
        raise OverflowError("SafeMath: subtraction overflow")
    dt = now_ts - last_ts
    return _chk(rate_ray * dt // SECONDS_PER_YEAR + RAY)


def compounded_interest(rate_ray: int, last_ts: int, now_ts: int) -> int:
    """MathUtils.calculateCompoundedInterest: binomial expansion to the third
    term of (1 + r/year)^dt, exactly as the contract computes it."""
    if now_ts < last_ts:
        raise OverflowError("SafeMath: subtraction overflow")
    exp = now_ts - last_ts
    if exp == 0:
        return RAY
    exp_m1 = exp - 1
    exp_m2 = exp - 2 if exp > 2 else 0
    rate_per_second = rate_ray // SECONDS_PER_YEAR
    base_pow2 = ray_mul(rate_per_second, rate_per_second)
    base_pow3 = ray_mul(base_pow2, rate_per_second)
    second = exp * exp_m1 * base_pow2 // 2
    third = exp * exp_m1 * exp_m2 * base_pow3 // 6
    return _chk(RAY + rate_per_second * exp + second + third)


# ----------------------------------------------------------------------------
# Compound v2 (Exponential / ExponentialNoError): mantissa 1e18, truncation.
# ----------------------------------------------------------------------------
EXP_SCALE = 10**18
HALF_EXP_SCALE = EXP_SCALE // 2
DOUBLE_SCALE = 10**36


def exp_mul(a_mantissa: int, b_mantissa: int) -> int:
    """ExponentialNoError.mul_(Exp a, Exp b): a.mantissa * b.mantissa / 1e18, truncated."""
    return _chk(a_mantissa * b_mantissa // EXP_SCALE)


def exp_mul_round(a_mantissa: int, b_mantissa: int) -> int:
    """Exponential.mulExp (CarefulMath era, Comptroller generations before the
    ExponentialNoError rewrite): (a * b + halfExpScale) / expScale, half-up."""
    return _chk((a_mantissa * b_mantissa + HALF_EXP_SCALE) // EXP_SCALE)


def exp_div(a_mantissa: int, b_mantissa: int) -> int:
    """div_(Exp a, Exp b): a.mantissa * 1e18 / b.mantissa, truncated."""
    if b_mantissa == 0:
        raise ZeroDivisionError("div_ by zero")
    return _chk(a_mantissa * EXP_SCALE // b_mantissa)


def mul_scalar_truncate(exp_mantissa: int, scalar: int) -> int:
    """mul_ScalarTruncate(Exp a, uint scalar) = truncate(a * scalar)."""
    return _chk(exp_mantissa * scalar // EXP_SCALE)


def mul_scalar_truncate_add(exp_mantissa: int, scalar: int, addend: int) -> int:
    return _chk(exp_mantissa * scalar // EXP_SCALE + addend)


def div_uint_by_exp(scalar: int, exp_mantissa: int) -> int:
    """div_(uint a, Exp b) = a * 1e18 / b.mantissa (truncated)."""
    if exp_mantissa == 0:
        raise ZeroDivisionError("div_ by zero")
    return _chk(scalar * EXP_SCALE // exp_mantissa)


def get_exp(num: int, denom: int) -> int:
    """getExp(num, denom): num * 1e18 / denom (truncated). Used in
    CarefulMath-era code paths such as utilization rate."""
    if denom == 0:
        raise ZeroDivisionError("getExp by zero")
    return _chk(num * EXP_SCALE // denom)
