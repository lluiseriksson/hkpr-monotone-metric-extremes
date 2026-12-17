"""Verification and adversarial pytest suite for HKPR (2013) K^+ extreme-point resolution."""

import os
import sys
from fractions import Fraction
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify"))

import verify_zero_float as vzf  # noqa: E402


def _parse_dec(s: str) -> Fraction:
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    whole, frac = s.split(".")
    val = Fraction(int(whole)) + Fraction(int(frac), 10 ** len(frac))
    return -val if neg else val


def test_ast_zero_float_strict():
    path = os.path.join(ROOT, "verify", "verify_zero_float.py")
    assert vzf.assert_ast_zero_float(path) == (0, 0, 0)


def test_outward_rounding_soundness():
    """Verify fmt_down(q) <= q <= fmt_up(q) strictly on non-terminating and negative rationals."""
    samples = [
        Fraction(1, 3),
        Fraction(2, 3),
        Fraction(-1, 3),
        Fraction(1223, 1386),
        Fraction(8000, 6859),
        Fraction(607, 340),
    ]
    for q in samples:
        lo = _parse_dec(vzf.fmt_down(q, 12))
        hi = _parse_dec(vzf.fmt_up(q, 12))
        assert lo <= q <= hi
        assert hi - lo <= Fraction(1, 10 ** 12)


def test_bkm_witness_all_bounds():
    res = vzf.verify_bkm_witness()
    assert res["eps"] == Fraction(1, 3)
    assert res["C_bkm"] == Fraction(5, 4)
    assert res["four_margin_lo"] > Fraction(3, 10)
    assert res["lown_margin_lo"] > Fraction(4, 5)
    assert res["km2"][1] < res["kp2"][0]
    for label in ("k_plus", "k_minus"):
        assert len(res["schur_minors"][label]) == 4
        for minor in res["schur_minors"][label]:
            assert minor[0] > 0
    # Verify exact intermediate paper rationals
    vzf.verify_extra_paper_rationals()


def test_bkm_adversarial_overstep_fails_fourier():
    """Negative control for BKM (where cos(gamma s) attains -1): eps = 1/2 > c/(1+c) genuinely violates Fourier positivity."""
    res = vzf.verify_bkm_witness()
    c_hi = res["c_hi"]
    eps_bad = Fraction(1, 2)
    val_at_minus1_ub = Fraction(1) - eps_bad * (Fraction(1) + Fraction(1) / c_hi)
    assert val_at_minus1_ub < 0


def test_bkm_adversarial_lowner_overstep_fails():
    """Negative control for BKM: eps = 3 > c/(C - c) genuinely violates Lowner density positivity of k_-."""
    res = vzf.verify_bkm_witness()
    c_hi = res["c_hi"]
    C = res["C_bkm"]
    eps_huge = Fraction(3)
    lown_ub = Fraction(1) + eps_huge - eps_huge * C / c_hi
    assert lown_ub < 0


def test_stolarsky_witness_all_bounds():
    res = vzf.verify_stolarsky_witness()
    assert res["C_st"] == Fraction(2)
    assert res["c1_lb"] == Fraction(19, 20)
    assert res["four_margin_lb"] == Fraction(6, 19)
    assert res["lown_margin_lb"] == Fraction(12, 19)
    assert res["m1_cube_hi"] < Fraction(8)
    assert res["m2_cube_hi"] < Fraction(8)
    assert res["c1_lb"] < res["c1_riem_lo"] < res["c1_riem_hi"] < Fraction(1)
    # Outward-rounded 12-digit Riemann enclosure must enclose exact interval
    assert _parse_dec(vzf.fmt_down(res["c1_riem_lo"], 12)) <= res["c1_riem_lo"]
    assert res["c1_riem_hi"] <= _parse_dec(vzf.fmt_up(res["c1_riem_hi"], 12))


def test_stolarsky_conservative_sufficient_margin_fails_at_half():
    """Negative control for the conservative sufficient bound of Theorem 1.1(b):
    at eps = 1/2, the general sufficient margin 1 - eps*(1 + 1/c_1) becomes negative
    (even though sinc(s) >= -1/pi allows larger eps for the boxcar specifically)."""
    res = vzf.verify_stolarsky_witness()
    c1_ub = res["c1_riem_hi"]
    assert c1_ub < Fraction(1)
    eps_test = Fraction(1, 2)
    assert Fraction(1) - eps_test * (Fraction(1) + Fraction(1) / c1_ub) < 0


def test_dual_wyd_endpoint_identity_exact():
    vzf.verify_dual_wyd_endpoint_rational()


def test_all_order_extreme_points_positivity_and_zeros():
    res = vzf.verify_all_order_extreme_points()
    assert res["binom_table"][1] == [Fraction(1), Fraction(1)]
    assert res["binom_table"][2] == [Fraction(3, 2), Fraction(2), Fraction(1, 2)]
    assert res["family_table"][(2, (Fraction(-1, 2),))] == [Fraction(3, 4), Fraction(1), Fraction(1, 2)]
    assert res["family_table"][(3, (Fraction(-1, 3),))] == [
        Fraction(17, 18), Fraction(55, 36), Fraction(5, 6), Fraction(1, 4)
    ]


def test_degree2_positive_root_fails_positivity():
    """Illustrative negative control: placing a positive root r = 1/2 in the degree-2 polynomial
    (cos theta - 1/2)^2 yields a negative cosine coefficient c_1 = -1 (showing the sufficient
    restriction r_j in [-1, 0) cannot be dropped unconditionally, though higher-degree examples
    with a positive root can still have all positive coefficients)."""
    c = [Fraction(1)]
    c = vzf.mul_cosine_poly_linear(c, Fraction(-1, 2), Fraction(1))
    c = vzf.mul_cosine_poly_linear(c, Fraction(-1, 2), Fraction(1))
    assert c == [Fraction(3, 4), Fraction(-1), Fraction(1, 2)]
    assert any(x < 0 for x in c)


def test_interval_ln_and_exp_monotonicity_and_identities():
    ln2 = vzf.interval_ln_pos(Fraction(2), terms=24)
    ln4 = vzf.interval_ln_pos(Fraction(4), terms=24)
    assert 2 * ln2[0] <= ln4[1] and ln4[0] <= 2 * ln2[1]
    ln_half = vzf.interval_ln_pos(Fraction(1, 2), terms=24)
    assert -ln2[1] <= ln_half[1] and ln_half[0] <= -ln2[0]
    e1 = vzf.interval_exp_nonneg(Fraction(1), terms=24)
    assert e1[0] > Fraction(2718281828, 1000000000)
    assert e1[1] < Fraction(2718281829, 1000000000)
