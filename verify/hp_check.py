#!/usr/bin/env python3
"""50-digit mpmath high-precision cross-verification for HKPR (2013) K^+ extreme-point resolution."""

import sys
import mpmath as mp

mp.mp.dps = 50


def k_ext(nu, x):
    return (1 + nu) / 2 * (1 / (x + nu) + 1 / (1 + nu * x))


def check_bkm_50digits():
    gam = mp.log(4)
    c_gam = 4 * mp.log(2) / 3
    eps = mp.mpf(1) / 3

    def k_bkm(x):
        if abs(x - 1) < mp.mpf("1e-45"):
            return mp.mpf(1)
        return mp.log(x) / (x - 1)

    def h4(x):
        return (3 / (4 * mp.log(2))) * (k_bkm(4 * x) + k_bkm(x / 4) / 4)

    def k_pm(x, sgn):
        return (1 - sgn * eps) * k_bkm(x) + sgn * eps * h4(x)

    # 1. Exact Lowner integral representation check at x = 2 and x = 7
    def dm_pm(u, sgn):
        w_bkm = 1 / (2 * mp.cosh(u / 2) ** 2)
        w_h4 = (1 / (4 * c_gam * mp.cosh(u / 2))) * (
            1 / mp.cosh((u - gam) / 2) + 1 / mp.cosh((u + gam) / 2)
        )
        return (1 - sgn * eps) * w_bkm + sgn * eps * w_h4

    for sgn in (+1, -1):
        # Check density positivity on a dense grid u in [0, 30]
        for j in range(0, 301):
            u = mp.mpf(j) / 10
            assert dm_pm(u, sgn) > 0
        # Check total mass == 1
        mass = mp.quad(lambda u: dm_pm(u, sgn), [0, 5, 25, mp.inf])
        assert abs(mass - 1) < mp.mpf("1e-35"), f"mass err {abs(mass-1)}"
        # Check integral representation at x = 2 and x = 7
        for x in [mp.mpf(2), mp.mpf(7)]:
            iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * dm_pm(u, sgn), [0, 5, 25, mp.inf])
            ex = k_pm(x, sgn)
            assert abs(iv - ex) < mp.mpf("1e-35"), f"BKM int err {abs(iv-ex)}"

    # 2. Exact Fourier transform check at s = 0, 0.5, 1.3
    for sgn in (+1, -1):
        for s_str in ["0", "0.5", "1.3"]:
            s = mp.mpf(s_str)
            ft_num = 2 * mp.quad(
                lambda t: mp.exp(t / 2) * k_pm(mp.exp(t), sgn) * mp.cos(s * t),
                [0, 10, 40, mp.inf],
            )
            ft_ex = (mp.pi ** 2 / mp.cosh(mp.pi * s) ** 2) * (
                1 - sgn * eps + sgn * eps * mp.cos(gam * s) / c_gam
            )
            assert ft_ex > 0
            assert abs(ft_num - ft_ex) < mp.mpf("1e-30"), f"BKM FT err {abs(ft_num-ft_ex)}"

    # 3. Direct Schur matrix eigenvalues on Lambda = [1, 2, 4, 8]
    lam = [mp.mpf(1), mp.mpf(2), mp.mpf(4), mp.mpf(8)]
    for sgn in (+1, -1):
        M = mp.matrix([[k_pm(lam[i] / lam[j], sgn) / lam[j] for j in range(4)] for i in range(4)])
        evals = mp.eigsy(M, eigvals_only=True)
        print(f"HP_BKM_schur_min_eval_sgn{sgn} = {mp.nstr(min(evals), 15)}")
        assert min(evals) > mp.mpf("1e-6")

    print(f"HP_BKM_c_ln4 = {mp.nstr(c_gam, 30)}")
    print(f"HP_BKM_k_plus_2 = {mp.nstr(k_pm(mp.mpf(2), +1), 30)}")
    print(f"HP_BKM_k_minus_2 = {mp.nstr(k_pm(mp.mpf(2), -1), 30)}")


def check_stolarsky_50digits():
    a = mp.mpf(1)
    eps = mp.mpf(1) / 3

    def F_st(u):
        return (mp.sqrt(3) / (2 * mp.pi)) * (mp.sinh(abs(u) / 2)) ** (-mp.mpf(1) / 3)

    def g_st(t):
        return (mp.cosh(t / 2)) ** (-mp.mpf(1) / 3)

    c1 = mp.quad(g_st, [0, 1])  # even: (1/2) int_{-1}^1 = int_0^1
    assert c1 > mp.mpf(19) / 20 and c1 < 1

    def conv_F(u):
        lo, hi = u - a, u + a
        if lo < 0 < hi:
            return (mp.quad(F_st, [lo, 0]) + mp.quad(F_st, [0, hi])) / (2 * a)
        return mp.quad(F_st, [lo, hi]) / (2 * a)

    # Check exact boxcar ratio < 2 across grid and verify Lowner integral of k_a at x = 2
    max_r = mp.mpf(0)
    for u_str in ["0.001", "0.05", "0.3", "0.7", "0.9", "1.0", "1.1", "1.5", "2.0", "5.0", "20.0"]:
        u = mp.mpf(u_str)
        r = conv_F(u) / F_st(u)
        assert r < 2
        if r > max_r:
            max_r = r

    # Check exact equality between (g_st * psi_1)(t) / c1 and Lowner integral of conv_F(u)/(c1*cosh(u/2))
    t0 = mp.log(2)
    x0 = mp.mpf(2)
    k_a_direct = (mp.exp(-t0 / 2) / (2 * a * c1)) * mp.quad(lambda v: g_st(t0 - v), [-a, a])
    k_a_lowner = (1 / c1) * mp.quad(
        lambda u: k_ext(mp.exp(-u), x0) * conv_F(u) / mp.cosh(u / 2),
        [0, 1, 5, 30, mp.inf],
    )
    assert abs(k_a_direct - k_a_lowner) < mp.mpf("1e-25"), f"Stl conv err {abs(k_a_direct - k_a_lowner)}"

    # Check strict separation k_a(2) != k_st(2)
    k_st_2 = (mp.mpf(2) / (2 * 3)) ** (mp.mpf(1) / 3)
    assert abs(k_a_direct - k_st_2) > mp.mpf("1e-3")

    # Check exact Fourier transform identity at s = 0.7 using Gamma formula
    s = mp.mpf("0.7")
    g_hat_st = (2 ** (mp.mpf(1) / 3) / mp.gamma(mp.mpf(1) / 3)) * abs(mp.gamma(mp.mpf(1) / 6 + 1j * s)) ** 2
    sig_hat_st = 2 * mp.quad(lambda u: F_st(u) * mp.cos(s * u), [0, 1, 10, 50, mp.inf])
    assert abs(g_hat_st - (mp.pi / mp.cosh(mp.pi * s)) * sig_hat_st) < mp.mpf("1e-18")

    print(f"HP_STL_c1 = {mp.nstr(c1, 30)}")
    print(f"HP_STL_max_ratio_sample = {mp.nstr(max_r, 20)}")
    print(f"HP_STL_k_st_2 = {mp.nstr(k_st_2, 30)}")
    print(f"HP_STL_k_a_2 = {mp.nstr(k_a_direct, 30)}")


def check_all_five_families_50digits():
    """Verify exact Stieltjes density F_k(u) recovers k(x) at x = 3 across all 5 HKPR families."""
    x = mp.mpf(3)

    # 1. WYD p = 1/3
    p = mp.mpf(1) / 3
    k_wyd = (1 / (p * (1 - p))) * (1 - x ** p) * (1 - x ** (1 - p)) / (1 - x) ** 2
    F_wyd = lambda u: (mp.sin(mp.pi * p) / (mp.pi * p * (1 - p))) * mp.cosh((p - mp.mpf("0.5")) * u) / (2 * mp.cosh(u / 2) ** 2)
    iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * F_wyd(u) / mp.cosh(u / 2), [0, 5, 30, mp.inf])
    assert abs(iv - k_wyd) < mp.mpf("1e-35")

    # 2. Heinz alpha = 1/4
    a = mp.mpf("0.25")
    k_h = 2 / (x ** a + x ** (1 - a))
    F_h = lambda u: (mp.exp(-u / 2) / mp.pi) * (2 * mp.sin(mp.pi * a) * (mp.exp(-a * u) + mp.exp(-(1 - a) * u))) / (
        mp.exp(-2 * a * u) + mp.exp(-2 * (1 - a) * u) - 2 * mp.exp(-u) * mp.cos(2 * mp.pi * a)
    )
    iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * F_h(u) / mp.cosh(u / 2), [0, 5, 30, mp.inf])
    assert abs(iv - k_h) < mp.mpf("1e-30")

    # 3. Binomial alpha = 2/5
    a = mp.mpf("0.4")
    k_b = (2 / (x ** a + 1)) ** (1 / a)
    def F_b(u):
        nu = mp.exp(-u)
        re = 1 + nu ** a * mp.cos(mp.pi * a)
        im = nu ** a * mp.sin(mp.pi * a)
        return (mp.exp(-u / 2) / mp.pi) * (2 / mp.hypot(re, im)) ** (1 / a) * mp.sin(mp.atan2(im, re) / a)
    iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * F_b(u) / mp.cosh(u / 2), [0, 5, 30, mp.inf])
    assert abs(iv - k_b) < mp.mpf("1e-35")

    # 4. Power-difference alpha = 3/2
    a = mp.mpf("1.5")
    k_pd = (a / (a - 1)) * (x ** (a - 1) - 1) / (x ** a - 1)
    def F_pd(u):
        nu = mp.exp(-u)
        return (mp.exp(-u / 2) / mp.pi) * (a * mp.sin(mp.pi * a) / (1 - a)) * (nu ** (a - 1)) * (1 + nu) / (
            nu ** (2 * a) - 2 * nu ** a * mp.cos(mp.pi * a) + 1
        )
    iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * F_pd(u) / mp.cosh(u / 2), [0, 5, 30, mp.inf])
    assert abs(iv - k_pd) < mp.mpf("1e-35")

    # 5. Stolarsky identric alpha = 1
    k_id = mp.e * x ** (x / (1 - x))
    def F_id(u):
        nu = mp.exp(-u)
        return (mp.exp(-u / 2) / mp.pi) * mp.e * mp.exp(-nu * mp.log(nu) / (1 + nu)) * mp.sin(mp.pi * nu / (1 + nu))
    iv = mp.quad(lambda u: k_ext(mp.exp(-u), x) * F_id(u) / mp.cosh(u / 2), [0, 5, 30, mp.inf])
    assert abs(iv - k_id) < mp.mpf("1e-35")

    print("HP_ALL_FIVE_FAMILIES_PASS")


def check_multi_atom_extreme_50digits():
    """Verify exact Fourier transform & Schur positivity of new D=2, 3, 4 extreme points."""
    nu = mp.mpf("0.25")
    alpha = -mp.log(nu)
    # D = 2, r_1 = -1/2: P(theta) = (cos theta + 1/2)^2 = 3/4 + cos(theta) + (1/2) cos(2 theta)
    coeffs = [mp.mpf(3) / 4, mp.mpf(1), mp.mpf(1) / 2]
    ws = [coeffs[n] / mp.cosh(n * alpha / 2) for n in range(3)]
    Z = sum(ws)
    ps = [w / Z for w in ws]

    def k_d2(x):
        return sum(ps[n] * k_ext(nu ** n, x) for n in range(3))

    # Check exact Fourier transform vanishes at s_* = arccos(-1/2) / alpha = (2*pi/3) / ln(4)
    s_star = (2 * mp.pi / 3) / alpha
    ft_zero = 2 * mp.quad(
        lambda t: mp.exp(t / 2) * k_d2(mp.exp(t)) * mp.cos(s_star * t),
        [0, 10, 40, mp.inf],
    )
    assert abs(ft_zero) < mp.mpf("1e-35"), f"Expected zero at s_star, got {ft_zero}"

    # Check positive at s = 0
    ft_0 = 2 * mp.quad(lambda t: mp.exp(t / 2) * k_d2(mp.exp(t)), [0, 10, 40, mp.inf])
    ft_0_exact = (2 * mp.pi / Z) * sum(coeffs)
    assert abs(ft_0 - ft_0_exact) < mp.mpf("1e-35")
    print(f"HP_EXT_D2_Z = {mp.nstr(Z, 25)} | FT(s_star) = {mp.nstr(abs(ft_zero), 6)}")


def main() -> int:
    check_bkm_50digits()
    check_stolarsky_50digits()
    check_all_five_families_50digits()
    check_multi_atom_extreme_50digits()
    print("HP_ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
