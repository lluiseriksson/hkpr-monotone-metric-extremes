#!/usr/bin/env python3
"""Zero-float exact rational & interval verification for HKPR (2013) K^+ extreme-point resolution.

Uses ONLY Python standard library integer and Fraction arithmetic (AST (0,0,0):
zero float literals, zero float() calls, zero math/numpy/scipy/mpmath imports).
"""

import ast
import sys
from fractions import Fraction


def assert_ast_zero_float(filepath: str) -> tuple[int, int, int]:
    """Verify AST has (0 float literals, 0 float/complex calls, 0 forbidden imports)."""
    with open(filepath, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=filepath)
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "sympy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden:
                bad_imports += 1
    assert (float_lits, float_calls, bad_imports) == (0, 0, 0), (
        f"AST violation: {(float_lits, float_calls, bad_imports)}"
    )
    return (float_lits, float_calls, bad_imports)


# =============================================================================
# 1. Exact rational interval primitives (Taylor series with rigorous tail bounds)
# =============================================================================

def interval_ln_pos(x: Fraction, terms: int = 24) -> tuple[Fraction, Fraction]:
    """Rigorous rational interval [lo, hi] containing ln(x) for rational x > 0.

    Uses range reduction x = 2^k * r with r in [3/4, 3/2] and arctanh series
    ln(r) = 2 * sum_{j>=0} y^{2j+1} / (2j+1), y = (r-1)/(r+1), |y| <= 1/5 < 1.
    """
    assert x > 0
    if x == 1:
        return (Fraction(0), Fraction(0))

    # First compute certified interval for ln(2) using y = (2-1)/(2+1) = 1/3 < 1
    def _ln_direct(r: Fraction, n_terms: int) -> tuple[Fraction, Fraction]:
        y = (r - 1) / (r + 1)
        assert abs(y) < 1, "Series requires |y| < 1"
        y2 = y * y
        s = Fraction(0)
        ypow = y
        for j in range(n_terms):
            s += ypow / (2 * j + 1)
            ypow *= y2
        # Tail: sum_{j >= n_terms} y^{2j+1}/(2j+1)
        # Bound: |tail| <= |y|^{2*n_terms+1} / ((2*n_terms+1) * (1 - y^2))
        rem = abs(ypow) / ((2 * n_terms + 1) * (1 - y2))
        if y >= 0:
            return (2 * s, 2 * (s + rem))
        else:
            return (2 * (s - rem), 2 * s)

    ln2_lo, ln2_hi = _ln_direct(Fraction(2), terms)

    # Range reduce x = 2^k * r with r in [3/4, 3/2]
    k = 0
    r = x
    while r > Fraction(3, 2):
        r /= 2
        k += 1
    while r < Fraction(3, 4):
        r *= 2
        k -= 1
    assert Fraction(3, 4) <= r <= Fraction(3, 2)
    lr_lo, lr_hi = _ln_direct(r, terms)
    if k >= 0:
        return (k * ln2_lo + lr_lo, k * ln2_hi + lr_hi)
    else:
        return (k * ln2_hi + lr_lo, k * ln2_lo + lr_hi)


def interval_exp_nonneg(q: Fraction, terms: int = 28) -> tuple[Fraction, Fraction]:
    """Rigorous rational interval [lo, hi] containing exp(q) for rational q >= 0."""
    assert q >= 0
    assert terms > q, "Require N > q for geometric tail bound"
    s = Fraction(0)
    term = Fraction(1)
    for k in range(terms):
        s += term
        term = term * q / (k + 1)
    # Tail: sum_{k >= terms} q^k / k! <= term * (1 / (1 - q / (terms + 1)))
    denom = 1 - q / (terms + 1)
    assert denom > 0
    rem = term / denom
    return (s, s + rem)


def interval_inv(iv: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    lo, hi = iv
    assert lo > 0
    return (Fraction(1) / hi, Fraction(1) / lo)


def interval_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def interval_sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] - b[1], a[1] - b[0])


def interval_mul(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    prods = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(prods), max(prods))


def interval_scale(c: Fraction, a: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    if c >= 0:
        return (c * a[0], c * a[1])
    return (c * a[1], c * a[0])


# =============================================================================
# 2. Theorem 1.2: BKM witness (lambda = 4, eps = 1/3)
# =============================================================================

def verify_bkm_witness() -> dict:
    ln2_lo, ln2_hi = interval_ln_pos(Fraction(2), terms=26)
    # gamma = ln(4) = 2 ln(2), cosh(gamma/2) = (2 + 1/2)/2 = 5/4
    # c_gamma = gamma / (2 sinh(gamma/2)) = (2 ln 2) / (2 - 1/2) = 4 ln(2) / 3
    C_bkm = Fraction(5, 4)
    c_lo = Fraction(4, 3) * ln2_lo
    c_hi = Fraction(4, 3) * ln2_hi
    assert c_lo > Fraction(92419624, 100000000)
    assert c_hi < Fraction(92419625, 100000000)
    assert Fraction(0) < c_lo <= c_hi < Fraction(1)

    eps = Fraction(1, 3)
    # Fourier bound: eps <= c / (1 + c)  <=>  1 - eps * (1 + 1/c) >= 0
    # Lower bound on 1 - eps*(1 + 1/c) uses c_lo:
    four_margin_lo = Fraction(1) - eps * (Fraction(1) + Fraction(1) / c_lo)
    four_margin_hi = Fraction(1) - eps * (Fraction(1) + Fraction(1) / c_hi)
    assert four_margin_lo > Fraction(3059, 10000)

    # Lowner bound: eps <= c / (C - c)  <=>  1 + eps - eps * C / c >= 0
    lown_margin_lo = Fraction(1) + eps - eps * C_bkm / c_lo
    lown_margin_hi = Fraction(1) + eps - eps * C_bkm / c_hi
    assert lown_margin_lo > Fraction(8824, 10000)

    # Exact eps_max interval
    eps_max_lo = c_lo / (Fraction(1) + c_lo)
    eps_max_hi = c_hi / (Fraction(1) + c_hi)
    assert eps < eps_max_lo
    # Also verify C - c < 1 + c so Fourier bound is the active bottleneck
    assert C_bkm - c_lo < Fraction(1) + c_lo

    # Evaluate k_+(x), k_-(x) via certified intervals on exact rational test points
    # and check symmetry x * k_pm(x) == k_pm(1/x) and Schur matrix PD on Lambda = [1, 2, 4, 8]
    def iv_k_bkm(x: Fraction) -> tuple[Fraction, Fraction]:
        if x == 1:
            return (Fraction(1), Fraction(1))
        lnx = interval_ln_pos(x, terms=24)
        return interval_scale(Fraction(1) / (x - 1), lnx)

    def iv_h4(x: Fraction) -> tuple[Fraction, Fraction]:
        # h_4(x) = (3 / (4 ln 2)) * ( ln(4x)/(4x - 1) + ln(x/4)/(x - 4) )
        # Note ln(x/4)/(x - 4) = (1/4) * k_bkm(x/4)
        t1 = iv_k_bkm(4 * x)
        t2 = interval_scale(Fraction(1, 4), iv_k_bkm(x / 4))
        total = interval_add(t1, t2)
        pref = interval_inv((c_lo, c_hi))  # 1 / c_{ln 4} = 3 / (4 ln 2)
        return interval_mul(pref, total)

    def iv_k_pm(x: Fraction, sign: int) -> tuple[Fraction, Fraction]:
        kb = iv_k_bkm(x)
        h4 = iv_h4(x)
        if sign > 0:
            return interval_add(interval_scale(Fraction(1) - eps, kb), interval_scale(eps, h4))
        else:
            return interval_sub(interval_scale(Fraction(1) + eps, kb), interval_scale(eps, h4))

    # Check normalization, midpoint, symmetry, and separation k_+ != k_- at x = 2
    for x in [Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4), Fraction(8)]:
        kp = iv_k_pm(x, +1)
        km = iv_k_pm(x, -1)
        kb = iv_k_bkm(x)
        mid = interval_scale(Fraction(1, 2), interval_add(kp, km))
        # mid interval must overlap kb interval
        assert mid[0] <= kb[1] and kb[0] <= mid[1]
        # symmetry: x * k_pm(x) overlaps k_pm(1/x)
        kp_inv = iv_k_pm(Fraction(1) / x, +1)
        xkp = interval_scale(x, kp)
        assert xkp[0] <= kp_inv[1] and kp_inv[0] <= xkp[1]

    # Strict separation at x = 2: h_4(2) != k_bkm(2)
    kp2 = iv_k_pm(Fraction(2), +1)
    km2 = iv_k_pm(Fraction(2), -1)
    assert km2[1] < kp2[0], f"Expected strict separation at x=2: {km2} vs {kp2}"

    # Verify Schur matrix M_{ij} = k_pm(lam_i / lam_j) is strictly positive definite
    # via Sylvester's criterion (exact interval determinant of all leading principal minors)
    # on Lambda = [1, 2, 4, 8]
    def det_interval(M):
        n = len(M)
        if n == 1:
            return M[0][0]
        if n == 2:
            return interval_sub(interval_mul(M[0][0], M[1][1]), interval_mul(M[0][1], M[1][0]))
        acc = (Fraction(0), Fraction(0))
        for j in range(n):
            sub = [[M[r][c] for c in range(n) if c != j] for r in range(1, n)]
            term = interval_mul(M[0][j], det_interval(sub))
            if j % 2 == 0:
                acc = interval_add(acc, term)
            else:
                acc = interval_sub(acc, term)
        return acc

    lam = [Fraction(1), Fraction(2), Fraction(4), Fraction(8)]
    schur_minors = {}
    for label, sgn in [("k_plus", +1), ("k_minus", -1)]:
        M = [[interval_scale(Fraction(1) / lam[j], iv_k_pm(lam[i] / lam[j], sgn)) for j in range(4)] for i in range(4)]
        minors = []
        for k in range(1, 5):
            sub = [[M[i][j] for j in range(k)] for i in range(k)]
            d = det_interval(sub)
            assert d[0] > 0, f"Schur minor {k} not strictly positive for {label}: {d}"
            minors.append(d)
        schur_minors[label] = minors

    return {
        "c_lo": c_lo,
        "c_hi": c_hi,
        "C_bkm": C_bkm,
        "eps": eps,
        "eps_max_lo": eps_max_lo,
        "eps_max_hi": eps_max_hi,
        "four_margin_lo": four_margin_lo,
        "lown_margin_lo": lown_margin_lo,
        "kp2": kp2,
        "km2": km2,
        "schur_minors": schur_minors,
    }


# =============================================================================
# 3. Theorem 1.3: Dual Stolarsky witness (a = 1, eps = 1/3)
# =============================================================================

def verify_stolarsky_witness() -> dict:
    # Exact Taylor intervals for e, e^{1/2}, e^{-1}, sinh(1), cosh(1/2)
    e1_lo, e1_hi = interval_exp_nonneg(Fraction(1), terms=26)
    eh_lo, eh_hi = interval_exp_nonneg(Fraction(1, 2), terms=24)
    em1_lo, em1_hi = interval_inv((e1_lo, e1_hi))
    emh_lo, emh_hi = interval_inv((eh_lo, eh_hi))

    sinh1_lo = (e1_lo - em1_hi) / 2
    sinh1_hi = (e1_hi - em1_lo) / 2
    cosh_half_lo = (eh_lo + emh_lo) / 2
    cosh_half_hi = (eh_hi + emh_hi) / 2

    # 1. Verify M_1(1)^3 = (27/4) * sinh(1) < 8 = 2^3 (exact integer bound C = 2 on (0, 2])
    m1_cube_hi = Fraction(27, 4) * sinh1_hi
    assert sinh1_hi < Fraction(32, 27), f"Expected sinh(1) < 32/27, got {sinh1_hi}"
    assert m1_cube_hi < Fraction(8), f"Expected (27/4)*sinh(1) < 8, got {m1_cube_hi}"

    # 2. Verify M_2(1)^3 = e^{1/2} / (1 - e^{-1}) < 8 = 2^3 (exact integer bound C = 2 on [2, inf))
    denom_lo = Fraction(1) - em1_hi
    assert denom_lo > 0
    m2_cube_hi = eh_hi / denom_lo
    assert m2_cube_hi < Fraction(8), f"Expected e^(1/2)/(1-e^-1) < 8, got {m2_cube_hi}"

    # Hence R_1(u) <= C_st = 2 for ALL u in (0, inf)!
    C_st = Fraction(2)

    # 3. Lower bound c_1 = (1/2) int_{-1}^{1} cosh(t/2)^{-1/3} dt >= cosh(1/2)^{-1/3} > 19/20
    # Equivalently cosh(1/2) < (20/19)^3 = 8000/6859
    assert cosh_half_hi < Fraction(8000, 6859), f"Expected cosh(1/2) < 8000/6859, got {cosh_half_hi}"
    c1_lb = Fraction(19, 20)

    # 4. Also compute a tighter composite-Riemann certified interval for c_1 (monotone decreasing on [0,1])
    # Since f(t) = cosh(t/2)^{-1/3} is strictly decreasing on [0, 1], with n = 64 subintervals:
    # (1/n) sum_{j=1}^n f(j/n) <= c_1 <= (1/n) sum_{j=0}^{n-1} f(j/n)
    # Using exact rational bisection for cube root of cosh(t/2)!
    def iv_cbrt(iv: tuple[Fraction, Fraction], iters: int = 50) -> tuple[Fraction, Fraction]:
        lo_x, hi_x = iv
        assert lo_x > 0
        # find rational a with a^3 <= lo_x and b with b^3 >= hi_x
        a_lo, a_hi = Fraction(0), max(Fraction(1), hi_x)
        for _ in range(iters):
            mid = (a_lo + a_hi) / 2
            if mid * mid * mid <= lo_x:
                a_lo = mid
            else:
                a_hi = mid
        b_lo, b_hi = a_lo, max(Fraction(1), hi_x)
        for _ in range(iters):
            mid = (b_lo + b_hi) / 2
            if mid * mid * mid >= hi_x:
                b_hi = mid
            else:
                b_lo = mid
        assert a_lo**3 <= lo_x and b_hi**3 >= hi_x
        return (a_lo, b_hi)

    n_grid = 64
    f_vals = []
    for j in range(n_grid + 1):
        t = Fraction(j, 2 * n_grid)  # t/2 for grid point j/n in [0, 1]
        et = interval_exp_nonneg(t, terms=20)
        emt = interval_inv(et)
        ch = ((et[0] + emt[0]) / 2, (et[1] + emt[1]) / 2)
        cb = iv_cbrt(ch, iters=45)
        f_vals.append(interval_inv(cb))
    c1_riem_lo = sum(f_vals[j][0] for j in range(1, n_grid + 1)) / n_grid
    c1_riem_hi = sum(f_vals[j][1] for j in range(0, n_grid)) / n_grid
    assert c1_lb < c1_riem_lo < c1_riem_hi < Fraction(1)

    # 5. Verify concrete witness eps = 1/3 with C_st = 2 and elementary c1 >= 19/20
    eps = Fraction(1, 3)
    four_margin_lb = Fraction(1) - eps * (Fraction(1) + Fraction(1) / c1_lb)
    lown_margin_lb = Fraction(1) + eps - eps * C_st / c1_lb
    assert four_margin_lb == Fraction(6, 19)
    assert lown_margin_lb == Fraction(12, 19)
    assert four_margin_lb > 0 and lown_margin_lb > 0

    return {
        "sinh1_hi": sinh1_hi,
        "cosh_half_hi": cosh_half_hi,
        "m1_cube_hi": m1_cube_hi,
        "m2_cube_hi": m2_cube_hi,
        "C_st": C_st,
        "c1_lb": c1_lb,
        "c1_riem_lo": c1_riem_lo,
        "c1_riem_hi": c1_riem_hi,
        "eps": eps,
        "four_margin_lb": four_margin_lb,
        "lown_margin_lb": lown_margin_lb,
    }


# =============================================================================
# 4. Theorem 1.5: All-order multi-atom extreme points of K^+
# =============================================================================

def mul_cosine_poly_linear(coeffs: list[Fraction], b0: Fraction, b1: Fraction) -> list[Fraction]:
    """Multiply sum_{n=0}^p coeffs[n] cos(n theta) by (b0 + b1 cos theta)."""
    p = len(coeffs) - 1
    assert p >= 0
    out = [Fraction(0) for _ in range(p + 2)]
    for n, a_n in enumerate(coeffs):
        # b0 * a_n * cos(n theta)
        out[n] += b0 * a_n
        # b1 * a_n * cos(n theta) * cos(theta)
        if n == 0:
            out[1] += b1 * a_n
        else:
            out[n - 1] += Fraction(1, 2) * b1 * a_n
            out[n + 1] += Fraction(1, 2) * b1 * a_n
    return out


def eval_cosine_poly_at_x(coeffs: list[Fraction], x: Fraction) -> Fraction:
    """Evaluate sum c_n T_n(x) via Chebyshev recurrence T_0=1, T_1=x, T_{n+1}=2x T_n - T_{n-1}."""
    if not coeffs:
        return Fraction(0)
    t_prev = Fraction(1)
    acc = coeffs[0] * t_prev
    if len(coeffs) == 1:
        return acc
    t_curr = x
    acc += coeffs[1] * t_curr
    for n in range(2, len(coeffs)):
        t_next = 2 * x * t_curr - t_prev
        acc += coeffs[n] * t_next
        t_prev, t_curr = t_curr, t_next
    return acc


def eval_cosine_poly_deriv_at_x(coeffs: list[Fraction], x: Fraction) -> Fraction:
    """Evaluate d/dx sum c_n T_n(x) = sum_{n>=1} n c_n U_{n-1}(x)."""
    if len(coeffs) <= 1:
        return Fraction(0)
    u_prev = Fraction(1)  # U_0
    acc = coeffs[1] * u_prev
    if len(coeffs) == 2:
        return acc
    u_curr = 2 * x  # U_1
    acc += 2 * coeffs[2] * u_curr
    for n in range(3, len(coeffs)):
        u_next = 2 * x * u_curr - u_prev
        acc += n * coeffs[n] * u_next
        u_prev, u_curr = u_curr, u_next
    return acc


def verify_all_order_extreme_points() -> dict:
    # 1. Binomial family P_D(theta) = (1 + cos theta)^D for D = 1..12
    binom_ok = True
    def int_comb(n: int, k: int) -> int:
        if k < 0 or k > n:
            return 0
        res = 1
        for i in range(1, min(k, n - k) + 1):
            res = res * (n - i + 1) // i
        return res

    binom_table = {}
    coeffs = [Fraction(1)]
    for D in range(1, 13):
        coeffs = mul_cosine_poly_linear(coeffs, Fraction(1), Fraction(1))
        assert len(coeffs) == D + 1
        assert all(c > 0 for c in coeffs), f"Non-positive coeff at D={D}: {coeffs}"
        # Check exact closed-form binomial formula:
        # c_0 = C(2D, D) / 2^D, c_n = C(2D, D-n) / 2^{D-1} for n >= 1
        assert coeffs[0] == Fraction(int_comb(2 * D, D), 1 << D)
        for n in range(1, D + 1):
            assert coeffs[n] == Fraction(int_comb(2 * D, D - n), 1 << (D - 1))
        # Check root at x = -1 and value at x = 1 is 2^D
        assert eval_cosine_poly_at_x(coeffs, Fraction(-1)) == 0
        assert eval_cosine_poly_at_x(coeffs, Fraction(1)) == Fraction(1 << D)
        if D <= 4:
            binom_table[D] = list(coeffs)

    # 2. Multi-root families P_{D,r}(theta) = (1 + cos theta)^{D mod 2} * prod (cos theta - r_j)^2
    test_families = [
        (1, []),
        (2, [Fraction(-1, 2)]),
        (3, [Fraction(-1, 3)]),
        (4, [Fraction(-1, 4), Fraction(-3, 4)]),
        (5, [Fraction(-1, 5), Fraction(-2, 3)]),
        (6, [Fraction(-1, 6), Fraction(-1, 2), Fraction(-5, 6)]),
    ]
    family_table = {}
    for D, roots in test_families:
        c = [Fraction(1)]
        if D % 2 == 1:
            c = mul_cosine_poly_linear(c, Fraction(1), Fraction(1))
        for r in roots:
            assert Fraction(-1) <= r < Fraction(0)
            # multiply by (-r + cos theta) twice
            c = mul_cosine_poly_linear(c, -r, Fraction(1))
            c = mul_cosine_poly_linear(c, -r, Fraction(1))
        assert len(c) == D + 1
        assert all(val > 0 for val in c), f"Non-positive coeff for D={D}, roots={roots}: {c}"
        # Verify exact zeros and double zeros in x = cos(theta)
        if D % 2 == 1:
            assert eval_cosine_poly_at_x(c, Fraction(-1)) == 0
        for r in roots:
            assert eval_cosine_poly_at_x(c, r) == 0
            assert eval_cosine_poly_deriv_at_x(c, r) == 0
        # Verify nonnegativity on dense rational grid x in [-1, 1]
        for j in range(-40, 41):
            x = Fraction(j, 40)
            assert eval_cosine_poly_at_x(c, x) >= 0
        family_table[(D, tuple(roots))] = list(c)

    # 3. Verify D=1 matches HKPR Theorem 6.2 exact formula p_1 = 2*sqrt(nu) / (1 + sqrt(nu))^2
    # For rational square nu = s^2 with s in (0, 1): cosh(alpha/2) = (1 + s^2) / (2s)
    for s in [Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(3, 4), Fraction(4, 5)]:
        nu = s * s
        ch = (Fraction(1) + nu) / (2 * s)  # cosh(alpha/2) = (1+nu)/(2 sqrt(nu))
        w0 = Fraction(1)
        w1 = Fraction(1) / ch
        p1 = w1 / (w0 + w1)
        hkpr_lambda = (2 * s) / ((Fraction(1) + s) ** 2)
        assert p1 == hkpr_lambda, f"HKPR mismatch at s={s}: {p1} vs {hkpr_lambda}"

    return {
        "binom_table": binom_table,
        "family_table": family_table,
    }


def fmt_down(q: Fraction, digits: int = 12) -> str:
    """Exact downward-rounded (floor) decimal string: parsed value <= q."""
    scale = 10 ** digits
    # Python integer floor division // always rounds toward -infinity
    scaled = (q.numerator * scale) // q.denominator
    sign = "-" if scaled < 0 else ""
    a = abs(scaled)
    return f"{sign}{a // scale}.{a % scale:0{digits}d}"


def fmt_up(q: Fraction, digits: int = 12) -> str:
    """Exact upward-rounded (ceiling) decimal string: parsed value >= q."""
    scale = 10 ** digits
    # ceil(a / b) = -((-a) // b) for b > 0
    scaled = -((-q.numerator * scale) // q.denominator)
    sign = "-" if scaled < 0 else ""
    a = abs(scaled)
    return f"{sign}{a // scale}.{a % scale:0{digits}d}"


def verify_dual_wyd_endpoint_rational() -> None:
    """Exact rational identity k_hat_{3/2}^{WYD}(s^2) = (3/4)*(1/s) + (1/4)*k_{3/2}^{PD}(s^2) for s > 0."""
    for s in [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(2), Fraction(3), Fraction(5, 2)]:
        x = s * s
        # k_hat_{3/2}^{WYD}(x) = (3/4) * s^{-1} * (1 - x)^2 / ((1 - s^3)*(1 - s))
        lhs = Fraction(3, 4) * (Fraction(1) / s) * ((1 - x) ** 2) / ((1 - s ** 3) * (1 - s))
        k_pd_32 = Fraction(3) / (1 + s + x)
        rhs = Fraction(3, 4) * (Fraction(1) / s) + Fraction(1, 4) * k_pd_32
        assert lhs == rhs, f"Dual WYD q=1/2 identity failed at s={s}: {lhs} vs {rhs}"


def verify_extra_paper_rationals() -> None:
    """Verify exact rational intermediate inequalities displayed in Sections 3 and 4."""
    # Section 3 Step 3: 4/3 - (5/12)*(1000/924) == 2446/2772 == 1223/1386 > 4/5
    bkm_lown_exact = Fraction(4, 3) - Fraction(5, 12) * Fraction(1000, 924)
    assert bkm_lown_exact == Fraction(1223, 1386)
    assert bkm_lown_exact > Fraction(4, 5)
    # Section 3 Step 3: 1 - (1/3)*(1 + 1000/924) == 212/693 > 3/10
    bkm_four_exact = Fraction(1) - Fraction(1, 3) * (Fraction(1) + Fraction(1000, 924))
    assert bkm_four_exact == Fraction(212, 693)
    assert bkm_four_exact > Fraction(3, 10)
    # Section 4 Step 3: e^{1/2} < 33/20, 1 - e^{-1} > 3/5 => ratio < 11/4 < 8
    e1_lo, e1_hi = interval_exp_nonneg(Fraction(1), terms=26)
    eh_lo, eh_hi = interval_exp_nonneg(Fraction(1, 2), terms=24)
    em1_lo, em1_hi = interval_inv((e1_lo, e1_hi))
    assert eh_hi < Fraction(33, 20)
    assert Fraction(1) - em1_hi > Fraction(3, 5)
    assert Fraction(33, 20) / Fraction(3, 5) == Fraction(11, 4)
    assert Fraction(11, 4) < Fraction(8)


def main() -> int:
    ast_counts = assert_ast_zero_float(__file__)
    bkm = verify_bkm_witness()
    stl = verify_stolarsky_witness()
    ext = verify_all_order_extreme_points()
    verify_dual_wyd_endpoint_rational()
    verify_extra_paper_rationals()

    print(f"AST_ZERO_FLOAT = {ast_counts}")
    print(f"BKM_c_ln4_interval = [{fmt_down(bkm['c_lo'])}, {fmt_up(bkm['c_hi'])}]")
    print(f"BKM_eps_max_interval = [{fmt_down(bkm['eps_max_lo'])}, {fmt_up(bkm['eps_max_hi'])}]")
    print(f"BKM_eps_1_3_fourier_margin_lb = {fmt_down(bkm['four_margin_lo'])}")
    print(f"BKM_eps_1_3_lowner_margin_lb = {fmt_down(bkm['lown_margin_lo'])}")
    print(f"BKM_k_plus_at_2 = [{fmt_down(bkm['kp2'][0])}, {fmt_up(bkm['kp2'][1])}]")
    print(f"BKM_k_minus_at_2 = [{fmt_down(bkm['km2'][0])}, {fmt_up(bkm['km2'][1])}]")
    for lbl in ("k_plus", "k_minus"):
        ms = [fmt_down(m[0], 10) for m in bkm["schur_minors"][lbl]]
        print(f"BKM_schur_minors_{lbl}_lb = {ms}")
    print(f"STL_sinh1_ub = {fmt_up(stl['sinh1_hi'])} < 32/27")
    print(f"STL_M1_cube_ub = {fmt_up(stl['m1_cube_hi'])} < 8")
    print(f"STL_M2_cube_ub = {fmt_up(stl['m2_cube_hi'])} < 8")
    print(f"STL_cosh_half_ub = {fmt_up(stl['cosh_half_hi'])} < 8000/6859")
    print(f"STL_c1_riem_interval = [{fmt_down(stl['c1_riem_lo'])}, {fmt_up(stl['c1_riem_hi'])}]")
    print(f"STL_eps_1_3_fourier_margin_lb = {stl['four_margin_lb']} ({fmt_down(stl['four_margin_lb'])})")
    print(f"STL_eps_1_3_lowner_margin_lb = {stl['lown_margin_lb']} ({fmt_down(stl['lown_margin_lb'])})")
    for (D, roots), coeffs in ext["family_table"].items():
        if D <= 4:
            print(f"EXT_D{D}_roots_{roots} = {[str(x) for x in coeffs]}")
    z_d2 = Fraction(3, 4) + Fraction(4, 5) + Fraction(4, 17)
    assert z_d2 == Fraction(607, 340)
    print(f"EXT_D2_Z_nu_1_4 = {z_d2} ({fmt_down(z_d2, 12)})")
    print("VERIFY_ZERO_FLOAT_ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
