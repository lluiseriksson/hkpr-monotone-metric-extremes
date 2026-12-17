# Refutation of Both Extreme-Point Conjectures of Hiai, Kosaki, Petz, and Ruskai (LAA 2013) and All-Order Extreme-Point Families of $\mathcal{K}^+$

Author: **Lluis Eriksson**

This repository accompanies the paper *Refutation of Both Extreme-Point Conjectures of Hiai, Kosaki, Petz, and Ruskai for Completely Positive Monotone-Metric Maps and All-Order Extreme-Point Families of $\mathcal{K}^+$* (`paper/main.pdf`).

## Summary of Results

1. **Exact Bochner-Lowner Fourier Duality & Universal Non-Extremality (Theorem 1.1):** Proves $\widehat{g}_k(s) = \pi \operatorname{sech}(\pi s)\,\widehat{\sigma}_k(s)$ and a general logarithmic-convolution midpoint decomposition and infinite-dimensional face criterion for $\mathcal{K}^+$.
2. **Refutation of HKPR Conjecture 1 (Theorem 1.2):** Disproves extremality of the BKM function $k_1^{\mathrm{WYD}}(x) = (\log x)/(x-1)$ (Hiai, Kosaki, Petz, and Ruskai, *Linear Algebra Appl.* 439, 2013, Example 4.8) via an explicit elementary shift family $h_\lambda$ (concrete rational witness $\lambda=4$, $\varepsilon=1/3$) and proves $\dim \operatorname{face}_{\mathcal{K}^+}(k_p^{\mathrm{WYD}}) = \infty$ for all $p \in [0, 1]$.
3. **Refutation of HKPR Conjecture 2 (Theorem 1.3):** Disproves extremality of the dual Stolarsky function $\widehat{k}_{-2}^{\mathrm{St}}(x) = (2/(x(1+x)))^{1/3}$ (HKPR 2013, Example 4.9) via exact Stieltjes density $F_{\mathrm{St}}(u) = \frac{\sqrt{3}}{2\pi}(\sinh(|u|/2))^{-1/3}$ and an elementary boxcar convolution bound (concrete witness $a=1$, $\varepsilon=1/3$), proving $\dim \operatorname{face}_{\mathcal{K}^+}(\widehat{k}_{-2}^{\mathrm{St}}) = \infty$.
4. **Complete Classification Across All Five Classical HKPR Families (Theorem 1.4):** Proves that among all five classical families in HKPR (2013, Section 4.2, Examples 4.5 to 4.9), the only extreme points of $\mathcal{K}^+$ are $2/(1+x)$ and $x^{-1/2}$.
5. **All-Order Multi-Atom Extreme-Point Families (Theorem 1.5):** Constructs explicit $(D+1)$-atom extreme points of $\mathcal{K}^+$ for every integer $D \ge 1$, recovering HKPR Theorem 6.2 at $D = 1$.

## Verification Layers

```bash
# 1. Exact zero-float rational and interval verification (AST (0,0,0))
python3 verify/verify_zero_float.py

# 2. 50-digit mpmath high-precision verification
python3 verify/hp_check.py

# 3. Adversarial test suite
pytest -W error -v

# 4. Pure Init-only Lean 4.36.0 formalization and axiom audit
cd lean && lake build && lake env lean AuditAxioms.lean
```
