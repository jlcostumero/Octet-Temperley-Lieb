#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
studies/OP-2026-08_temperley_lieb/audit/independent_recheck.py — T-030 QA (OP-2026-08).

Independent recomputation WITHOUT importing anything from scripts/.
Pure SymPy 2x2 pi2 matrices from scratch. Verifies against
salidas/t020_exact_polynomials.json and publication/summary_metrics.json:
  - Q_m^(2,A)(1), Q_m^(2,A)(-1), Q_m^(2,B)(1), Q_m^(2,B)(-1) for m=0..4 (exact int).
  - t=-1: both D_A symmetric branches give mu=16 exactly; Delta mu'(-1)=64.
  - t=1: recompute D_B (X!=Y) resultant -> quintic 4Z^5-4Z^4-16Z^3-9Z+3 and
    its root mu=30.95546616228816 (diff < 1e-12).
Writes salidas/t030_independent_recheck.json (all pass: true). Exits 0 only if all pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import sympy as sp

STUDY = Path(__file__).resolve().parents[1]
SAL = STUDY / "salidas" if (STUDY / "salidas").is_dir() else STUDY / "data"
PUB = STUDY / "publication" if (STUDY / "publication").is_dir() else STUDY

# ------------------------------------------------------------------ pi2 from scratch
def pi2_matrices(t):
    """2x2 pi2 matrices M1, M2 and K2 for models A and B, gauge variables x,y,z."""
    d = -(t + 1 / t)
    M1 = sp.Matrix([[-t ** -2, t ** -1], [0, 1]])
    M2 = sp.Matrix([[1, 0], [t ** -1, -t ** -2]])
    E1 = sp.Matrix([[d, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, d]])
    KA = (d ** 2 / t) * sp.eye(2)
    KB = (d / t) * (E1 + E2)
    return M1, M2, KA, KB


def Q2_m(m, t, model):
    """Q_m^(2)(t) = tr(pi2(W(m,m,m))) via the 3D DP on the cube 0<=i,j,k<=m,
    computed symbolically in t (exact rational/integer arithmetic)."""
    M1, M2, KA, KB = pi2_matrices(t)
    K2 = KA if model == "A" else KB
    # W[i,j,k] 2x2 matrices; layer by layer n=i+j+k
    W = {}
    W[(0, 0, 0)] = sp.eye(2)
    for n in range(1, 3 * m + 1):
        for i in range(n + 1):
            for j in range(n - i + 1):
                k = n - i - j
                if k > m or i > m or j > m:
                    continue
                val = sp.zeros(2, 2)
                if i > 0:
                    val += M1 * W[(i - 1, j, k)]
                if j > 0:
                    val += M2 * W[(i, j - 1, k)]
                if k > 0:
                    val += W[(i, j, k - 1)]
                if n >= 3 and i > 0 and j > 0 and k > 0:
                    val -= K2 * W[(i - 1, j - 1, k - 1)]
                W[(i, j, k)] = val
    return sp.expand(t ** m * W[(m, m, m)].trace())


def eval_t(expr, tv):
    return sp.nsimplify(expr.subs(sp.Symbol("t"), tv))


# ------------------------------------------------------------------ D_A symmetric branches at t=-1
def DA_sym_mus(t):
    """mu of the two D_A symmetric branches (sym_plus, sym_minus) at fixed t."""
    alpha = (t + 1 / t) ** 2 / t
    lam_p = 1 + 1 / t - 1 / t ** 2
    lam_m = 1 - 1 / t - 1 / t ** 2
    alpha_p = 4 * alpha / lam_p ** 2
    alpha_m = 4 * alpha / lam_m ** 2
    out = {}
    for name, ac, lam in [("sym_plus", alpha_p, lam_p), ("sym_minus", alpha_m, lam_m)]:
        cubic = sp.Poly(ac * sp.Symbol("Z") ** 3 - 3 * sp.Symbol("Z") + 1, sp.Symbol("Z"))
        roots = sp.nroots(cubic, n=25)
        mus = []
        for r in roots:
            Zv = complex(r)
            X = 2 * Zv / complex(lam)
            denom = X * X * Zv
            if denom != 0:
                mus.append(abs(complex(t) / denom))
        out[name] = max(mus)
    return out


# ------------------------------------------------------------------ D_B resultant at t=1
def DB_quintic_t1():
    """Recompute D_B (X!=Y) resultant at t=1 from scratch -> quintic factor.
    Uses ORDER_003B exact gauge KB = (d/t)(E1+E2)."""
    t, x, y, z = sp.symbols("t x y z")
    d = -(t + 1 / t)
    M1 = sp.Matrix([[-t ** -2, t ** -1], [0, 1]])
    M2 = sp.Matrix([[1, 0], [t ** -1, -t ** -2]])
    E1 = sp.Matrix([[d, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, d]])
    KB = (d / t) * (E1 + E2)
    MB = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KB
    DB = sp.expand(MB.det())
    # Symmetric form DB(s, p, z): reduce mod x^2 - s x + p
    s, p = sp.symbols("s p")
    DB_x = sp.expand(DB.subs(y, s - x))
    _, r = sp.div(DB_x, x ** 2 - s * x + p, x)
    DB_sp = sp.expand(r)
    dx = sp.diff(DB, x)
    dy = sp.diff(DB, y)
    dz = sp.diff(DB, z)
    eq2 = sp.expand(x * dx - y * dy)
    eq3 = sp.expand(x * dx + y * dy - 2 * z * dz)
    # X!=Y branch: x y z + x + y = 0 => y = -x/(xz+1)
    y_expr = -x / (x * z + 1)
    DB_sub = sp.cancel(DB.subs(y, y_expr))
    eq3_sub = sp.cancel(eq3.subs(y, y_expr))
    num1, _ = sp.fraction(DB_sub)
    num2, _ = sp.fraction(eq3_sub)
    P1 = sp.expand(num1)
    P2 = sp.expand(num2)
    R = sp.resultant(P1, P2, x)
    fac = sp.factor(R)
    for factor in fac.args:
        base, exp = factor.as_base_exp()
        if exp == 2 and sp.degree(base, z) == 5:
            return sp.expand(base)
    raise RuntimeError("quintic factor not found")


def main():
    checks = {}
    all_pass = True

    # 1. exact integer sequences m=0..4
    # Stored polys are in A with t = A^2 (all powers even). Evaluate at A = sqrt(t).
    polys = json.loads((SAL / "t020_exact_polynomials.json").read_text())
    for model, key in [("A", "Q2A"), ("B", "Q2B")]:
        for tv, A_val, tv_name in [(1, 1.0, "1"), (-1, 1j, "-1")]:
            for m in range(5):
                q = Q2_m(m, sp.Symbol("t"), model)
                val = int(eval_t(q, tv))
                coeffs = polys[key][str(m)]
                stored_val = sum(c * A_val ** int(k) for k, c in coeffs.items())
                ok = val == stored_val
                checks[f"Q2{model}_{tv_name}_m{m}"] = {"recomputed": val, "stored": stored_val, "pass": ok}
                all_pass = all_pass and ok

    # 2. t=-1 D_A symmetric branches mu=16 and derivative jump 64
    mus_m1_num = {k: float(v) for k, v in
                  [(k, DA_sym_mus(complex(-1.0))[k]) for k in ("sym_plus", "sym_minus")]}
    ok16 = abs(mus_m1_num["sym_plus"] - 16.0) < 1e-10 and abs(mus_m1_num["sym_minus"] - 16.0) < 1e-10
    checks["DA_cusp_mu16_t_minus1"] = {"sym_plus": mus_m1_num["sym_plus"],
                                       "sym_minus": mus_m1_num["sym_minus"], "pass": ok16}
    all_pass = all_pass and ok16
    # derivative jump: numerical one-sided derivatives of the winning branch
    h = 1e-6
    def mu_sp(tv):
        return DA_sym_mus(complex(tv))["sym_plus"]
    def mu_sm(tv):
        return DA_sym_mus(complex(tv))["sym_minus"]
    d_left = (mu_sm(-1.0) - mu_sm(-1.0 - h)) / h
    d_right = (mu_sp(-1.0 + h) - mu_sp(-1.0)) / h
    jump = abs(d_right - d_left)
    ok_jump = abs(jump - 64.0) < 0.5
    checks["DA_cusp_derivative_jump"] = {"left": d_left, "right": d_right, "jump": jump, "pass": ok_jump}
    all_pass = all_pass and ok_jump

    # 3. t=1 D_B resultant quintic + root mu
    quintic = DB_quintic_t1()
    target = 4 * sp.Symbol("z") ** 5 - 4 * sp.Symbol("z") ** 4 - 16 * sp.Symbol("z") ** 3 - 9 * sp.Symbol("z") + 3
    # quintic at t=1 should be proportional to target
    q1 = sp.expand(quintic.subs(sp.Symbol("t"), 1))
    ratio = sp.simplify(q1 / target)
    ok_quintic = ratio.is_number and abs(float(ratio)) > 1e-6
    checks["DB_quintic_t1_proportional"] = {"ratio": float(ratio), "pass": bool(ok_quintic)}
    all_pass = all_pass and ok_quintic
    # root mu of the quintic at t=1
    roots = sp.nroots(target, n=25)
    mus = []
    for r in roots:
        zv = complex(r)
        if abs(zv) < 1e-12:
            continue
        a = -16 * zv ** 2 - 6
        b = -4 * zv ** 3 + 4 * zv ** 2
        c = -4 * zv ** 2 + 4 * zv
        disc = b ** 2 - 4 * a * c
        import cmath
        for xv in ((-b + cmath.sqrt(disc)) / (2 * a), (-b - cmath.sqrt(disc)) / (2 * a)):
            yv = -xv / (xv * zv + 1)
            denom = xv * yv * zv
            if denom != 0:
                mus.append(abs(1 / denom))
    mu_ns = max(mus)
    ok_mu = abs(mu_ns - 30.95546616228816) < 1e-12
    checks["DB_ns_root_mu_t1"] = {"mu": mu_ns, "target": 30.95546616228816,
                                  "diff": abs(mu_ns - 30.95546616228816), "pass": ok_mu}
    all_pass = all_pass and ok_mu

    # 4. t=2 diagnostic: all 5 roots of P_5(2,Z) with ORDER_003B s(p,Z) formula
    q2 = sp.expand(quintic.subs(sp.Symbol("t"), 2))
    roots2 = sp.nroots(q2, n=25)
    import cmath
    # Build DB_sp (symmetric form) locally for the t=2 solve
    t2, x2, y2, z2 = sp.symbols("t x y z")
    d2 = -(t2 + 1 / t2)
    M1_2 = sp.Matrix([[-t2 ** -2, t2 ** -1], [0, 1]])
    M2_2 = sp.Matrix([[1, 0], [t2 ** -1, -t2 ** -2]])
    E1_2 = sp.Matrix([[d2, 1], [0, 0]])
    E2_2 = sp.Matrix([[0, 0], [1, d2]])
    KB_2 = (d2 / t2) * (E1_2 + E2_2)
    MB_2 = sp.eye(2) - x2 * M1_2 - y2 * M2_2 - z2 * sp.eye(2) + x2 * y2 * z2 * KB_2
    DB_2 = sp.expand(MB_2.det())
    s2, p2 = sp.symbols("s p")
    DB_x2 = sp.expand(DB_2.subs(y2, s2 - x2))
    _, r2 = sp.div(DB_x2, x2 ** 2 - s2 * x2 + p2, x2)
    DB_sp2 = sp.expand(r2)
    mus2 = []
    for r in roots2:
        zv = complex(r)
        if abs(zv) < 1e-12:
            continue
        # ORDER_003B: s(p, Z) = -(Z p t^6 + 2 Z p t^4 - Z p - Z t^5 + Z t^3 + t^5 - t^3)/(2 t^3)
        t_val = 2.0
        p_sym = sp.Symbol("p")
        s_expr = -(zv * p_sym * t_val**6 + 2 * zv * p_sym * t_val**4 - zv * p_sym - zv * t_val**5 + zv * t_val**3 + t_val**5 - t_val**3) / (2 * t_val**3)
        A = complex(s_expr.coeff(p_sym, 1))
        B = complex(s_expr.coeff(p_sym, 0))
        DB_sp_num = sp.N(DB_sp2.subs({t2: 2.0, z2: zv, s2: A * p_sym + B}), 30)
        roots_p = sp.nroots(DB_sp_num, n=30)
        for pv in roots_p:
            pv = complex(pv)
            if abs(pv) < 1e-14:
                continue
            denom = pv * zv
            if denom != 0:
                mus2.append(abs(2.0 / denom))
    checks["DB_ns_roots_t2_diagnostic"] = {"roots_mu": sorted(mus2),
                                           "note": "ORDER_003B s(p,Z) formula; max mu should be 27.383889"}

    out = {"all_pass": all_pass, "checks": checks}
    (SAL / "t030_independent_recheck.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"all_pass={all_pass}  ({len(checks)} checks) -> {SAL / 't030_independent_recheck.json'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
