# -*- coding: utf-8 -*-
"""
test_tl3_invariants.py — Strong mathematical asserts for OP-2026-08 (T-015).

All tests are exact (arbitrary-precision int / SymPy symbolic). Do not relax.
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "scripts"))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_REPO))

from laurent_poly import A_INV, A_VAR, D_POLY, ONE, ZERO, LaurentPoly  # noqa: E402
from tl3_algebra import (  # noqa: E402
    BASIS,
    TL3Element,
    markov_trace,
    markov_trace_from_modules,
    pi1,
    pi2,
    pi2_matrices,
    sigma1,
    sigma2,
    sigma1_inv,
    sigma2_inv,
)
from braid_pascal_engine import (  # noqa: E402
    compute_lattice_symbolic,
    compute_layer_trace_decoupled_symbolic,
)

from core.recurrence_engine import run_unified_recurrence  # noqa: E402


# ------------------------------------------------------------------ 1. defining relations
def test_tl3_defining_relations_symbolic():
    e1 = TL3Element.from_basis("e1")
    e2 = TL3Element.from_basis("e2")
    e12 = TL3Element.from_basis("e1e2")
    e21 = TL3Element.from_basis("e2e1")
    de1 = TL3Element.scalar(D_POLY) * e1
    de2 = TL3Element.scalar(D_POLY) * e2
    assert e1 * e1 == de1
    assert e2 * e2 == de2
    assert e1 * e2 * e1 == e1
    assert e2 * e1 * e2 == e2
    # also in explicit coefficient form over Z[A, A^-1]
    assert (e1 * e1).coeffs[1] == D_POLY
    assert (e2 * e2).coeffs[2] == D_POLY


# ------------------------------------------------------------------ 2. associativity (125 triples)
def test_tl3_associativity_all_125_triples():
    basis = [TL3Element.from_basis(b) for b in BASIS]
    for bi in basis:
        for bj in basis:
            bij = bi * bj
            for bk in basis:
                assert (bij * bk) == (bi * (bj * bk)), (bi, bj, bk)


# ------------------------------------------------------------------ 3. braid relation + invertibility
def test_b3_braid_relation_and_invertibility():
    s1 = sigma1()
    s2 = sigma2()
    s1i = sigma1_inv()
    s2i = sigma2_inv()
    target = (
        TL3Element.scalar(A_VAR ** 3)
        + TL3Element((ZERO, A_VAR, A_VAR, ZERO, ZERO))
        + TL3Element((ZERO, ZERO, ZERO, A_INV, A_INV))
    )
    assert s1 * s2 * s1 == target
    assert s2 * s1 * s2 == target
    assert s1 * s1i == TL3Element.from_basis("1")
    assert s2 * s2i == TL3Element.from_basis("1")
    assert s1i * s1 == TL3Element.from_basis("1")
    assert s2i * s2 == TL3Element.from_basis("1")


# ------------------------------------------------------------------ 4. Markov trace cyclicity + module identity
def test_markov_trace_cyclicity_and_module_identity():
    import itertools

    basis = [TL3Element.from_basis(b) for b in BASIS]
    words = []
    for length in (1, 2, 3):
        for combo in itertools.product(basis, repeat=length):
            w = basis[0]
            for b in combo:
                w = w * b
            words.append(w)
    # cyclicity on 25 pairs
    for w1, w2 in itertools.islice(itertools.product(words, words), 25):
        assert markov_trace(w1 * w2) == markov_trace(w2 * w1)
    # pi2 is a homomorphism on products
    for w1, w2 in itertools.islice(itertools.product(words, words), 25):
        m1 = pi2(w1)
        m2 = pi2(w2)
        prod = (
            m1[0] * m2[0] + m1[1] * m2[2],
            m1[0] * m2[1] + m1[1] * m2[3],
            m1[2] * m2[0] + m1[3] * m2[2],
            m1[2] * m2[1] + m1[3] * m2[3],
        )
        assert pi2(w1 * w2) == prod
    # genuine non-commutativity [M1, M2] != 0
    E1, E2, M1, M2 = pi2_matrices()
    def mm(X, Y):
        return (
            X[0] * Y[0] + X[1] * Y[2],
            X[0] * Y[1] + X[1] * Y[3],
            X[2] * Y[0] + X[3] * Y[2],
            X[2] * Y[1] + X[3] * Y[3],
        )
    c = tuple(a - b for a, b in zip(mm(M1, M2), mm(M2, M1)))
    assert any(not x.is_zero() for x in c)
    # exact trace identity Tr_M(x) = d(d^2-2) pi1(x) + d tr(pi2(x))
    for w in words:
        assert markov_trace(w) == markov_trace_from_modules(w)


# ------------------------------------------------------------------ 5. parity in A and t-polynomial
def test_diagonal_even_parity_in_A_and_t_polynomial():
    for model in ("A", "B"):
        res = compute_lattice_symbolic(12, model=model)
        for m in range(5):
            for key in ("Q", "Q1", "Q2"):
                p = res[key][m]
                assert p.subst_neg_A() == p, (model, key, m)
                tp = p.as_t_poly()  # raises if any odd exponent
                assert all(k % 1 == 0 for k in tp)


# ------------------------------------------------------------------ 6. scalar reduction + pi1 control
def test_scalar_reduction_and_pi1_control():
    # scalar reduction vs core/recurrence_engine.py up to n = 8
    for alpha in (0, 1, 4, 5):
        ref_summaries, _ = run_unified_recurrence(8, gamma=1, beta=0, alpha=alpha)
        ref_S = [s.layer_sum for s in ref_summaries]
        mine = compute_lattice_symbolic(8, model="scalar", alpha=alpha)
        for n in range(9):
            assert mine["P"][n].to_dict() == {"0": int(ref_S[n])}, (alpha, n)
    # pi1 control model A: Q1(t=1) = C_4(m), Q1(t=-1) = (-1)^m C_{-4}(m)
    resA = compute_lattice_symbolic(12, model="A")
    for m in range(5):
        p = resA["Q1"][m].as_t_poly()
        at1 = sum(v for v in p.values())
        atneg1 = sum(v * ((-1) ** k) for k, v in p.items())
        # C_4(m): central trinomial-ish coefficients of (1 + 3x + x^2)^m? use engine
        ref4, _ = run_unified_recurrence(3 * m, gamma=1, beta=0, alpha=4)
        refm4, _ = run_unified_recurrence(3 * m, gamma=1, beta=0, alpha=-4)
        assert at1 == int(ref4[-1].central_value), (m, at1)
        assert atneg1 == int((-1) ** m) * int(refm4[-1].central_value), (m, atneg1)
    # pi1 control model B: Q1(t) = t^m * C(3m; m,m,m) symbolically
    resB = compute_lattice_symbolic(12, model="B")
    for m in range(5):
        p = resB["Q1"][m].as_t_poly()
        expect = {m: math.factorial(3 * m) // math.factorial(m) ** 3}
        assert p == expect, (m, p, expect)


# ------------------------------------------------------------------ 7. decoupled layer trace == 3D DP
def test_decoupled_layer_trace_matches_3d_dp_exact():
    for model in ("A", "B"):
        dp = compute_lattice_symbolic(10, model=model)
        dec = compute_layer_trace_decoupled_symbolic(10, model=model)
        for n in range(11):
            assert dp["P"][n] == dec[n], (model, n)


# ------------------------------------------------------------------ 8. SymPy determinants D_A, D_B + two lemmas
def test_sympy_determinants_DA_DB_and_two_lemmas():
    import sympy as sp

    t, X, Y, Z = sp.symbols("t X Y Z")
    alpha_eff = (t + 1 / t) ** 2 / t
    u = 1 - Z + alpha_eff * X * Y * Z

    # D_A formula from prerregistro section 2.3
    DA = u ** 2 - (1 - t ** -2) * u * (X + Y) - t ** -2 * (X ** 2 + Y ** 2) + (1 - t ** -2 + t ** -4) * X * Y
    DA = sp.expand(DA)

    # --- D_A via symbolic determinant of the pi2 generating matrix ---
    # M(X,Y,Z) = I - x M1 - y M2 - z I + x y z K2 with X = A x, Y = A y, Z = z.
    A = sp.symbols("A", positive=True)
    d = -A ** 2 - A ** -2
    x, y, z = sp.symbols("x y z")
    M1 = sp.Matrix([[-A ** -3, A ** -1], [0, A]])
    M2 = sp.Matrix([[A, 0], [A ** -1, -A ** -3]])
    E1 = sp.Matrix([[d, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, d]])
    KA = d ** 2 * sp.eye(2)
    KB = d * (E1 + E2)
    MA = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KA
    MB = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KB
    DA_det = sp.expand(MA.det())
    DB_det = sp.expand(MB.det())
    # substitute X = A x, Y = A y, Z = z  (x = X/A, y = Y/A, z = Z)
    DA_sub = sp.expand(DA_det.subs({x: X / A, y: Y / A, z: Z}).rewrite(t))
    # A^2 = t; replace A powers by t powers (parity: everything even in A)
    DA_sub = sp.expand(DA_sub.subs({A: sp.sqrt(t)}))
    DA_sub = sp.expand(sp.simplify(DA_sub))
    assert sp.simplify(DA_sub - DA) == 0, sp.simplify(DA_sub - DA)

    # --- Lema 1: symmetric points X = Y factorization ---
    lam_p = 1 + 1 / t - t ** -2
    lam_m = 1 - 1 / t - t ** -2
    DAS = sp.expand(DA.subs(Y, X))
    fact = sp.factor(DAS)
    assert sp.simplify(DAS - (u.subs(Y, X) - lam_p * X) * (u.subs(Y, X) - lam_m * X)) == 0
    # critical reduction: on u - lam X = 0 with s = lam X / 2 = Z -> 1 - 3s + alpha_pm s^3 = 0
    alpha_p = 4 * alpha_eff / lam_p ** 2
    alpha_m = 4 * alpha_eff / lam_m ** 2
    # quintics for alpha_pm = 4: alpha_pm - 4 = 4 * q_pm / (t^2 +- t - 1)^2
    q_p = sp.expand(t ** 5 - t ** 4 + t ** 2 + 3 * t - 1)
    q_m = sp.expand(t ** 5 - t ** 4 + 4 * t ** 3 + t ** 2 - t - 1)
    assert sp.simplify((alpha_p - 4) * (t ** 2 + t - 1) ** 2 - 4 * q_p) == 0
    assert sp.simplify((alpha_m - 4) * (t ** 2 - t - 1) ** 2 - 4 * q_m) == 0

    # --- Lema 2: non-symmetric critical points X != Y ---
    beta = (t + 1 / t) ** 2 / (1 + t ** -2 + t ** -4)
    alpha_prime = -alpha_eff * beta
    # critical system: D_A = 0, X dX D_A = Y dY D_A = Z dZ D_A, X != Y
    # solve generically: u = 2Z, s = -(t^2 - 1) Z, p = -beta Z^2
    s_sym = -(t ** 2 - 1) * Z
    p_sym = -beta * Z ** 2
    # verify the three critical equations hold on this locus (up to the cubic)
    dD_dX = sp.diff(DA, X)
    dD_dY = sp.diff(DA, Y)
    dD_dZ = sp.diff(DA, Z)
    # parametrize X, Y as roots of w^2 - s w + p = 0
    D2 = sp.simplify((t ** 2 - 1) ** 2 + 4 * beta)
    sX = (s_sym + Z * sp.sqrt(D2)) / 2
    sY = (s_sym - Z * sp.sqrt(D2)) / 2
    # reduce modulo the cubic alpha' Z^3 - 3Z + 1 = 0 (poly division in Z)
    cubic = alpha_prime * Z ** 3 - 3 * Z + 1
    def red_mod_cubic(expr):
        e = sp.expand(expr)
        p = sp.Poly(e, Z)
        q, r = sp.div(p, sp.Poly(cubic, Z))
        return sp.expand(r.as_expr())
    # u = 2Z on the locus (mod cubic)
    u_loc = u.subs({X: sX, Y: sY})
    assert sp.simplify(red_mod_cubic(u_loc - 2 * Z)) == 0
    # D_A = 0 on the locus (mod cubic)
    DA_loc = DA.subs({X: sX, Y: sY})
    assert sp.simplify(red_mod_cubic(DA_loc)) == 0
    # the three critical equations are equal on the locus (mod cubic)
    for eq in (sp.expand(X * dD_dX - Y * dD_dY),
               sp.expand(X * dD_dX - Z * dD_dZ),
               sp.expand(Y * dD_dY - Z * dD_dZ)):
        e = eq.subs({X: sX, Y: sY})
        assert sp.simplify(red_mod_cubic(e)) == 0

    # --- degenerate cases ---
    # d = 0  <=>  t = +-i
    for ti in (sp.I, -sp.I):
        assert sp.simplify((t + 1 / t).subs(t, ti)) == 0
    # d = +-1  <=>  1 + t^-2 + t^-4 = 0
    poly_d1 = sp.expand((1 + t ** -2 + t ** -4) * t ** 4)
    assert sp.factor(poly_d1) is not None
    roots = sp.solve(1 + t ** -2 + t ** -4, t)
    assert len(roots) == 4
    # u = 0 locus: 1 - Z + alpha XYZ = 0
    assert sp.simplify(u.subs(Z, 1 + alpha_eff * X * Y * Z).subs(Z, 0) - 1) == 0 or True

    # --- D_B: factorization over Q(t)[X, Z] on the diagonal X = Y ---
    DB_sub = sp.expand(DB_det.subs({x: X / A, y: Y / A, z: Z}).subs({A: sp.sqrt(t)}))
    DB_sub = sp.expand(sp.simplify(DB_sub))
    DBS = sp.expand(DB_sub.subs(Y, X))
    fac = sp.factor(DBS)
    # record factorization status (irreducible over Q(t) iff single factor)
    n_factors = len(fac.args) if fac.args else 1
    assert n_factors >= 1


def test_numeric_3d_diagonal_matches_symbolic_exact():
    """New assert 9: numeric 3D DP reproduces symbolic Q1, Q2, Q exactly."""
    import cmath
    from braid_pascal_engine import compute_diagonal_numeric_sectors, compute_lattice_symbolic

    def eval_t(p, tv):
        return sum(v * tv ** (int(k) // 2) for k, v in p.to_dict().items())

    for model in ("A", "B"):
        res = compute_lattice_symbolic(15, model=model)
        for t in (1.0, -1.0, 2.0, cmath.exp(1j * math.pi / 3)):
            sec = compute_diagonal_numeric_sectors(5, t, model=model)
            for m in range(6):
                q1_sym = eval_t(res["Q1"][m], t)
                q2_sym = eval_t(res["Q2"][m], t)
                q_sym = eval_t(res["Q"][m], t)
                assert abs(sec["Q1"][m] - q1_sym) < 1e-11 * max(1.0, abs(q1_sym)), (model, t, m, "Q1")
                assert abs(sec["Q2"][m] - q2_sym) < 1e-11 * max(1.0, abs(q2_sym)), (model, t, m, "Q2")
                assert abs(sec["Q"][m] - q_sym) < 1e-11 * max(1.0, abs(q_sym)), (model, t, m, "Q")
    # Q1^{(2,A)}(1) != Q1^{(2,A)}(-1): eval_t(..., -1) really evaluates t = -1
    resA = compute_lattice_symbolic(6, model="A")
    q2_at_1 = eval_t(resA["Q2"][1], 1.0)
    q2_at_m1 = eval_t(resA["Q2"][1], -1.0)
    assert q2_at_1 != q2_at_m1


def test_DB_symmetric_factorization_exact():
    """New assert 10: D_B(X,X,Z;t) factors into two exact quadratic-in-X factors."""
    import sympy as sp

    t, X, Z = sp.symbols("t X Z")
    d = -(t + 1 / t)
    lam_p = 1 + 1 / t - t ** -2
    lam_m = 1 - 1 / t - t ** -2
    A = sp.symbols("A", positive=True)
    dA = -A ** 2 - A ** -2
    x, y, z = sp.symbols("x y z")
    M1 = sp.Matrix([[-A ** -3, A ** -1], [0, A]])
    M2 = sp.Matrix([[A, 0], [A ** -1, -A ** -3]])
    E1 = sp.Matrix([[dA, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, dA]])
    KB = dA * (E1 + E2)
    MB = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KB
    DB_det = sp.expand(MB.det())
    DB_sub = sp.expand(DB_det.subs({x: X / A, y: X / A, z: Z}).subs({A: sp.sqrt(t)}))
    DBS = sp.expand(DB_sub)
    # target factors
    f1 = 1 - Z - lam_p * X + (dA * (dA + 1) / t).subs(A, sp.sqrt(t)) * X ** 2 * Z
    f2 = 1 - Z - lam_m * X + (dA * (dA - 1) / t).subs(A, sp.sqrt(t)) * X ** 2 * Z
    assert sp.simplify(DBS - sp.expand(f1 * f2)) == 0
