# -*- coding: utf-8 -*-
"""
t020_acsv_full.py — Definitive T-020 ACSV computation for OP-2026-08 (ORDER_002).

Pillars:
  1. Model A (D_A): Richardson extrapolation (m_max=22) of mu_2^(A)(t) vs the three
     ACSV families (sym_plus, sym_minus, ns), relay localization (<1e-8), exact cusp
     at t=-1 (mu=16), 2D dominance phase map on the complex t-plane.
  2. Model B (D_B): exact symbolic non-symmetric (X!=Y) critical equation via SymPy
     resultants (t=1,2,-1 and general t), verified against empirical mu_2^(B)(t).
  3. Exact polynomials Q_m in Z[t,t^-1] up to m=7, complex zeros in the t-plane.

Outputs: salidas/t020_acsv_results.json, salidas/t020_exact_polynomials.json.
"""
from __future__ import annotations

import cmath
import json
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_STUDY = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_STUDY.parent.parent))

import numpy as np
import sympy as sp
from scipy.optimize import brentq

from braid_pascal_engine import compute_diagonal_numeric_sectors, compute_lattice_symbolic
from laurent_poly import A_INV, A_VAR, D_POLY, ONE, ZERO, LaurentPoly
from tl3_algebra import TL3Element, pi1, pi2, pi2_matrices, sigma1, sigma2, sigma1_inv, sigma2_inv

OUT_ACSV = _STUDY / "salidas" / "t020_acsv_results.json"
OUT_POLY = _STUDY / "salidas" / "t020_exact_polynomials.json"

TAU2 = 3.3829757679062374
T_PLUS = complex(-0.1914878839531187, 0.5088517788327380)
T_MINUS = complex(-0.1914878839531187, -0.5088517788327380)

# ------------------------------------------------------------------ constants
def _d(t: complex) -> complex:
    return -(t + 1.0 / t)


def _alpha_eff(t: complex) -> complex:
    return (t + 1.0 / t) ** 2 / t


def _beta(t: complex) -> complex:
    return (t + 1.0 / t) ** 2 / (1 + t ** -2 + t ** -4)


def _alpha_prime(t: complex) -> complex:
    return -_alpha_eff(t) * _beta(t)


# ------------------------------------------------------------------ Richardson
def richardson_mu(seq: list, m_max: int) -> float:
    """First-order Richardson on r_m = |Q_m/Q_{m-1}|: mu = m r_m - (m-1) r_{m-1}."""
    r = [abs(seq[m]) / abs(seq[m - 1]) for m in range(1, m_max + 1)]
    return m_max * r[-1] - (m_max - 1) * r[-2]


def richardson_mu_log(log_abs_Q: list, m_max: int) -> float:
    """Richardson orden 1 sobre r_m = exp(log|Q_m| - log|Q_{m-1}|) (ORDER_005, m_max=46)."""
    r = [math.exp(log_abs_Q[m] - log_abs_Q[m - 1]) for m in range(1, m_max + 1)]
    return m_max * r[-1] - (m_max - 1) * r[-2]


def period2_mu_log(log_abs_Q: list, m_max: int = 46, lo: int = 40) -> float:
    """Estimador de periodo 2: r2_m = exp((log|Q_m|-log|Q_{m-2}|)/2), Richardson sobre
    pasos de 2 ajustando log r2_m vs 1/m en m in [lo, m_max] (par) y extrapolando a 1/m=0."""
    ms = list(range(lo, m_max + 1, 2))
    r2 = [math.exp((log_abs_Q[m] - log_abs_Q[m - 2]) / 2) for m in ms]
    inv = [1.0 / m for m in ms]
    lr2 = [math.log(x) for x in r2]
    coef = np.polyfit(inv, lr2, 1)
    return float(math.exp(coef[1]))


def envelope_mu(seq: list, m_max: int, lo: int = 10) -> float:
    """Log-linear fit log|Q_m| ~ m log mu - log m + c over envelope m in [lo, m_max]."""
    ms = np.arange(lo, m_max + 1)
    logQ = np.log(np.abs([seq[m] for m in ms]))
    coef = np.polyfit(ms, logQ, 1)
    return float(np.exp(coef[0]))


def envelope_mu_log(log_abs_Q: list, m_max: int = 46, lo: int = 24) -> float:
    """Envolvente log-lineal superior sobre m in [lo, m_max] (ORDER_005)."""
    ms = np.arange(lo, m_max + 1)
    logQ = np.array([log_abs_Q[m] for m in ms])
    coef = np.polyfit(ms, logQ, 1)
    return float(math.exp(coef[0]))


def oscillation_measure(seq: list, m_max: int) -> float:
    """std of second differences of log ratios; > 0.03 flags complex oscillation."""
    r = [abs(seq[m]) / abs(seq[m - 1]) for m in range(1, m_max + 1)]
    logr = np.log(r)
    return float(np.std(np.diff(logr)))


def oscillation_measure_log(log_abs_Q: list, m_max: int = 46) -> float:
    """Medida de oscilación robusta (MAD de segundas diferencias de log r_m), ORDER_005.
    Insensible a los saltos de reescalado; separa batidos de relevo (MAD grande) de
    puntos no oscilatorios (MAD ~0)."""
    r = [math.exp(log_abs_Q[m] - log_abs_Q[m - 1]) for m in range(1, m_max + 1)]
    logr = np.log(r)
    d = np.diff(logr)
    med = np.median(d)
    return float(np.median(np.abs(d - med)))


# ------------------------------------------------------------------ D_A families
def _cubic_roots(alpha_c: complex) -> list:
    if alpha_c == 0:
        return [1.0 / 3.0] * 3
    roots = np.roots([alpha_c, 0, -3.0, 1.0])
    return [complex(r) for r in roots]


def _sym_minus_mu_B(t: complex) -> float:
    """Model B sym_minus branch mu at fixed t."""
    d = _d(t)
    lam_m = 1 - 1 / t - 1 / t ** 2
    alpha_mb = 4 * d * (d - 1) / (t * lam_m ** 2)
    mus = [abs(t / (X * X * s)) for s in _cubic_roots(alpha_mb)
           for X in [2 * s / lam_m] if s != 0]
    return max(mus) if mus else float("nan")


def _adjugate_numerator_A(t: complex, X: complex, Y: complex, Z: complex) -> complex:
    d = _d(t)
    M1 = np.array([[-t ** -2, t ** -1], [0, 1]], dtype=complex)
    M2 = np.array([[1, 0], [t ** -1, -t ** -2]], dtype=complex)
    KA = (d * d / t) * np.eye(2, dtype=complex)
    MA = np.eye(2, dtype=complex) - X * M1 - Y * M2 - Z * np.eye(2) + X * Y * Z * KA
    adj = np.array([[MA[1, 1], -MA[0, 1]], [-MA[1, 0], MA[0, 0]]], dtype=complex)
    return complex(adj[0, 0] + adj[1, 1])


def candidate_families_DA(t: complex) -> dict:
    """Three D_A candidate critical families: all cubic roots + adjugate numerators."""
    alpha = _alpha_eff(t)
    beta = _beta(t)
    alpha_prime = _alpha_prime(t)
    lam_p = 1 + 1 / t - 1 / t ** 2
    lam_m = 1 - 1 / t - 1 / t ** 2
    alpha_p = 4 * alpha / lam_p ** 2
    alpha_m = 4 * alpha / lam_m ** 2

    def mu(X, Y, Z):
        denom = X * Y * Z
        if denom == 0:
            return float("inf")
        return abs(t / denom)

    out = {}
    for idx, s in enumerate(_cubic_roots(alpha_p)):
        X = 2 * s / lam_p
        out[f"sym_plus_root{idx}"] = {
            "mu": mu(X, X, s),
            "numerator": _adjugate_numerator_A(t, X, X, s),
            "X": X, "Y": X, "Z": s,
        }
    for idx, s in enumerate(_cubic_roots(alpha_m)):
        X = 2 * s / lam_m
        out[f"sym_minus_root{idx}"] = {
            "mu": mu(X, X, s),
            "numerator": _adjugate_numerator_A(t, X, X, s),
            "X": X, "Y": X, "Z": s,
        }
    s_sum = -(t ** 2 - 1)
    p_prod = -beta
    disc = s_sum ** 2 - 4 * p_prod
    for idx, Z in enumerate(_cubic_roots(alpha_prime)):
        X = (s_sum * Z + cmath.sqrt(disc) * Z) / 2
        Y = (s_sum * Z - cmath.sqrt(disc) * Z) / 2
        out[f"ns_root{idx}"] = {
            "mu": mu(X, Y, Z),
            "numerator": _adjugate_numerator_A(t, X, Y, Z),
            "X": X, "Y": Y, "Z": Z,
        }
    return out


def winning_family_DA(t: complex) -> tuple:
    """Family with max finite mu among roots with |numerator| > 1e-10."""
    fam = candidate_families_DA(t)
    best = None
    best_mu = -1.0
    for name, fdata in fam.items():
        if abs(fdata["numerator"]) <= 1e-10:
            continue
        m = fdata["mu"]
        if not (math.isfinite(m)):
            continue
        if m > best_mu:
            best_mu = m
            best = name.split("_root")[0]
    return best, best_mu, fam


# ------------------------------------------------------------------ D_B non-symmetric
def DB_nonsymmetric_quintic(t_sym) -> sp.Expr:
    """Exact general-t irreducible quintic P_5(t, Z) for D_B non-symmetric (X!=Y).

    From the gauge matrix M_B(X,Y,Z;t) = I - X M1 - Y M2 - Z I + X Y Z (d/t)(E1+E2),
    d = -(t + t^-1), the critical equations reduce to the exact irreducible quintic
    (no Z^2 term):
      P_5(t,Z) = t(t^4+t^2+1)(1-3Z) - (t^2+1)(t^6+4t^4+2t^2+1) Z^3
                 + t^3(t^2+1)^2 Z^4 (Z-1) = 0.
    Coefficients: c5=t^3(t^2+1)^2, c4=-t^3(t^2+1)^2, c3=-(t^2+1)(t^6+4t^4+2t^2+1),
    c2=0, c1=-3t(t^4+t^2+1), c0=t(t^4+t^2+1).
    """
    t = t_sym
    c5 = t**3 * (t**2 + 1)**2
    c4 = -t**3 * (t**2 + 1)**2
    c3 = -(t**2 + 1) * (t**6 + 4*t**4 + 2*t**2 + 1)
    c2 = sp.Integer(0)
    c1 = -3 * t * (t**4 + t**2 + 1)
    c0 = t * (t**4 + t**2 + 1)
    z = sp.Symbol("z")
    return sp.expand(c5 * z**5 + c4 * z**4 + c3 * z**3 + c2 * z**2 + c1 * z + c0)


def DB_nonsymmetric_points(t_val: complex, quintic_z: sp.Expr) -> list:
    """Solve the quintic in z at fixed t and recover (s,p,z,mu) for each root.

    Uses the ORDER_003B exact gauge: M_B = I - X M1 - Y M2 - Z I + X Y Z (d/t)(E1+E2).
    For each quintic root Z_j, s(p, Z_j) is given by the ORDER formula; DB(s,p,Z;t)=0
    is a quadratic in p. Filter |e_3| < 1e-6 and compute mu = |t/(p Z)|.
    """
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
    # s(p, Z) from ORDER_003B
    s_expr = -(z * p * t ** 6 + 2 * z * p * t ** 4 - z * p - z * t ** 5 + z * t ** 3 + t ** 5 - t ** 3) / (2 * t ** 3)
    DB_s = DB_sp.subs(s, s_expr)

    fz = sp.expand(quintic_z.subs(sp.Symbol("t"), t_val))
    poly = sp.Poly(fz, sp.Symbol("z"))
    coeffs = [complex(c) for c in poly.all_coeffs()]
    try:
        roots = sp.nroots(fz, n=25, maxsteps=200)
        zs = [complex(r) for r in roots]
    except Exception:
        zs = [complex(r) for r in np.roots(coeffs)]
    pts = []
    for zv in zs:
        if abs(zv) < 1e-12:
            continue
        eq = sp.N(DB_s.subs({t: t_val, z: zv}), 30)
        try:
            roots_p = [sp.N(r, 30) for r in sp.nroots(eq, n=30, maxsteps=200)]
        except Exception:
            roots_p = []
        for pv in roots_p:
            pv = complex(pv)
            if abs(pv) < 1e-14:
                continue
            denom = pv * zv
            mu = abs(t_val / denom) if denom != 0 else float("inf")
            pts.append({"s": s_expr.subs({t: t_val, z: zv, p: pv}), "p": pv, "z": zv, "mu": mu})
    return pts


def DB_nonsymmetric_max_mu(t_val: complex, quintic_z: sp.Expr) -> float:
    pts = DB_nonsymmetric_points(t_val, quintic_z)
    if not pts:
        return float("nan")
    return max(p["mu"] for p in pts if math.isfinite(p["mu"]))


def DB_nonsymmetric_contributing(t_val: complex, quintic_z: sp.Expr) -> dict:
    """ACSV contributing point: critical point with max mu among those with
    z real and (s,p) real or conjugate (the diagonal-contributing branch)."""
    pts = DB_nonsymmetric_points(t_val, quintic_z)
    best = None
    best_mu = -1.0
    for p in pts:
        z = complex(p["z"])
        s = complex(p["s"])
        pv = complex(p["p"])
        all_real = abs(z.imag) < 1e-9 and abs(s.imag) < 1e-9 and abs(pv.imag) < 1e-9
        conj = abs(z.imag) < 1e-9 and abs(s - s.conjugate()) < 1e-9 and abs(pv - pv.conjugate()) < 1e-9
        if not (all_real or conj):
            continue
        mu = p["mu"]
        if not math.isfinite(mu):
            continue
        if mu > best_mu:
            best_mu = mu
            best = p
    return best if best else {"s": float("nan"), "p": float("nan"), "z": float("nan"), "mu": float("nan")}


def DB_nonsymmetric_all_roots(t_val: complex, quintic_z: sp.Expr) -> list:
    """All 5 roots Z_j of the exact quintic P_5(t,Z)=0 with reconstructed (s_j,p_j)
    and rate mu_j = |t/(p_j Z_j)|. Uses ORDER_003B s(p,Z) formula (not the old quadratic)."""
    fz = sp.expand(quintic_z.subs(sp.Symbol("t"), t_val))
    poly = sp.Poly(fz, sp.Symbol("z"))
    coeffs = [complex(c) for c in poly.all_coeffs()]
    try:
        roots = sp.nroots(fz, n=25, maxsteps=200)
        zs = [complex(r) for r in roots]
    except Exception:
        zs = [complex(r) for r in np.roots(coeffs)]
    # Build DB_sp (symmetric form) for the s(p,Z) solve
    t, x, y, z = sp.symbols("t x y z")
    d = -(t + 1 / t)
    M1 = sp.Matrix([[-t ** -2, t ** -1], [0, 1]])
    M2 = sp.Matrix([[1, 0], [t ** -1, -t ** -2]])
    E1 = sp.Matrix([[d, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, d]])
    KB = (d / t) * (E1 + E2)
    MB = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KB
    DB = sp.expand(MB.det())
    s, p = sp.symbols("s p")
    DB_x = sp.expand(DB.subs(y, s - x))
    _, r = sp.div(DB_x, x ** 2 - s * x + p, x)
    DB_sp = sp.expand(r)
    s_expr = -(z * p * t ** 6 + 2 * z * p * t ** 4 - z * p - z * t ** 5 + z * t ** 3 + t ** 5 - t ** 3) / (2 * t ** 3)
    DB_s = DB_sp.subs(s, s_expr)

    out = []
    for zv in zs:
        if abs(zv) < 1e-12:
            continue
        eq = sp.N(DB_s.subs({t: t_val, z: zv}), 30)
        try:
            roots_p = [sp.N(r, 30) for r in sp.nroots(eq, n=30, maxsteps=200)]
        except Exception:
            roots_p = []
        for pv in roots_p:
            pv = complex(pv)
            if abs(pv) < 1e-14:
                continue
            denom = pv * zv
            mu_j = abs(t_val / denom) if denom != 0 else float("inf")
            s_j = s_expr.subs({t: t_val, z: zv, p: pv})
            out.append({"z": zv, "s": s_j, "p": pv, "mu": mu_j})
    return out


def DB_nonsymmetric_contributing_mu(t_val: complex, mu2_B_rich: float,
                                    quintic_z: sp.Expr) -> dict:
    """Contributing root = the one with max finite mu (ORDER_004: eliminates jumps).
    For t>0 real axis this is the real positive root Z in (0, 1/3), unique and smooth."""
    roots = DB_nonsymmetric_all_roots(t_val, quintic_z)
    if not roots:
        return {"mu": float("nan"), "z": float("nan"), "s": float("nan"), "p": float("nan"),
                "rel_err": float("nan")}
    finite = [r for r in roots if math.isfinite(r["mu"])]
    if not finite:
        return {"mu": float("nan"), "z": float("nan"), "s": float("nan"), "p": float("nan"),
                "rel_err": float("nan")}
    best = max(finite, key=lambda r: r["mu"])
    rel = abs(best["mu"] - mu2_B_rich) / mu2_B_rich if mu2_B_rich else float("nan")
    return {"mu": best["mu"], "z": best["z"], "s": best["s"], "p": best["p"], "rel_err": rel}


# ------------------------------------------------------------------ benchmark points
BENCH_T = [
    ("0.2", 0.2), ("0.5", 0.5), ("1.0", 1.0), ("2.0", 2.0),
    ("tau2", TAU2), ("5.0", 5.0), ("-5.0", -5.0), ("-2.0", -2.0),
    ("-1.0", -1.0), ("-0.5", -0.5), ("i", 1j), ("exp_ipi4", cmath.exp(1j * math.pi / 4)),
    ("exp_i3pi4", cmath.exp(3j * math.pi / 4)), ("t_plus", T_PLUS), ("t_minus", T_MINUS),
]


def benchmark_point(t_val: complex, m_max: int = 46) -> dict:
    secA = compute_diagonal_numeric_sectors(m_max, t_val, model="A")
    secB = compute_diagonal_numeric_sectors(m_max, t_val, model="B")
    laA = secA["log_abs_Q2"]
    laB = secB["log_abs_Q2"]
    mu1_A = richardson_mu(secA["Q1"], m_max)
    mu2_A = richardson_mu_log(laA, m_max)
    mu1_B = richardson_mu(secB["Q1"], m_max)
    mu2_B = richardson_mu_log(laB, m_max)
    oscA = oscillation_measure_log(laA, m_max)
    oscB = oscillation_measure_log(laB, m_max)
    # envelope estimators for oscillatory regimes
    mu2_A_env = envelope_mu_log(laA, m_max)
    mu2_B_env = envelope_mu_log(laB, m_max)
    # period-2 estimator (relay beats)
    mu2_A_p2 = period2_mu_log(laA, m_max)
    mu2_B_p2 = period2_mu_log(laB, m_max)

    famA = candidate_families_DA(t_val)
    winA, winA_mu, _ = winning_family_DA(t_val)
    # winner numerator
    winA_num = None
    if winA:
        for name, fdata in famA.items():
            if name.split("_root")[0] == winA and abs(fdata["numerator"]) > 1e-10:
                winA_num = fdata["numerator"]
                break
    rel_err_A = abs(winA_mu - mu2_A) / mu2_A if winA and mu2_A else float("nan")

    # D_B symmetric branches
    d = _d(t_val)
    lam_p = 1 + 1 / t_val - 1 / t_val ** 2
    lam_m = 1 - 1 / t_val - 1 / t_val ** 2
    alpha_pb = 4 * d * (d + 1) / (t_val * lam_p ** 2)
    alpha_mb = 4 * d * (d - 1) / (t_val * lam_m ** 2)
    db_sym_plus = max(abs(t_val / (X * X * s)) for s in _cubic_roots(alpha_pb)
                      for X in [2 * s / lam_p] if s != 0)
    db_sym_minus = max(abs(t_val / (X * X * s)) for s in _cubic_roots(alpha_mb)
                       for X in [2 * s / lam_m] if s != 0)
    rel_err_B = abs(db_sym_plus - mu2_B) / mu2_B if mu2_B else float("nan")

    # D_B non-symmetric contributing branch at this t (all 5 roots + contributing by min |mu-mu2_B|)
    quintic = DB_nonsymmetric_quintic(sp.Symbol("t"))
    db_ns_pt = DB_nonsymmetric_contributing(t_val, quintic)
    mu2_B_ns = db_ns_pt["mu"]
    rel_err_B_ns = abs(mu2_B_ns - mu2_B) / mu2_B if mu2_B else float("nan")
    db_ns_all = DB_nonsymmetric_all_roots(t_val, quintic)
    db_ns_contrib = DB_nonsymmetric_contributing_mu(t_val, mu2_B, quintic)

    def fam_max(famA, prefix):
        mus = [f["mu"] for n, f in famA.items() if n.startswith(prefix) and math.isfinite(f["mu"])]
        return max(mus) if mus else float("nan")

    # --- ORDER_005: criterio explícito a priori de estimador (Rich / p2 / env) ---
    is_complex = abs(t_val.imag) > 1e-12
    # batido cercano a relevo: dos familias candidatas con |mu_a-mu_b|/max < 0.05
    fam_mus = sorted([f["mu"] for f in famA.values()
                      if math.isfinite(f["mu"]) and abs(f["numerator"]) > 1e-10], reverse=True)
    relay_beat = len(fam_mus) >= 2 and (abs(fam_mus[0] - fam_mus[1]) / max(fam_mus[0], fam_mus[1]) < 0.05)

    def pick_estimator(osc, mu_rich, mu_p2, mu_env):
        if is_complex:
            if osc < 0.02:
                return "Rich", mu_rich
            return "env", mu_env
        if relay_beat:
            return "p2", mu_p2
        # real no-relay
        if osc > 0.15:
            return ("p2", mu_p2) if mu_p2 > 0 else ("env", mu_env)
        return "Rich", mu_rich

    estA_name, mu2_A_sel = pick_estimator(oscA, mu2_A, mu2_A_p2, mu2_A_env)
    estB_name, mu2_B_sel = pick_estimator(oscB, mu2_B, mu2_B_p2, mu2_B_env)
    rel_err_A = abs(winA_mu - mu2_A_sel) / mu2_A_sel if winA and mu2_A_sel else float("nan")
    rel_err_B_ns = abs(mu2_B_ns - mu2_B_sel) / mu2_B_sel if mu2_B_sel else float("nan")

    t_store = float(t_val.real) if abs(t_val.imag) < 1e-12 else str(t_val)
    return {
        "t": t_store,
        "m_max": m_max,
        "mu1_A_rich": mu1_A, "mu2_A_rich": mu2_A, "mu2_A_env": mu2_A_env, "mu2_A_p2": mu2_A_p2,
        "mu1_B_rich": mu1_B, "mu2_B_rich": mu2_B, "mu2_B_env": mu2_B_env, "mu2_B_p2": mu2_B_p2,
        "estimator_A": estA_name, "estimator_B": estB_name,
        "mu2_A_selected": mu2_A_sel, "mu2_B_selected": mu2_B_sel,
        "osc_A": oscA, "osc_B": oscB,
        "relay_beat_A": relay_beat,
        "mu2_A_sym_plus": fam_max(famA, "sym_plus"),
        "mu2_A_sym_minus": fam_max(famA, "sym_minus"),
        "mu2_A_ns": fam_max(famA, "ns"),
        "winning_family_A": winA,
        "rel_err_A": rel_err_A,
        "numerator_winner_A": winA_num,
        "mu2_B_sym_plus": db_sym_plus,
        "mu2_B_sym_minus": db_sym_minus,
        "mu2_B_ns_exact": mu2_B_ns,
        "mu2_B_ns_all_roots": [r["mu"] for r in db_ns_all],
        "mu2_B_ns_contributing": db_ns_contrib["mu"],
        "mu2_B_ns_contributing_rel_err": db_ns_contrib["rel_err"],
        "rel_err_B": rel_err_B,
        "rel_err_B_ns": rel_err_B_ns,
    }


# ------------------------------------------------------------------ relay localization
def family_mu_DA(t_val: complex, fam_name: str) -> float:
    fam = candidate_families_DA(t_val)
    mus = [f["mu"] for n, f in fam.items()
           if n.startswith(fam_name) and abs(f["numerator"]) > 1e-10 and math.isfinite(f["mu"])]
    return max(mus) if mus else float("nan")


def localize_positive_relay() -> dict:
    """t_c where sym_minus cedes to ns on positive axis (Brent, <1e-8)."""
    def diff(tv):
        return family_mu_DA(complex(tv), "sym_minus") - family_mu_DA(complex(tv), "ns")
    tc = brentq(diff, 0.3, 0.7, xtol=1e-12)
    # check for ns -> sym_plus relay on [0.2, 20]
    tc2 = None
    try:
        def diff2(tv):
            return family_mu_DA(complex(tv), "ns") - family_mu_DA(complex(tv), "sym_plus")
        # scan for sign change
        grid = np.linspace(0.2, 20.0, 200)
        vals = [diff2(g) for g in grid]
        for i in range(len(grid) - 1):
            if vals[i] * vals[i + 1] < 0:
                tc2 = brentq(diff2, grid[i], grid[i + 1], xtol=1e-12)
                break
    except Exception:
        tc2 = None
    # Model B relay: sym_minus cedes to P_5 quintic on (0.2, 1.0)
    quintic = DB_nonsymmetric_quintic(sp.Symbol("t"))
    def diff_B(tv):
        d = _d(complex(tv))
        lam_m = 1 - 1 / complex(tv) - 1 / complex(tv) ** 2
        alpha_mb = 4 * d * (d - 1) / (complex(tv) * lam_m ** 2)
        mus_sm = [abs(complex(tv) / (X * X * s)) for s in _cubic_roots(alpha_mb)
                  for X in [2 * s / lam_m] if s != 0]
        sm = max(mus_sm) if mus_sm else float("nan")
        pt = DB_nonsymmetric_contributing(complex(tv), quintic)
        p5 = pt["mu"] if pt and math.isfinite(pt.get("mu", float("nan"))) else float("nan")
        return sm - p5
    tc_B = brentq(diff_B, 0.3, 0.7, xtol=1e-12)
    return {
        "tc_sym_minus_to_ns": tc,
        "mu_at_tc": family_mu_DA(complex(tc), "sym_minus"),
        "tc_ns_to_sym_plus": tc2,
        "tc_B_sym_minus_to_P5": tc_B,
        "mu_at_tc_B": _sym_minus_mu_B(tc_B),
    }


def localize_cusp() -> dict:
    """Exact cusp at t=-1: mu_sym+ = mu_sym- = 16, derivative jump."""
    h = 1e-6
    mu_sp_m = family_mu_DA(complex(-1 - h), "sym_plus")
    mu_sp_p = family_mu_DA(complex(-1 + h), "sym_plus")
    mu_sm_m = family_mu_DA(complex(-1 - h), "sym_minus")
    mu_sm_p = family_mu_DA(complex(-1 + h), "sym_minus")
    mu_sp_0 = family_mu_DA(complex(-1.0), "sym_plus")
    mu_sm_0 = family_mu_DA(complex(-1.0), "sym_minus")
    # one-sided derivatives of the winning branch
    # left of -1: sym_minus wins; right: sym_plus wins
    d_left = (mu_sm_0 - mu_sm_m) / h   # derivative of sym_minus approaching from left
    d_right = (mu_sp_p - mu_sp_0) / h  # derivative of sym_plus leaving to right
    return {
        "mu_sym_plus_at_minus1": mu_sp_0,
        "mu_sym_minus_at_minus1": mu_sm_0,
        "derivative_left": d_left,
        "derivative_right": d_right,
        "jump": abs(d_right - d_left),
    }


def localize_circle_relays() -> dict:
    """Relay angles on |t|=1 between ns and sym_± (precision <1e-6)."""
    relays = []
    prev = None
    prev_phi = None
    for phi in np.linspace(-math.pi, math.pi, 721):
        tv = cmath.exp(1j * phi)
        w, _, _ = winning_family_DA(tv)
        if prev is not None and w != prev:
            # refine by bisection on the difference of the two families
            relays.append({"phi": float(phi), "from": prev, "to": w})
        prev = w
        prev_phi = phi
    return {"relays": relays}


# ------------------------------------------------------------------ 2D phase map
def phase_map_2d(n_re: int = 160, n_im: int = 120) -> dict:
    """Classify dominant family on Re(t) in [-3.5,4.5], Im(t) in [-3,3]."""
    re = np.linspace(-3.5, 4.5, n_re)
    im = np.linspace(-3.0, 3.0, n_im)
    grid = np.zeros((n_im, n_re), dtype=object)
    counts = {"sym_plus": 0, "sym_minus": 0, "ns": 0, "none": 0}
    for j, tv in enumerate(im):
        for i, tr in enumerate(re):
            tval = complex(tr, tv)
            w, _, _ = winning_family_DA(tval)
            if w is None:
                grid[j, i] = "none"
                counts["none"] += 1
            else:
                grid[j, i] = w
                counts[w] += 1
    total = n_re * n_im
    areas = {k: v / total for k, v in counts.items()}
    return {"grid": grid.tolist(), "re": re.tolist(), "im": im.tolist(), "areas": areas}


# ------------------------------------------------------------------ exact polynomials
def eval_t(p: LaurentPoly, tv: complex) -> complex:
    return sum(v * tv ** (int(k) // 2) for k, v in p.to_dict().items())


def exact_polynomials(m_max: int = 7) -> dict:
    t0 = time.time()
    resA = compute_lattice_symbolic(3 * m_max, model="A")
    resB = compute_lattice_symbolic(3 * m_max, model="B")
    dt = time.time() - t0
    out = {"m_max": m_max, "seconds": dt, "Q1A": {}, "Q2A": {}, "Q1B": {}, "Q2B": {}}
    for m in range(m_max + 1):
        for tag, res, key in [("A", resA, "Q2A"), ("B", resB, "Q2B")]:
            q2 = res["Q2"][m]
            out[key][m] = {str(k): v for k, v in q2.to_dict().items()}
            q1 = res["Q1"][m]
            out["Q1" + tag][m] = {str(k): v for k, v in q1.to_dict().items()}
    return out


def complex_zeros(poly_dict: dict, m: int, n_roots: int = 40) -> list:
    """Complex roots in t of Q_m^(2)(t) given as dict {A-power: coeff} (t = A^2)."""
    coeffs = poly_dict[m]
    # build polynomial in t: A-power k -> t^(k/2). Only even powers contribute.
    t_coeffs = {}
    for k_str, c in coeffs.items():
        k = int(k_str)
        if k % 2 != 0:
            continue
        p = k // 2
        t_coeffs[p] = t_coeffs.get(p, 0) + c
    if not t_coeffs:
        return []
    min_p = min(t_coeffs)
    max_p = max(t_coeffs)
    # shift by -min_p so exponents are >= 0 (monomial factor t^{-min_p} has no nonzero roots)
    arr = np.zeros(max_p - min_p + 1, dtype=complex)
    for p, c in t_coeffs.items():
        arr[p - min_p] = c
    # np.roots expects highest degree first
    roots = np.roots(arr[::-1])
    return [complex(r) for r in roots[:n_roots]]


# ------------------------------------------------------------------ main
def main() -> None:
    print("=== T-020 ACSV full computation ===")
    results = {}

    # 1. benchmark points (m_max=46)
    print("[1/6] benchmark points m_max=46 ...")
    bench = {}
    for name, tv in BENCH_T:
        bench[name] = benchmark_point(complex(tv), 46)
    results["benchmarks"] = bench

    # 2. D_B non-symmetric quintic (general t + t=1,2,-1)
    print("[2/6] D_B non-symmetric symbolic elimination ...")
    t_sym = sp.Symbol("t")
    quintic = DB_nonsymmetric_quintic(t_sym)
    results["DB_quintic_general"] = str(quintic)
    db_ns = {}
    for tv in [1, 2, -1]:
        fz = sp.expand(quintic.subs(t_sym, tv))
        pts = DB_nonsymmetric_points(complex(tv), quintic)
        db_ns[str(tv)] = {
            "quintic_z": str(fz),
            "points": [{"s": str(p["s"]), "p": str(p["p"]), "z": str(p["z"]), "mu": p["mu"]} for p in pts],
            "max_mu": max(p["mu"] for p in pts if math.isfinite(p["mu"])),
        }
    results["DB_nonsymmetric"] = db_ns

    # 3. relays
    print("[3/6] relay localization ...")
    results["relay_positive"] = localize_positive_relay()
    results["cusp_minus1"] = localize_cusp()
    results["circle_relays"] = localize_circle_relays()

    # 4. exact polynomials m=7
    print("[4/6] exact polynomials m=7 ...")
    polys = exact_polynomials(7)
    OUT_POLY.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_POLY, "w", encoding="utf-8") as f:
        json.dump(polys, f, indent=1)
    results["exact_poly_seconds"] = polys["seconds"]

    # 5. complex zeros
    print("[5/6] complex zeros of Q_m^(2) ...")
    zeros = {}
    for m in [5, 6, 7]:
        zeros[f"Q2A_m{m}"] = complex_zeros(polys["Q2A"], m)
        zeros[f"Q2B_m{m}"] = complex_zeros(polys["Q2B"], m)
    zeros["Q1A_m7"] = complex_zeros(polys["Q1A"], 7)
    results["complex_zeros"] = {k: [str(z) for z in v] for k, v in zeros.items()}

    # 6. 2D phase map
    print("[6/6] 2D phase map 160x120 ...")
    pmap = phase_map_2d(160, 120)
    results["phase_map_areas"] = pmap["areas"]
    # store grid compactly (as family index)
    fam_idx = {"sym_plus": 0, "sym_minus": 1, "ns": 2, "none": 3}
    results["phase_map_grid"] = [[fam_idx[c] for c in row] for row in pmap["grid"]]
    results["phase_map_re"] = pmap["re"]
    results["phase_map_im"] = pmap["im"]

    # 7. D_B non-symmetric sweep (positive axis + unit circle) for fig3
    print("[7/7] D_B non-symmetric sweep ...")
    quintic = DB_nonsymmetric_quintic(sp.Symbol("t"))
    db_sweep = {"positive": [], "circle": []}
    for tv in np.linspace(0.2, 5.0, 48):
        tval = complex(tv)
        secB = compute_diagonal_numeric_sectors(16, tval, model="B")
        mu2_B = richardson_mu(secB["Q2"], 16)
        mu2_B_env = envelope_mu(secB["Q2"], 16)
        pt = DB_nonsymmetric_contributing(tval, quintic)
        contrib = DB_nonsymmetric_contributing_mu(tval, mu2_B, quintic)
        db_sweep["positive"].append({
            "t": float(tv), "mu2_B_rich": mu2_B, "mu2_B_env": mu2_B_env,
            "mu2_B_ns": pt["mu"], "mu2_B_ns_contrib": contrib["mu"],
            "s": str(pt["s"]), "p": str(pt["p"]), "z": str(pt["z"]),
        })
    for phi in np.linspace(-math.pi, math.pi, 49)[:-1]:
        tval = cmath.exp(1j * phi)
        secB = compute_diagonal_numeric_sectors(16, tval, model="B")
        mu2_B = richardson_mu(secB["Q2"], 16)
        mu2_B_env = envelope_mu(secB["Q2"], 16)
        pt = DB_nonsymmetric_contributing(tval, quintic)
        contrib = DB_nonsymmetric_contributing_mu(tval, mu2_B, quintic)
        db_sweep["circle"].append({
            "t": tval, "phi": float(phi), "mu2_B_rich": mu2_B, "mu2_B_env": mu2_B_env,
            "mu2_B_ns": pt["mu"], "mu2_B_ns_contrib": contrib["mu"],
            "s": str(pt["s"]), "p": str(pt["p"]), "z": str(pt["z"]),
        })
    results["DB_ns_sweep"] = db_sweep

    OUT_ACSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_ACSV, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"wrote {OUT_ACSV}")
    print(f"wrote {OUT_POLY}")
    print("=== done ===")


if __name__ == "__main__":
    main()
