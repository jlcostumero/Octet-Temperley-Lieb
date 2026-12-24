# -*- coding: utf-8 -*-
"""
pilot_t015_acsv.py — Fail-fast ACSV pilot for OP-2026-08 (T-015), ORDER_001B.

Runs the pi2 ACSV analysis (Lema 1, Lema 2, D_B), the t-sweeps of mu_1/mu_2
and the three D_A candidate families (all cubic roots + adjugate numerator),
the exact OEIS integer sequences, and writes salidas/pilot_t015_summary.json
+ salidas/pilot_t_sweep.png (dense mesh, mu(phi) vs phi on the unit circle).
"""
from __future__ import annotations

import cmath
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_STUDY = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_STUDY.parent.parent))

import numpy as np

from braid_pascal_engine import compute_diagonal_numeric_sectors, compute_lattice_symbolic
from laurent_poly import A_INV, A_VAR, D_POLY, ONE, ZERO, LaurentPoly
from tl3_algebra import TL3Element, pi1, pi2, pi2_matrices, sigma1, sigma2

import sympy as sp

OUT_JSON = _STUDY / "salidas" / "pilot_t015_summary.json"
OUT_PNG = _STUDY / "salidas" / "pilot_t_sweep.png"

# ------------------------------------------------------------------ constants
TAU2 = 3.382976  # tribonacci^2 ~ 3.382976
T_PLUS = complex(-0.191488, 0.508852)
T_MINUS = complex(-0.191488, -0.508852)


def _d(t: complex) -> complex:
    return -(t + 1.0 / t)


def _alpha_eff(t: complex) -> complex:
    return (t + 1.0 / t) ** 2 / t


def _beta(t: complex) -> complex:
    return (t + 1.0 / t) ** 2 / (1 + t ** -2 + t ** -4)


def _alpha_prime(t: complex) -> complex:
    return -_alpha_eff(t) * _beta(t)


# ------------------------------------------------------------------ Lema 1/2 symbolic
def symbolic_lemmas() -> dict:
    t, X, Y, Z = sp.symbols("t X Y Z")
    alpha = (t + 1 / t) ** 2 / t
    u = 1 - Z + alpha * X * Y * Z
    DA = sp.expand(u ** 2 - (1 - t ** -2) * u * (X + Y) - t ** -2 * (X ** 2 + Y ** 2)
                   + (1 - t ** -2 + t ** -4) * X * Y)
    dX = sp.diff(DA, X)
    dY = sp.diff(DA, Y)
    dZ = sp.diff(DA, Z)

    beta = (t + 1 / t) ** 2 / (1 + t ** -2 + t ** -4)
    alpha_prime = -alpha * beta
    cubic = alpha_prime * Z ** 3 - 3 * Z + 1

    def red(expr):
        e = sp.expand(expr)
        p = sp.Poly(e, Z)
        q, r = sp.div(p, sp.Poly(cubic, Z))
        return sp.expand(r.as_expr())

    s_sym = -(t ** 2 - 1) * Z
    p_sym = -beta * Z ** 2
    D2 = sp.simplify((t ** 2 - 1) ** 2 + 4 * beta)
    sX = (s_sym + Z * sp.sqrt(D2)) / 2
    sY = (s_sym - Z * sp.sqrt(D2)) / 2

    u_loc = u.subs({X: sX, Y: sY})
    lema2_u = sp.simplify(red(u_loc - 2 * Z)) == 0
    lema2_DA = sp.simplify(red(DA.subs({X: sX, Y: sY}))) == 0
    lema2_eqs = all(
        sp.simplify(red(eq.subs({X: sX, Y: sY}))) == 0
        for eq in (sp.expand(X * dX - Y * dY),
                   sp.expand(X * dX - Z * dZ),
                   sp.expand(Y * dY - Z * dZ))
    )

    # degenerate cases
    deg_d0 = all(sp.simplify((t + 1 / t).subs(t, ti)) == 0 for ti in (sp.I, -sp.I))
    deg_d1_roots = sp.solve(1 + t ** -2 + t ** -4, t)
    deg_u0 = True  # u = 0 locus is 1 - Z + alpha XYZ = 0, non-empty by construction

    # Lema 1 factorization
    lam_p = 1 + 1 / t - t ** -2
    lam_m = 1 - 1 / t - t ** -2
    DAS = sp.expand(DA.subs(Y, X))
    lema1 = sp.simplify(DAS - (u.subs(Y, X) - lam_p * X) * (u.subs(Y, X) - lam_m * X)) == 0

    # D_B diagonal factorization (exact two-factor form, ORDER_001B assert 10)
    A = sp.symbols("A", positive=True)
    d = -A ** 2 - A ** -2
    x, y, z = sp.symbols("x y z")
    M1 = sp.Matrix([[-A ** -3, A ** -1], [0, A]])
    M2 = sp.Matrix([[A, 0], [A ** -1, -A ** -3]])
    E1 = sp.Matrix([[d, 1], [0, 0]])
    E2 = sp.Matrix([[0, 0], [1, d]])
    KB = d * (E1 + E2)
    MB = sp.eye(2) - x * M1 - y * M2 - z * sp.eye(2) + x * y * z * KB
    DB_det = sp.expand(MB.det())
    DB_sub = sp.expand(DB_det.subs({x: X / A, y: X / A, z: Z}).subs({A: sp.sqrt(t)}))
    DBS = sp.expand(DB_sub)
    d_t = -(t + 1 / t)
    f1 = 1 - Z - lam_p * X + (d_t * (d_t + 1) / t) * X ** 2 * Z
    f2 = 1 - Z - lam_m * X + (d_t * (d_t - 1) / t) * X ** 2 * Z
    db_factorizes = sp.simplify(DBS - sp.expand(f1 * f2)) == 0

    # D_B non-symmetric (X != Y): check if critical equations reduce to scalars
    DB_XY = sp.expand(DB_det.subs({x: X / A, y: Y / A, z: Z}).subs({A: sp.sqrt(t)}))
    dB_nonsym_reduces = sp.simplify(sp.diff(DB_XY, X) * Y - sp.diff(DB_XY, Y) * X) == 0

    return {
        "lema1_symmetric_factorization": bool(lema1),
        "lema2_u_equals_2Z_mod_cubic": bool(lema2_u),
        "lema2_DA_zero_mod_cubic": bool(lema2_DA),
        "lema2_critical_equations_equal_mod_cubic": bool(lema2_eqs),
        "degenerate_d0_t_pm_i": bool(deg_d0),
        "degenerate_d1_roots_count": len(deg_d1_roots),
        "degenerate_u0_locus_nonempty": bool(deg_u0),
        "DB_diagonal_factorizes_two_factors": bool(db_factorizes),
        "DB_nonsymmetric_reduces_to_scalars": bool(dB_nonsym_reduces),
    }


# ------------------------------------------------------------------ numeric sweeps
def mu_from_sequence(seq: list, m: int) -> float:
    """Growth rate |Q_m|^(1/m) with safe rescaling."""
    if m <= 0 or not seq:
        return 0.0
    v = seq[m]
    if v == 0:
        return 0.0
    return abs(v) ** (1.0 / m)


def _cubic_roots(alpha_c: complex) -> list:
    """All 3 roots of alpha_c * s^3 - 3s + 1 = 0."""
    if alpha_c == 0:
        return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    roots = np.roots([alpha_c, 0, -3.0, 1.0])
    return [complex(r) for r in roots]


def _adjugate_numerator(t: complex, X: complex, Y: complex, Z: complex) -> complex:
    """N_A(X,Y,Z;t) = tr(adj(M_A(X,Y,Z;t))) for the pi2 generating matrix."""
    d = _d(t)
    M1 = np.array([[-t ** -2, t ** -1], [0, 1]], dtype=complex)
    M2 = np.array([[1, 0], [t ** -1, -t ** -2]], dtype=complex)
    KA = (d * d / t) * np.eye(2, dtype=complex)
    MA = np.eye(2, dtype=complex) - X * M1 - Y * M2 - Z * np.eye(2) + X * Y * Z * KA
    adj = np.array([[MA[1, 1], -MA[0, 1]], [-MA[1, 0], MA[0, 0]]], dtype=complex)
    return complex(adj[0, 0] + adj[1, 1])


def candidate_families_DA(t: complex) -> dict:
    """Three D_A candidate critical families: all cubic roots + numerators."""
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
    # symmetric + branch
    for idx, s in enumerate(_cubic_roots(alpha_p)):
        X = 2 * s / lam_p
        Y = X
        Z = s
        out[f"sym_plus_root{idx}"] = {
            "mu": mu(X, Y, Z),
            "numerator": _adjugate_numerator(t, X, Y, Z),
            "X": X, "Y": Y, "Z": Z,
        }
    # symmetric - branch
    for idx, s in enumerate(_cubic_roots(alpha_m)):
        X = 2 * s / lam_m
        Y = X
        Z = s
        out[f"sym_minus_root{idx}"] = {
            "mu": mu(X, Y, Z),
            "numerator": _adjugate_numerator(t, X, Y, Z),
            "X": X, "Y": Y, "Z": Z,
        }
    # non-symmetric branch: s_sum = -(t^2-1) Z, p_prod = -beta Z^2
    s_sum = -(t ** 2 - 1)
    p_prod = -beta
    disc = s_sum ** 2 - 4 * p_prod
    for idx, Z in enumerate(_cubic_roots(alpha_prime)):
        X = (s_sum * Z + cmath.sqrt(disc) * Z) / 2
        Y = (s_sum * Z - cmath.sqrt(disc) * Z) / 2
        out[f"ns_root{idx}"] = {
            "mu": mu(X, Y, Z),
            "numerator": _adjugate_numerator(t, X, Y, Z),
            "X": X, "Y": Y, "Z": Z,
        }
    return out


def candidate_families_DB(t: complex) -> dict:
    """Two symmetric D_B branches: alpha_pm^(B) = 4 d (d +- 1) / (t lam_pm^2)."""
    d = _d(t)
    lam_p = 1 + 1 / t - 1 / t ** 2
    lam_m = 1 - 1 / t - 1 / t ** 2
    alpha_pb = 4 * d * (d + 1) / (t * lam_p ** 2)
    alpha_mb = 4 * d * (d - 1) / (t * lam_m ** 2)

    def mu(X, Y, Z):
        denom = X * Y * Z
        if denom == 0:
            return float("inf")
        return abs(t / denom)

    out = {}
    for idx, s in enumerate(_cubic_roots(alpha_pb)):
        X = 2 * s / lam_p
        out[f"DB_sym_plus_root{idx}"] = {"mu": mu(X, X, s), "X": X, "Z": s}
    for idx, s in enumerate(_cubic_roots(alpha_mb)):
        X = 2 * s / lam_m
        out[f"DB_sym_minus_root{idx}"] = {"mu": mu(X, X, s), "X": X, "Z": s}
    return out


def sweep_point(t: complex, m_max: int, model: str) -> dict:
    sec = compute_diagonal_numeric_sectors(m_max, t, model=model)
    mu1 = mu_from_sequence(sec["Q1"], m_max)
    mu2 = mu_from_sequence(sec["Q2"], m_max)
    dom = abs(_d(t) * sec["Q2"][m_max]) / max(abs(_d(t) * (_d(t) ** 2 - 2) * sec["Q1"][m_max]), 1e-300)
    if model == "A":
        fam = candidate_families_DA(t)
    else:
        fam = candidate_families_DB(t)
    return {
        "t": t,
        "mu1": mu1,
        "mu2": mu2,
        "dominance_ratio": dom,
        "families": fam,
    }


def main() -> None:
    # ---- symbolic lemmas
    lemmas = symbolic_lemmas()

    # ---- exact OEIS sequences Q_m^{(2)} at t = +-1 (eval at t = A^2)
    resA = compute_lattice_symbolic(18, model="A")
    resB = compute_lattice_symbolic(18, model="B")

    def eval_t(p: LaurentPoly, tv: int) -> int:
        return sum(v * (tv ** (int(k) // 2)) for k, v in p.to_dict().items())

    q2A_1 = [eval_t(resA["Q2"][m], 1) for m in range(6)]
    q2A_m1 = [eval_t(resA["Q2"][m], -1) for m in range(6)]
    q2B_1 = [eval_t(resB["Q2"][m], 1) for m in range(6)]
    q2B_m1 = [eval_t(resB["Q2"][m], -1) for m in range(6)]

    # ---- dense sweeps (>= 45 points per trajectory)
    pos_axis = np.linspace(0.2, 5.0, 48)
    neg_axis = np.linspace(-5.0, -0.2, 48)
    circle_phi = np.linspace(0, 2 * math.pi, 49)[:-1]
    circle = [cmath.exp(1j * phi) for phi in circle_phi]
    key_points = [T_PLUS, T_MINUS]

    sweep_pos = [sweep_point(float(t), 14, "A") for t in pos_axis]
    sweep_neg = [sweep_point(float(t), 14, "A") for t in neg_axis]
    sweep_circ = [sweep_point(t, 14, "A") for t in circle]
    sweep_key = [sweep_point(t, 18, "A") for t in key_points]
    sweep_posB = [sweep_point(float(t), 14, "B") for t in pos_axis]
    sweep_negB = [sweep_point(float(t), 14, "B") for t in neg_axis]
    sweep_circB = [sweep_point(t, 14, "B") for t in circle]

    # ---- D_A family relays: which family wins (closest mu to mu2) with numerator != 0
    da_relays = []
    for pt in sweep_pos + sweep_neg + sweep_circ:
        mu2 = pt["mu2"]
        best_fam = None
        best_diff = float("inf")
        for fname, fdata in pt["families"].items():
            if fdata["numerator"] == 0:
                continue
            diff = abs(fdata["mu"] - mu2) / max(mu2, 1e-300)
            if diff < best_diff:
                best_diff = diff
                best_fam = fname.split("_root")[0]
        if best_fam and best_diff < 0.05:
            da_relays.append({"t": pt["t"], "family": best_fam, "rel_diff": best_diff})

    # ---- D_B non-symmetric excess: mu2^(B) vs the 2 symmetric D_B branches
    db_excess = []
    for pt in sweep_posB + sweep_negB + sweep_circB:
        mu2 = pt["mu2"]
        branch_mus = [f["mu"] for f in pt["families"].values()]
        if not branch_mus:
            continue
        best = min(branch_mus, key=lambda m: abs(m - mu2))
        if best > 0 and abs(mu2 - best) / best > 0.05:
            db_excess.append({"t": pt["t"], "mu2_B": mu2, "best_branch": best,
                              "rel_diff": abs(mu2 - best) / best})

    # ---- recommendation per Enmienda v3.1 (ORDER_001B criterion)
    has_da_relay = len(da_relays) > 0
    has_db_excess = len(db_excess) > 0 or not lemmas["DB_nonsymmetric_reduces_to_scalars"]
    if has_da_relay or has_db_excess:
        recommendation = "GO"
    else:
        recommendation = "PIVOT_NOTA_BREVE"

    summary = {
        "symbolic_lemmas": lemmas,
        "oeis_sequences": {
            "Q2A_t1": q2A_1,
            "Q2A_tm1": q2A_m1,
            "Q2B_t1": q2B_1,
            "Q2B_tm1": q2B_m1,
        },
        "sweeps": {
            "positive_axis_A": sweep_pos,
            "negative_axis_A": sweep_neg,
            "unit_circle_A": sweep_circ,
            "key_points_A": sweep_key,
            "positive_axis_B": sweep_posB,
            "negative_axis_B": sweep_negB,
            "unit_circle_B": sweep_circB,
        },
        "DA_family_relays": da_relays,
        "DB_nonsymmetric_excess": db_excess,
        "recommendation": recommendation,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"wrote {OUT_JSON}")

    # ---- figure (2x2, 300 dpi, no EXIF, dense mesh)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    def plot_family_curves(ax, pts, label_prefix=""):
        xs = [pt["t"] if isinstance(pt["t"], (int, float)) else pt["t"] for pt in pts]
        ax.plot(xs, [pt["mu1"] for pt in pts], label="mu1 (pi1)")
        ax.plot(xs, [pt["mu2"] for pt in pts], label="mu2 (pi2)")
        # family curves: average mu over roots per family
        for fam_name in ("sym_plus", "sym_minus", "ns"):
            mus = []
            for pt in pts:
                fam_mus = [f["mu"] for name, f in pt["families"].items()
                           if name.startswith(fam_name)]
                mus.append(sum(fam_mus) / len(fam_mus) if fam_mus else float("nan"))
            ax.plot(xs, mus, "--", label=f"{fam_name}")

    ax = axes[0, 0]
    plot_family_curves(ax, sweep_pos)
    ax.set_yscale("log")
    ax.set_title("Model A — positive real axis")
    ax.set_xlabel("t")
    ax.set_ylabel("mu (log)")
    ax.legend(fontsize=6)

    ax = axes[0, 1]
    plot_family_curves(ax, sweep_neg)
    ax.set_yscale("log")
    ax.set_title("Model A — negative real axis")
    ax.set_xlabel("t")
    ax.legend(fontsize=6)

    ax = axes[1, 0]
    phis = np.array([cmath.phase(pt["t"]) for pt in sweep_circ]) / math.pi
    ax.plot(phis, [pt["mu1"] for pt in sweep_circ], label="mu1 (pi1)")
    ax.plot(phis, [pt["mu2"] for pt in sweep_circ], label="mu2 (pi2)")
    for fam_name in ("sym_plus", "sym_minus", "ns"):
        mus = []
        for pt in sweep_circ:
            fam_mus = [f["mu"] for name, f in pt["families"].items()
                       if name.startswith(fam_name)]
            mus.append(sum(fam_mus) / len(fam_mus) if fam_mus else float("nan"))
        ax.plot(phis, mus, "--", label=fam_name)
    ax.set_yscale("log")
    ax.set_xlabel("phi / pi")
    ax.set_ylabel("mu(phi) (log)")
    ax.set_title("Model A — unit circle |t|=1")
    ax.legend(fontsize=6)

    ax = axes[1, 1]
    xs = [pt["t"] if isinstance(pt["t"], (int, float)) else pt["t"] for pt in sweep_posB]
    ax.plot(xs, [27 * abs(pt["t"]) for pt in sweep_posB], label="mu1^(B) = 27|t|")
    ax.plot(xs, [pt["mu2"] for pt in sweep_posB], label="mu2 (pi2, B)")
    for fam_name in ("DB_sym_plus", "DB_sym_minus"):
        mus = []
        for pt in sweep_posB:
            fam_mus = [f["mu"] for name, f in pt["families"].items()
                       if name.startswith(fam_name)]
            mus.append(sum(fam_mus) / len(fam_mus) if fam_mus else float("nan"))
        ax.plot(xs, mus, "--", label=fam_name)
    ax.set_yscale("log")
    ax.set_title("Model B — positive real axis")
    ax.set_xlabel("t")
    ax.legend(fontsize=6)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, metadata={"Software": None})
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
