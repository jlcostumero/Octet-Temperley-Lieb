# -*- coding: utf-8 -*-
"""
t020_generate_figures_and_tables.py — T-020 final figures, .tex tables, SSOT macros.

Reads salidas/t020_acsv_results.json + salidas/t020_exact_polynomials.json and produces:
  - publication/fig1_modelA_relays_1d.{pdf,png}
  - publication/fig2_modelA_phase_map_2d.{pdf,png}
  - publication/fig3_modelB_irreducible_acsv.{pdf,png}
  - publication/fig4_complex_zeros_t_plane.{pdf,png}
  - publication/tables/table_exact_sequences.tex
  - publication/tables/table_acsv_benchmarks.tex
  - publication/summary_metrics.json  (via engine/build_math_macros.py -> metrics_macros.tex)
"""
from __future__ import annotations

import cmath
import json
import math
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_STUDY = _HERE.parent
_REPO = _STUDY.parent.parent
sys.path.insert(0, str(_HERE))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PUB = _STUDY / "publication" if (_STUDY / "publication").is_dir() else _STUDY
FIG = PUB
TAB = PUB / "tables"
SAL = _STUDY / "salidas" if (_STUDY / "salidas").is_dir() else _STUDY / "data"

TAU2 = 3.3829757679062374
T_PLUS = complex(-0.1914878839531187, 0.5088517788327380)
T_MINUS = complex(-0.1914878839531187, -0.5088517788327380)

FAM_COLORS = {"sym_plus": "#1f77b4", "sym_minus": "#d62728", "ns": "#2ca02c", "none": "#7f7f7f"}
FAM_LABELS = {"sym_plus": r"$\mathrm{sym}_+$", "sym_minus": r"$\mathrm{sym}_-$", "ns": r"$X\neq Y$ (ns)"}


def _load():
    with open(SAL / "t020_acsv_results.json", encoding="utf-8") as f:
        acsv = json.load(f)
    with open(SAL / "t020_exact_polynomials.json", encoding="utf-8") as f:
        polys = json.load(f)
    return acsv, polys


def _save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    # Fixed CreationDate -> deterministic PDF bytes (stable manifest hashes).
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.pdf')} + .png")


# ------------------------------------------------------------------ fig1: Model A 1D relays
def fig1(acsv):
    bench = acsv["benchmarks"]
    relay = acsv["relay_positive"]
    cusp = acsv["cusp_minus1"]
    tc = relay["tc_sym_minus_to_ns"]

    from braid_pascal_engine import compute_diagonal_numeric_sectors
    from t020_acsv_full import (candidate_families_DA, envelope_mu, envelope_mu_log,
                                period2_mu_log, richardson_mu, richardson_mu_log,
                                winning_family_DA)

    def fam_curve(ts, prefix):
        mus = []
        for tv in ts:
            fam = candidate_families_DA(complex(tv))
            vals = [f["mu"] for n, f in fam.items()
                    if n.startswith(prefix) and math.isfinite(f["mu"])]
            mus.append(max(vals) if vals else np.nan)
        return mus

    pos_ts = np.linspace(0.2, 5.0, 48)
    neg_ts = np.linspace(-5.0, -0.2, 48)
    M_SWEEP = 28
    pos_sec = [compute_diagonal_numeric_sectors(M_SWEEP, complex(t), model="A") for t in pos_ts]
    neg_sec = [compute_diagonal_numeric_sectors(M_SWEEP, complex(t), model="A") for t in neg_ts]
    pos_mu = [
        period2_mu_log(s["log_abs_Q2"], M_SWEEP, lo=20) if abs(t - tc) < 0.12
        else richardson_mu_log(s["log_abs_Q2"], M_SWEEP)
        for t, s in zip(pos_ts, pos_sec)
    ]
    pos_mu1 = [envelope_mu_log(s["log_abs_Q1"], M_SWEEP, lo=16) for s in pos_sec]
    pos_env = [envelope_mu_log(s["log_abs_Q2"], M_SWEEP, lo=16) for s in pos_sec]
    neg_mu = [
        period2_mu_log(s["log_abs_Q2"], M_SWEEP, lo=20) if abs(t + 1.0) < 0.12
        else richardson_mu_log(s["log_abs_Q2"], M_SWEEP)
        for t, s in zip(neg_ts, neg_sec)
    ]
    neg_mu1 = [envelope_mu_log(s["log_abs_Q1"], M_SWEEP, lo=16) for s in neg_sec]
    pos_sp = fam_curve(pos_ts, "sym_plus")
    pos_sm = fam_curve(pos_ts, "sym_minus")
    pos_ns = fam_curve(pos_ts, "ns")
    neg_sp = fam_curve(neg_ts, "sym_plus")
    neg_sm = fam_curve(neg_ts, "sym_minus")
    neg_ns = fam_curve(neg_ts, "ns")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # panel 1: positive axis t>0 — env near relay, ylim(4,1500)
    axes[0].semilogy(pos_ts, pos_mu, "k-", lw=2, label=r"$\hat{\mu}_2^{(A)}$ (Rich)")
    axes[0].semilogy(pos_ts, pos_env, "k:", lw=1.5, label=r"$\hat{\mu}_2^{(A)}$ env")
    axes[0].semilogy(pos_ts, pos_mu1, "0.75", lw=1, label=r"$\mu_1^{(A)}$")
    axes[0].semilogy(pos_ts, pos_sp, "--", color=FAM_COLORS["sym_plus"], lw=1.3, label="sym+")
    axes[0].semilogy(pos_ts, pos_sm, "--", color=FAM_COLORS["sym_minus"], lw=1.3, label="sym-")
    axes[0].semilogy(pos_ts, pos_ns, "--", color=FAM_COLORS["ns"], lw=1.3, label="ns")
    axes[0].axvline(tc, color="gray", ls="--", lw=1, label=f"relay $t_c={tc:.4f}$")
    axes[0].set_ylim(4, 1500)
    axes[0].set_title("Model A — positive real axis")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("mu (log)")
    axes[0].legend(fontsize=6, ncol=2)

    # panel 2: negative axis with cusp annotation
    axes[1].semilogy(neg_ts, neg_mu, "k-", lw=2, label=r"$\hat{\mu}_2^{(A)}$")
    axes[1].semilogy(neg_ts, neg_mu1, "0.75", lw=1, label=r"$\mu_1^{(A)}$")
    axes[1].semilogy(neg_ts, neg_sp, "--", color=FAM_COLORS["sym_plus"], lw=1.3, label="sym+")
    axes[1].semilogy(neg_ts, neg_sm, "--", color=FAM_COLORS["sym_minus"], lw=1.3, label="sym-")
    axes[1].semilogy(neg_ts, neg_ns, "--", color=FAM_COLORS["ns"], lw=1.3, label="ns")
    axes[1].plot([-1.0], [16.0], "r*", ms=14, label="cusp $t=-1$, $\\mu=16$")
    axes[1].annotate(f"$\\Delta\\mu'(-1)={cusp['jump']:.1f}$", xy=(-1.0, 16.0),
                     xytext=(-3.2, 60), arrowprops=dict(arrowstyle="->", color="r"))
    axes[1].set_title("Model A — negative real axis (cusp)")
    axes[1].set_xlabel("t")
    axes[1].legend(fontsize=6, ncol=2)

    # panel 3: unit circle |t|=1 — env only (no Richardson spikes), ylim(4,80)
    phis = np.linspace(-math.pi, math.pi, 97)[:-1]
    circ_sec = [compute_diagonal_numeric_sectors(16, cmath.exp(1j * p), model="A") for p in phis]
    circ_env = [envelope_mu(s["Q2"], 16) for s in circ_sec]
    circ_mu1 = [richardson_mu(s["Q1"], 16) for s in circ_sec]
    circ_sp = fam_curve([cmath.exp(1j * p) for p in phis], "sym_plus")
    circ_sm = fam_curve([cmath.exp(1j * p) for p in phis], "sym_minus")
    circ_ns = fam_curve([cmath.exp(1j * p) for p in phis], "ns")
    xphi = phis / math.pi
    axes[2].semilogy(xphi, circ_env, "k-", lw=2, label=r"$\hat{\mu}_2^{(A)}$ env")
    axes[2].semilogy(xphi, circ_mu1, "0.75", lw=1, label=r"$\mu_1^{(A)}$")
    axes[2].semilogy(xphi, circ_sp, "--", color=FAM_COLORS["sym_plus"], lw=1.3, label="sym+")
    axes[2].semilogy(xphi, circ_sm, "--", color=FAM_COLORS["sym_minus"], lw=1.3, label="sym-")
    axes[2].semilogy(xphi, circ_ns, "--", color=FAM_COLORS["ns"], lw=1.3, label="ns")
    for xv, yv, lab in [(0.0, 33.75, r"$t=1$"), (0.5, 33.75, r"$t=i$"),
                        (-0.5, 33.75, r"$t=-i$"), (1.0, 16.0, r"$t=-1$"),
                        (-1.0, 16.0, r"$t=-1$")]:
        axes[2].plot([xv], [yv], "r*", ms=9)
    axes[2].set_ylim(4, 80)
    axes[2].set_title("Model A — unit circle |t|=1 (env)")
    axes[2].set_xlabel(r"$\phi/\pi$")
    axes[2].legend(fontsize=6, ncol=2)

    fig.tight_layout()
    _save(fig, FIG / "fig1_modelA_relays_1d")


# ------------------------------------------------------------------ fig2: 2D phase map
def fig2(acsv):
    grid = np.array(acsv["phase_map_grid"])
    re = np.array(acsv["phase_map_re"])
    im = np.array(acsv["phase_map_im"])
    areas = acsv["phase_map_areas"]

    fig, ax = plt.subplots(figsize=(8, 6))
    # BoundaryNorm synced exactly with legend patches: sym_+ blue, sym_- red, ns green
    cmap = matplotlib.colors.ListedColormap([FAM_COLORS["sym_plus"], FAM_COLORS["sym_minus"], FAM_COLORS["ns"]])
    norm = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)
    ax.pcolormesh(re, im, grid, cmap=cmap, norm=norm, shading="auto", alpha=0.85)
    # unit circle
    theta = np.linspace(0, 2 * math.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k--", lw=1, label=r"$|t|=1$")
    # key points
    for name, tv in [(r"$t=-1$", -1.0), (r"$t=1$", 1.0), (r"$\tau^2$", TAU2),
                     (r"$t_+$", T_PLUS), (r"$t_-$", T_MINUS)]:
        if isinstance(tv, complex):
            ax.plot(tv.real, tv.imag, "k*", ms=10)
        else:
            ax.plot(tv, 0, "k*", ms=10)
    # d = +-1 poles: 1 + t^-2 + t^-4 = 0 => t^2 = (-1 +- i sqrt3)/2
    for s in [complex(-0.5, math.sqrt(3) / 2), complex(-0.5, -math.sqrt(3) / 2),
              complex(0.5, math.sqrt(3) / 2), complex(0.5, -math.sqrt(3) / 2)]:
        ax.plot(s.real, s.imag, "kx", ms=9, mew=2,
                label="d=+-1 poles" if s == complex(-0.5, math.sqrt(3) / 2) else None)
    # complex zeros of Q_7^(2,A) within the window
    zeros = acsv["complex_zeros"]["Q2A_m7"]
    for z in zeros:
        zv = complex(z)
        if abs(zv.real) <= 4.5 and abs(zv.imag) <= 3.0:
            ax.plot(zv.real, zv.imag, "co", ms=4, alpha=0.6)
    ax.set_xlim(-3.5, 4.5)
    ax.set_ylim(-3.0, 3.0)
    ax.set_title("Model A — 2D dominance phase map")
    ax.set_xlabel(r"$\mathrm{Re}(t)$")
    ax.set_ylabel(r"$\mathrm{Im}(t)$")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAM_COLORS[k]) for k in ["sym_plus", "sym_minus", "ns"]]
    labels = [f"{FAM_LABELS[k]} ({areas[k]*100:.1f}%)" for k in ["sym_plus", "sym_minus", "ns"]]
    ax.legend(handles, labels, fontsize=7, loc="upper right")
    fig.tight_layout()
    _save(fig, FIG / "fig2_modelA_phase_map_2d")


# ------------------------------------------------------------------ fig3: Model B irreducible ACSV
def fig3(acsv):
    bench = acsv["benchmarks"]
    sweep = acsv["DB_ns_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # panel 1: positive real axis — dense contributing quintic curve + envelope + relay
    pos = sweep["positive"]
    xs = [p["t"] for p in pos]
    axes[0].semilogy(xs, [p["mu2_B_rich"] for p in pos], "k-", lw=2, label=r"$\hat{\mu}_2^{(B)}$ (Rich)")
    axes[0].semilogy(xs, [p["mu2_B_env"] for p in pos], "k:", lw=1.5, label=r"$\hat{\mu}_2^{(B)}$ env")
    axes[0].semilogy(xs, [27 * p["t"] for p in pos], "0.75", lw=1, label=r"$\mu_1^{(B)}=27|t|$")
    axes[0].semilogy(xs, [p["mu2_B_ns_contrib"] for p in pos], "g--", lw=2,
                     label=r"$\mu_{2,\mathrm{ns}}^{(B)}$ (irred. $P_5$)")
    # symmetric branches at benchmark points
    bench_pos = [(float(b["t"]), b) for b in bench.values() if isinstance(b["t"], (int, float)) and b["t"] > 0]
    bench_pos.sort()
    axes[0].semilogy([p[0] for p in bench_pos], [p[1]["mu2_B_sym_plus"] for p in bench_pos], "b:", lw=1.5, label=r"$\mathrm{sym}_+$")
    axes[0].semilogy([p[0] for p in bench_pos], [p[1]["mu2_B_sym_minus"] for p in bench_pos], "r:", lw=1.5, label=r"$\mathrm{sym}_-$")
    # relay t_c^(B) where sym_minus cedes to P_5
    tc_B = acsv["relay_positive"].get("tc_B_sym_minus_to_P5")
    if tc_B:
        axes[0].axvline(tc_B, color="m", ls="--", lw=1.5, label=f"relay $t_c^{{(B)}}={tc_B:.4f}$")
    axes[0].axvline(1.0, color="gray", ls="--", lw=1)
    axes[0].set_title("Model B — positive real axis")
    axes[0].set_xlabel("t")
    axes[0].legend(fontsize=6, ncol=2)

    # panel 2: unit circle — envelope estimator (no 10^5 spikes, no negatives)
    circ = sweep["circle"]
    phis = [p["phi"] / math.pi for p in circ]
    axes[1].semilogy(phis, [p["mu2_B_env"] for p in circ], "k:", lw=2, label=r"$\hat{\mu}_2^{(B)}$ env")
    axes[1].semilogy(phis, [27.0 for p in circ], "0.75", lw=1, label=r"$\mu_1^{(B)}=27$")
    axes[1].semilogy(phis, [p["mu2_B_ns_contrib"] for p in circ], "g--", lw=2,
                     label=r"$\mu_{2,\mathrm{ns}}^{(B)}$ ($P_5$)")
    axes[1].set_title("Model B — unit circle (envelope)")
    axes[1].set_xlabel(r"$\phi/\pi$")
    axes[1].legend(fontsize=6, ncol=2)

    fig.tight_layout()
    _save(fig, FIG / "fig3_modelB_irreducible_acsv")


# ------------------------------------------------------------------ fig4: complex zeros
def fig4(acsv):
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    axz = fig.add_subplot(1, 2, 2)
    theta = np.linspace(0, 2 * math.pi, 200)
    for ax_ in (ax, axz):
        ax_.plot(np.cos(theta), np.sin(theta), "k--", lw=1, label=r"$|t|=1$")
    for key, color, marker, label in [
        ("Q2A_m7", "#1f77b4", "o", r"$Q_7^{(2,A)}$ zeros"),
        ("Q2B_m7", "#d62728", "s", r"$Q_7^{(2,B)}$ zeros"),
        ("Q1A_m7", "#2ca02c", "^", r"$Q_7^{(1,A)}$ zeros"),
    ]:
        zs = acsv["complex_zeros"][key]
        xs = [complex(z).real for z in zs]
        ys = [complex(z).imag for z in zs]
        ax.plot(xs, ys, marker, color=color, ms=5, label=label)
        axz.plot(xs, ys, marker, color=color, ms=5)
    for name, tv in [(r"$t=-1$", -1.0), (r"$t=1$", 1.0), (r"$\tau^2$", TAU2),
                     (r"$t_+$", T_PLUS), (r"$t_-$", T_MINUS)]:
        if isinstance(tv, complex):
            ax.plot(tv.real, tv.imag, "k*", ms=10)
            axz.plot(tv.real, tv.imag, "k*", ms=10)
        else:
            ax.plot(tv, 0, "k*", ms=10)
            axz.plot(tv, 0, "k*", ms=10)
    # d = +-1 poles in zoom
    for s in [complex(-0.5, math.sqrt(3) / 2), complex(-0.5, -math.sqrt(3) / 2),
              complex(0.5, math.sqrt(3) / 2), complex(0.5, -math.sqrt(3) / 2)]:
        axz.plot(s.real, s.imag, "kx", ms=8, mew=2)
    ax.set_title("Complex zeros of $Q_7$ in the t-plane")
    ax.set_xlabel(r"$\mathrm{Re}(t)$")
    ax.set_ylabel(r"$\mathrm{Im}(t)$")
    ax.set_xlim(-12, 12)
    ax.set_ylim(-12, 12)
    ax.legend(fontsize=7)
    axz.set_title(r"Zoom $|t|<=2$ (accumulation near $|t|=1$)")
    axz.set_xlabel(r"$\mathrm{Re}(t)$")
    axz.set_xlim(-2.0, 2.2)
    axz.set_ylim(-2.0, 2.0)
    fig.tight_layout()
    _save(fig, FIG / "fig4_complex_zeros_t_plane")


# ------------------------------------------------------------------ tables
def table_exact_sequences(polys):
    TAB.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated from salidas/t020_exact_polynomials.json — DO NOT EDIT",
        r"\begin{tabular}{crrrr}",
        r"\toprule",
        r"$m$ & $Q_m^{(2,A)}(1)$ & $Q_m^{(2,A)}(-1)$ & $Q_m^{(2,B)}(1)$ & $Q_m^{(2,B)}(-1)$ \\",
        r"\midrule",
    ]

    def eval_t(coeffs, tv):
        s = 0
        for k_str, c in coeffs.items():
            k = int(k_str)
            if k % 2 != 0:
                continue
            s += c * tv ** (k // 2)
        return s

    for m in range(0, 7):
        q2a1 = eval_t(polys["Q2A"][str(m)], 1)
        q2a_m1 = eval_t(polys["Q2A"][str(m)], -1)
        q2b1 = eval_t(polys["Q2B"][str(m)], 1)
        q2b_m1 = eval_t(polys["Q2B"][str(m)], -1)
        lines.append(f"{m} & {int(round(q2a1))} & {int(round(q2a_m1))} & {int(round(q2b1))} & {int(round(q2b_m1))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (TAB / "table_exact_sequences.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {TAB / 'table_exact_sequences.tex'}")


def _fmt_t(name, tv):
    """Clean LaTeX label for the benchmark t value."""
    if name == "tau2":
        return r"$\tau^2$"
    if name == "i":
        return r"$i$"
    if name == "exp_ipi4":
        return r"$e^{i\pi/4}$"
    if name == "exp_i3pi4":
        return r"$e^{i3\pi/4}$"
    if name == "t_plus":
        return r"$t_+$"
    if name == "t_minus":
        return r"$t_-$"
    if isinstance(tv, complex):
        return f"${tv.real:.4g}{tv.imag:+.4g}i$"
    return f"{tv:.4g}"


def _fmt_num(v):
    """Format a float for the table; '---' for nan/inf."""
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "---"
    return f"{v:.4f}"


def table_acsv_benchmarks(acsv):
    TAB.mkdir(parents=True, exist_ok=True)
    bench = acsv["benchmarks"]
    lines = [
        "% Auto-generated from salidas/t020_acsv_results.json — DO NOT EDIT",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"$t$ & $\hat{\mu}_2^{(A)}$ & Est. & winner & $\mathrm{rel}\,err_A$ & $\hat{\mu}_2^{(B)}$ & $\mu_{2,\mathrm{ns}}^{(B)}$ & $\mathrm{rel}\,err_B$ \\",
        r"\midrule",
    ]
    for name in ["0.2", "0.5", "1.0", "2.0", "tau2", "5.0", "-5.0", "-2.0", "-1.0", "-0.5", "i", "exp_ipi4", "exp_i3pi4", "t_plus", "t_minus"]:
        b = bench[name]
        tv = b["t"]
        tv_str = _fmt_t(name, tv)
        win = (b["winning_family_A"] or "-").replace("_", r"\_")
        est = b.get("estimator_A", "Rich")
        lines.append(
            f"{tv_str} & {_fmt_num(b['mu2_A_selected'])} & {est} & {win} & {_fmt_num(b['rel_err_A'])} & "
            f"{_fmt_num(b['mu2_B_selected'])} & {_fmt_num(b['mu2_B_ns_exact'])} & {_fmt_num(b['rel_err_B_ns'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (TAB / "table_acsv_benchmarks.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {TAB / 'table_acsv_benchmarks.tex'}")


# ------------------------------------------------------------------ summary_metrics + macros
def summary_and_macros(acsv, polys):
    bench = acsv["benchmarks"]
    relay = acsv["relay_positive"]
    cusp = acsv["cusp_minus1"]
    areas = acsv["phase_map_areas"]

    def flat(b):
        out = {}
        for k, v in b.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if math.isnan(v) or math.isinf(v):
                    continue
                out[k] = v
            elif isinstance(v, complex):
                if not (math.isnan(v.real) or math.isinf(v.real) or math.isnan(v.imag) or math.isinf(v.imag)):
                    out[k + "_re"] = v.real
                    out[k + "_im"] = v.imag
            elif isinstance(v, str):
                out[k] = v
        return out

    # rename benchmark keys to avoid macro-name collisions after sanitization
    bench_rename = {
        "0.2": "t02", "0.5": "t05", "1.0": "t10", "2.0": "t20", "tau2": "tau2",
        "5.0": "t50", "-5.0": "tm50", "-2.0": "tm20", "-1.0": "tm10", "-0.5": "tm05",
        "i": "ti", "exp_ipi4": "expIpi4", "exp_i3pi4": "expI3pi4",
        "t_plus": "tPlus", "t_minus": "tMinus",
    }
    summary = {
        "modelA": {
            "relayTcSymMinusToNs": relay["tc_sym_minus_to_ns"],
            "cuspMuAtMinus1": cusp["mu_sym_plus_at_minus1"],
            "cuspDerivativeJump": cusp["jump"],
            "phaseAreaSymPlus": areas["sym_plus"],
            "phaseAreaSymMinus": areas["sym_minus"],
            "phaseAreaNs": areas["ns"],
        },
        "modelB": {
            "nsMaxMuT1": acsv["DB_nonsymmetric"]["1"]["max_mu"],
            "nsMaxMuT2": acsv["DB_nonsymmetric"]["2"]["max_mu"],
            "nsMaxMuTm1": acsv["DB_nonsymmetric"]["-1"]["max_mu"],
            "relayTcBSymMinusToP5": relay.get("tc_B_sym_minus_to_P5"),
            "muAtTcB": relay.get("mu_at_tc_B"),
        },
        "benchmarks": {bench_rename[name]: flat(b) for name, b in bench.items()},
        "exactPolySeconds": polys["seconds"],
    }
    (PUB / "summary_metrics.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"wrote {PUB / 'summary_metrics.json'}")

    # run engine/build_math_macros.py
    cmd = [
        str(_REPO / "compute" / "venv" / "bin" / "python"),
        str(_REPO / "engine" / "build_math_macros.py"),
        "--input", str(PUB / "summary_metrics.json"),
        "--output", str(PUB / "metrics_macros.tex"),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit(r.returncode)


def main():
    acsv, polys = _load()
    fig1(acsv)
    fig2(acsv)
    fig3(acsv)
    fig4(acsv)
    table_exact_sequences(polys)
    table_acsv_benchmarks(acsv)
    summary_and_macros(acsv, polys)
    print("=== figures/tables/macros done ===")


if __name__ == "__main__":
    main()
