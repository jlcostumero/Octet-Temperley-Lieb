# -*- coding: utf-8 -*-
"""
test_t020_acsv_verification.py — Strong mathematical asserts for OP-2026-08 (T-020).

All tests are exact or high-precision numeric. Do not relax.
"""
from __future__ import annotations

import cmath
import json
import math
import re
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_STUDY = _HERE.parent
_REPO = _STUDY.parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_STUDY / "scripts"))
sys.path.insert(0, str(_STUDY))
sys.path.insert(0, str(_REPO))

from t020_acsv_full import (  # noqa: E402
    BENCH_T,
    DB_nonsymmetric_contributing,
    DB_nonsymmetric_points,
    DB_nonsymmetric_quintic,
    TAU2,
    T_MINUS,
    T_PLUS,
    candidate_families_DA,
    envelope_mu,
    richardson_mu,
    winning_family_DA,
)
from braid_pascal_engine import compute_diagonal_numeric_sectors  # noqa: E402

import sympy as sp

PUB = _STUDY / "publication" if (_STUDY / "publication").is_dir() else _STUDY
SAL = _STUDY / "salidas" if (_STUDY / "salidas").is_dir() else _STUDY / "data"


def _load_acsv():
    with open(SAL / "t020_acsv_results.json", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ 1. Richardson < 1%
def test_modelA_richardson_matches_acsv_under_1pct():
    """Non-oscillatory key points: rel_err_A < 1% and |numerator_winner| > 1e-6."""
    acsv = _load_acsv()
    bench = acsv["benchmarks"]
    # non-oscillatory points per ORDER test 1
    non_osc = ["0.2", "1.0", "2.0", "tau2", "-5.0", "-2.0", "-1.0", "-0.5"]
    for name in non_osc:
        b = bench[name]
        assert b["rel_err_A"] < 0.01, (name, b["rel_err_A"])
        num = b["numerator_winner_A"]
        if isinstance(num, str):
            num = complex(num)
        assert abs(num) > 1e-6, (name, num)


# ------------------------------------------------------------------ 2. cusp at t=-1
def test_modelA_cusp_at_t_minus_1_exact():
    """t=-1 (d=+2): mu_sym+ = mu_sym- = 16 exactly; winner flips sym_minus->sym_plus; jump>1."""
    acsv = _load_acsv()
    bench = acsv["benchmarks"]
    cusp = acsv["cusp_minus1"]
    assert abs(cusp["mu_sym_plus_at_minus1"] - 16.0) < 1e-10
    assert abs(cusp["mu_sym_minus_at_minus1"] - 16.0) < 1e-10
    # winner changes from sym_minus at t=-1.1 to sym_plus at t=-0.9
    fam_m11 = candidate_families_DA(complex(-1.1))
    fam_m09 = candidate_families_DA(complex(-0.9))
    win_m11, _, _ = winning_family_DA(complex(-1.1))
    win_m09, _, _ = winning_family_DA(complex(-0.9))
    assert win_m11 == "sym_minus", win_m11
    assert win_m09 == "sym_plus", win_m09
    # derivative jump
    assert cusp["jump"] > 1.0, cusp["jump"]


# ------------------------------------------------------------------ 3. positive relay
def test_modelA_positive_relay_exists():
    """t=0.2 wins sym_minus, t=1.0 wins ns; t_c in (0.3,0.7) with |mu_sym- - mu_ns|<1e-6."""
    acsv = _load_acsv()
    relay = acsv["relay_positive"]
    tc = relay["tc_sym_minus_to_ns"]
    assert 0.3 < tc < 0.7, tc
    # at t_c the two families coincide
    fam = candidate_families_DA(complex(tc))
    mu_sm = max(f["mu"] for n, f in fam.items() if n.startswith("sym_minus") and math.isfinite(f["mu"]))
    mu_ns = max(f["mu"] for n, f in fam.items() if n.startswith("ns") and math.isfinite(f["mu"]))
    assert abs(mu_sm - mu_ns) < 1e-6, (mu_sm, mu_ns)
    # winners at endpoints
    win_02, _, _ = winning_family_DA(complex(0.2))
    win_10, _, _ = winning_family_DA(complex(1.0))
    assert win_02 == "sym_minus", win_02
    assert win_10 == "ns", win_10


# ------------------------------------------------------------------ 4. D_B non-symmetric at t=1
def test_modelB_nonsymmetric_acsv_explains_excess_at_t1():
    """t=1: mu2_B_ns_exact > 2.5*max(sym) and rel_err vs empirical < 1%."""
    acsv = _load_acsv()
    bench = acsv["benchmarks"]["1.0"]
    mu_ns = bench["mu2_B_ns_exact"]
    mu_sym = max(bench["mu2_B_sym_plus"], bench["mu2_B_sym_minus"])
    assert mu_ns > 2.5 * mu_sym, (mu_ns, mu_sym)
    assert bench["rel_err_B_ns"] < 0.01, bench["rel_err_B_ns"]
    # exact symbolic check: quintic at t=1 reduces to 4z^5-4z^4-16z^3-9z+3 (ORDER_003B exact P_5)
    quintic = DB_nonsymmetric_quintic(sp.Symbol("t"))
    fz = sp.expand(quintic.subs(sp.Symbol("t"), 1))
    target = 4 * sp.Symbol("z") ** 5 - 4 * sp.Symbol("z") ** 4 - 16 * sp.Symbol("z") ** 3 - 9 * sp.Symbol("z") + 3
    assert sp.simplify(fz - target) == 0


# ------------------------------------------------------------------ 5. summary metrics + macros
def test_summary_metrics_and_alphabetic_macros():
    """summary_metrics.json + metrics_macros.tex exist, no NaN/Inf, macros strictly alphabetical."""
    sm_path = PUB / "summary_metrics.json"
    mm_path = PUB / "metrics_macros.tex"
    assert sm_path.exists()
    assert mm_path.exists()
    sm_text = sm_path.read_text(encoding="utf-8")
    assert "NaN" not in sm_text
    assert "Infinity" not in sm_text
    mm_text = mm_path.read_text(encoding="utf-8")
    # every \newcommand{\Val...} has strictly alphabetical name (no digits/hyphens/underscores)
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}", mm_text):
        assert m.group(1).isalpha(), m.group(1)
    # no macro name contains a digit, hyphen or underscore
    for m in re.finditer(r"\\newcommand\{\\([^}]*)\}", mm_text):
        name = m.group(1)
        assert name.isalpha(), name
