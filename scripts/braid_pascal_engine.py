# -*- coding: utf-8 -*-
"""
braid_pascal_engine.py — Exact 3D Octet Truss recurrence lifted to TL_3(d)/B_3.

Models:
    A: kappa_A = d^2 * 1        (scalar octahedral interference)
    B: kappa_B = d * (e1 + e2)  (non-scalar octahedral coupling, pi1 untouched)
    scalar: rho(sigma_j) -> 1, kappa -> alpha * 1 (control vs core/recurrence_engine)

Symbolic engine uses dict[int, int] LaurentPolys only (zero float64).
Numeric sector engine uses complex128 on the decoupled pi1 (scalar) and pi2
(2x2 matrix) recurrences, which depend only on t = A^2.
"""
from __future__ import annotations

import cmath
import math
from typing import Dict, List, Tuple

import numpy as np

from laurent_poly import A_INV, A_VAR, D_POLY, ONE, ZERO, LaurentPoly
from tl3_algebra import (
    TL3Element,
    markov_trace,
    pi1,
    pi2,
    pi2_matrices,
    sigma1,
    sigma2,
    sigma1_inv,
    sigma2_inv,
)


# ------------------------------------------------------------------ generators
def _generators(model: str) -> Tuple[TL3Element, TL3Element, TL3Element, TL3Element]:
    if model in ("A", "B"):
        return sigma1(), sigma2(), sigma1_inv(), sigma2_inv()
    if model == "scalar":
        one = TL3Element.from_basis("1")
        return one, one, one, one
    raise ValueError(f"unknown model {model!r}")


def _kappa(model: str, alpha: int = 1) -> TL3Element:
    if model == "A":
        return TL3Element.scalar(D_POLY ** 2)
    if model == "B":
        return TL3Element((ZERO, D_POLY, D_POLY, ZERO, ZERO))
    if model == "scalar":
        return TL3Element.scalar(LaurentPoly({0: alpha}))
    raise ValueError(f"unknown model {model!r}")


# ------------------------------------------------------------------ symbolic DP
def compute_lattice_symbolic(
    n_max: int, model: str = "A", alpha: int = 1
) -> Dict[str, Dict[int, LaurentPoly]]:
    """Exact 3D DP by layers (3-layer sliding window) over TL_3(d).

    Returns dict with keys:
        P[n] : layer trace Tr_M(sum_{i+j+k=n} W(i,j,k)), 0 <= n <= n_max
        Q[m] : markov_trace(W(m,m,m)), 0 <= 3m <= n_max
        Q1[m]: pi1(W(m,m,m))
        Q2[m]: tr(pi2(W(m,m,m)))
    """
    s1, s2, s1i, s2i = _generators(model)
    kappa = _kappa(model, alpha)
    zero_el = TL3Element((ZERO,) * 5)

    window: Dict[int, Dict[Tuple[int, int, int], TL3Element]] = {}
    P: Dict[int, LaurentPoly] = {}
    Q: Dict[int, LaurentPoly] = {}
    Q1: Dict[int, LaurentPoly] = {}
    Q2: Dict[int, LaurentPoly] = {}

    for n in range(n_max + 1):
        layer: Dict[Tuple[int, int, int], TL3Element] = {}
        if n == 0:
            layer[(0, 0, 0)] = TL3Element.from_basis("1")
        else:
            prev1 = window.get(n - 1, {})
            prev2 = window.get(n - 2, {})
            prev3 = window.get(n - 3, {})
            for i in range(n + 1):
                for j in range(n - i + 1):
                    k = n - i - j
                    val = zero_el
                    if i > 0:
                        val = val + s1 * prev1[(i - 1, j, k)]
                    if j > 0:
                        val = val + s2 * prev1[(i, j - 1, k)]
                    if k > 0:
                        val = val + prev1[(i, j, k - 1)]
                    if n >= 3 and i > 0 and j > 0 and k > 0:
                        val = val - kappa * prev3[(i - 1, j - 1, k - 1)]
                    layer[(i, j, k)] = val
        window[n] = layer
        if (n - 4) in window:
            del window[n - 4]

        acc = zero_el
        for v in layer.values():
            acc = acc + v
        if model == "scalar":
            # scalar mode: W values are scalar multiples of 1; P_n is the plain
            # layer sum (no Markov trace, which would multiply by Tr(1) = d^3).
            P[n] = acc.coeffs[0]
        else:
            P[n] = markov_trace(acc)
        if n % 3 == 0:
            m = n // 3
            w = layer[(m, m, m)]
            Q[m] = markov_trace(w)
            Q1[m] = pi1(w)
            m2 = pi2(w)
            Q2[m] = m2[0] + m2[3]

    return {"P": P, "Q": Q, "Q1": Q1, "Q2": Q2}


# ------------------------------------------------------------------ decoupled layer trace
def _cubic_recurrence(c1: LaurentPoly, k: LaurentPoly, n_max: int) -> Dict[int, LaurentPoly]:
    """S_n = c1*S_{n-1} - k*S_{n-3}, S_0=1, S_1=c1, S_2=c1^2."""
    S: Dict[int, LaurentPoly] = {0: ONE}
    for n in range(1, n_max + 1):
        if n == 1:
            S[n] = c1 * S[0]
        elif n == 2:
            S[n] = c1 * S[1]
        else:
            S[n] = c1 * S[n - 1] - k * S[n - 3]
    return S


def compute_layer_trace_decoupled_symbolic(n_max: int, model: str = "A") -> Dict[int, LaurentPoly]:
    """P_n(A) via the 3 decoupled cubic 1D recurrences (pi1, pi2+, pi2-).

    P_n = d(d^2-2) S_n^{(1)} + d(S_n^{(2,+)} + S_n^{(2,-)}) where
        S_n^{(1)} = (2A+1) S_{n-1}^{(1)} - k_1 S_{n-3}^{(1)},
        S_n^{(2,±)} = (1+A±A^{-1}-A^{-3}) S_{n-1}^{(2,±)} - k_± S_{n-3}^{(2,±)},
    with k_1^{(A)} = d^2, k_1^{(B)} = 0, k_±^{(A)} = d^2, k_±^{(B)} = d(d±1).
    """
    c1_pi1 = A_VAR + A_VAR + ONE  # 2A + 1
    c1_pi2p = ONE + A_VAR + A_INV - A_INV ** 3  # 1 + A + A^-1 - A^-3 (branch +)
    c1_pi2m = ONE + A_VAR - A_INV - A_INV ** 3  # 1 + A - A^-1 - A^-3 (branch -)
    dpoly = D_POLY  # d = -(A^2 + A^-2)

    if model == "A":
        k1 = dpoly ** 2
        k_p = dpoly ** 2
        k_m = dpoly ** 2
    elif model == "B":
        k1 = ZERO
        k_p = dpoly * (dpoly + ONE)
        k_m = dpoly * (dpoly - ONE)
    else:
        raise ValueError(model)

    S1 = _cubic_recurrence(c1_pi1, k1, n_max)
    S2p = _cubic_recurrence(c1_pi2p, k_p, n_max)
    S2m = _cubic_recurrence(c1_pi2m, k_m, n_max)

    total: Dict[int, LaurentPoly] = {}
    for n in range(n_max + 1):
        total[n] = (D_POLY * (D_POLY ** 2 - LaurentPoly({0: 2}))) * S1[n] + D_POLY * (S2p[n] + S2m[n])
    return total


# ------------------------------------------------------------------ numeric sectors
def compute_diagonal_numeric_sectors(
    m_max: int, t: complex, model: str = "A"
) -> Dict[str, List[complex]]:
    """Numeric diagonal sequences Q1(m), Q2(m), Q(m) up to m_max at fixed t.

    Exact 3D DP in complex128 on the gauge variables X = A x, Y = A y, Z = z
    (coefficients depend only on t = A^2):
      pi1:  w1(i,j,k) = w1(i-1,j,k) + w1(i,j-1,k) + w1(i,j,k-1) - kappa1 w1(i-1,j-1,k-1),
            kappa1^(A) = alpha_eff(t) = (t+t^-1)^2/t, kappa1^(B) = 0,
            Q1(m) = t^m * w1(m,m,m).
      pi2:  W2(i,j,k) = M1 W2(i-1,j,k) + M2 W2(i,j-1,k) + W2(i,j,k-1) - K2 W2(i-1,j-1,k-1),
            M1 = [[-t^-2, t^-1],[0,1]], M2 = [[1,0],[t^-1,-t^-2]],
            K2^(A) = (d^2/t) I, K2^(B) = (d/t) [[d,1],[1,d]], d = -t-t^-1,
            Q2(m) = t^m * tr(W2(m,m,m)).
    Layer-by-layer over n = 0..3*m_max with exact cube clipping 0<=i,j,k<=m_max.
    """
    A = cmath.sqrt(t)
    Ai = 1.0 / A
    d = -(t + 1.0 / t)
    alpha_eff = (t + 1.0 / t) ** 2 / t

    # pi1 scalar recurrence coefficients
    if model == "A":
        kappa1 = alpha_eff
    elif model == "B":
        kappa1 = complex(0, 0)
    else:
        raise ValueError(model)

    # pi2 matrix coefficients (gauge X = A x, Y = A y, Z = z)
    M1 = np.array([[-t ** -2, t ** -1], [complex(0, 0), complex(1, 0)]], dtype=complex)
    M2 = np.array([[complex(1, 0), complex(0, 0)], [t ** -1, -t ** -2]], dtype=complex)
    if model == "A":
        K2 = (d * d / t) * np.eye(2, dtype=complex)
    elif model == "B":
        K2 = (d / t) * np.array([[d, complex(1, 0)], [complex(1, 0), d]], dtype=complex)
    else:
        raise ValueError(model)

    # 3D DP over the cube 0 <= i,j,k <= m_max, layer by layer n = i+j+k.
    # w1[i,j,k] scalar, W2[i,j,k] 2x2 matrix.
    # Safe per-layer rescaling (ORDER_005): when the layer max-norm exceeds 1e50,
    # divide the whole layer by that norm and accumulate log(scale) so that
    # log|Q_m| stays exact for all 0 <= m <= m_max without complex128 overflow.
    w1 = np.zeros((m_max + 1, m_max + 1, m_max + 1), dtype=complex)
    W2 = np.zeros((m_max + 1, m_max + 1, m_max + 1, 2, 2), dtype=complex)
    w1[0, 0, 0] = complex(1, 0)
    W2[0, 0, 0] = np.eye(2, dtype=complex)

    cum_log_scale = 0.0  # accumulated log of per-layer rescalings
    # cumulative log-scale sampled at each diagonal m (n = 3m): rescales happen at
    # arbitrary layer n, so we record the running cum_log_scale every 3 layers.
    log_scale_at_m: List[float] = [0.0] * (m_max + 1)

    for n in range(1, 3 * m_max + 1):
        for i in range(min(n, m_max) + 1):
            for j in range(min(n - i, m_max) + 1):
                k = n - i - j
                if k < 0 or k > m_max:
                    continue
                val1 = complex(0, 0)
                val2 = np.zeros((2, 2), dtype=complex)
                if i > 0:
                    val1 += w1[i - 1, j, k]
                    val2 += M1 @ W2[i - 1, j, k]
                if j > 0:
                    val1 += w1[i, j - 1, k]
                    val2 += M2 @ W2[i, j - 1, k]
                if k > 0:
                    val1 += w1[i, j, k - 1]
                    val2 += W2[i, j, k - 1]
                if n >= 3 and i > 0 and j > 0 and k > 0:
                    val1 -= kappa1 * w1[i - 1, j - 1, k - 1]
                    val2 -= K2 @ W2[i - 1, j - 1, k - 1]
                w1[i, j, k] = val1
                W2[i, j, k] = val2

        # per-layer rescale to avoid overflow at large m_max (e.g. 46).
        # Rescale the WHOLE array by its max-norm whenever it exceeds 1e50. Every entry
        # (including all diagonals) is divided by the same cumulative product, so
        # log|Q_m| = m log|t| + log|rescaled diagonal| + cum_log_scale stays exact and
        # smooth: the diagonal's reduction exactly cancels the accumulated log-scale.
        norm_n = max(float(np.max(np.abs(w1))), float(np.max(np.abs(W2))))
        if norm_n > 1e50:
            w1 /= norm_n
            W2 /= norm_n
            cum_log_scale += math.log(norm_n)

    # log|t^m| accumulated exactly
    log_t_abs = float(np.log(abs(t)))

    Q1s: List[complex] = []
    Q2s: List[complex] = []
    log_abs_Q1: List[float] = []
    log_abs_Q2: List[float] = []
    for m in range(m_max + 1):
        Q1s.append((t ** m) * w1[m, m, m])
        Q2s.append((t ** m) * (W2[m, m, m, 0, 0] + W2[m, m, m, 1, 1]))
        # exact log|Q_m| = m*log|t| + log|rescaled diagonal| + total cum_log_scale
        log_abs_Q1.append(m * log_t_abs + float(np.log(abs(w1[m, m, m]))) + cum_log_scale)
        log_abs_Q2.append(m * log_t_abs + float(np.log(abs(W2[m, m, m, 0, 0] + W2[m, m, m, 1, 1]))) + cum_log_scale)

    Qs = [d * (d * d - 2) * Q1s[m] + d * Q2s[m] for m in range(m_max + 1)]
    return {"Q1": Q1s, "Q2": Q2s, "Q": Qs,
            "log_abs_Q1": log_abs_Q1, "log_abs_Q2": log_abs_Q2}
