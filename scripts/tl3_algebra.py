# -*- coding: utf-8 -*-
"""
tl3_algebra.py — Exact Temperley-Lieb TL_3(d) / braid B_3 algebra for OP-2026-08.

Base B = {1, e1, e2, e1e2, e2e1} over Z[A, A^-1] with d = -A^2 - A^-2:
    e1^2 = d e1,  e2^2 = d e2,  e1 e2 e1 = e1,  e2 e1 e2 = e2.
Kauffman representation of B_3:  rho(sigma_j) = A*1 + A^-1*e_j.
Markov trace: Tr(1) = d^3, Tr(e_j) = d^2, Tr(e1e2) = Tr(e2e1) = d.
Irreducible modules (d^2 != 1): pi1 (dim 1) and pi2 (dim 2, reduced Burau):
    E1 = [[d,1],[0,0]], E2 = [[0,0],[1,d]],
    M1 = [[-A^-3, A^-1],[0, A]], M2 = [[A, 0],[A^-1, -A^-3]].
Exact trace identity: Tr_M(x) = d(d^2-2) pi1(x) + d tr(pi2(x)).
"""
from __future__ import annotations

from typing import Tuple

from laurent_poly import (
    A_INV,
    A_VAR,
    D_POLY,
    ONE,
    ZERO,
    LaurentPoly,
)

BASIS: Tuple[str, ...] = ("1", "e1", "e2", "e1e2", "e2e1")

# Exact basis product table: _PROD[right][left] = (target_index, multiplier).
# Derived from e1^2 = d e1, e2^2 = d e2, e1 e2 e1 = e1, e2 e1 e2 = e2.
_PROD = (
    # right = 1:  l * 1 = l
    ((0, None), (1, None), (2, None), (3, None), (4, None)),
    # right = e1: 1*e1=e1, e1*e1=d e1, e2*e1=e2e1, e1e2*e1=e1, e2e1*e1=d e2e1
    ((1, None), (1, D_POLY), (4, None), (1, None), (4, D_POLY)),
    # right = e2: 1*e2=e2, e1*e2=e1e2, e2*e2=d e2, e1e2*e2=d e1e2, e2e1*e2=e2
    ((2, None), (3, None), (2, D_POLY), (3, D_POLY), (2, None)),
    # right = e1e2: 1*e1e2=e1e2, e1*e1e2=d e1e2, e2*e1e2=e2, e1e2*e1e2=e1e2, e2e1*e1e2=d e2
    ((3, None), (3, D_POLY), (2, None), (3, None), (2, D_POLY)),
    # right = e2e1: 1*e2e1=e2e1, e1*e2e1=e1, e2*e2e1=d e2e1, e1e2*e2e1=d e1, e2e1*e2e1=e2e1
    ((4, None), (1, None), (4, D_POLY), (1, D_POLY), (4, None)),
)


class TL3Element:
    """Element of TL_3(d) as a 5-tuple of LaurentPolys over the basis B."""

    __slots__ = ("coeffs",)

    def __init__(self, coeffs: Tuple[LaurentPoly, ...]):
        assert len(coeffs) == 5
        self.coeffs = tuple(coeffs)

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_basis(cls, name: str) -> "TL3Element":
        idx = BASIS.index(name)
        return cls(tuple(ONE if i == idx else ZERO for i in range(5)))

    @classmethod
    def scalar(cls, p: LaurentPoly) -> "TL3Element":
        return cls((p, ZERO, ZERO, ZERO, ZERO))

    # ------------------------------------------------------------- arithmetic
    def __add__(self, other: "TL3Element") -> "TL3Element":
        return TL3Element(tuple(a + b for a, b in zip(self.coeffs, other.coeffs)))

    def __sub__(self, other: "TL3Element") -> "TL3Element":
        return TL3Element(tuple(a - b for a, b in zip(self.coeffs, other.coeffs)))

    def __neg__(self) -> "TL3Element":
        return TL3Element(tuple(-c for c in self.coeffs))

    def __eq__(self, other) -> bool:
        if isinstance(other, TL3Element):
            return self.coeffs == other.coeffs
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.coeffs)

    def __mul__(self, other: "TL3Element") -> "TL3Element":
        c = self.coeffs
        o = other.coeffs
        out = [ZERO] * 5
        for r in range(5):
            oc = o[r]
            if oc.is_zero():
                continue
            for l in range(5):
                cc = c[l]
                if cc.is_zero():
                    continue
                tgt, mult = _PROD[r][l]
                term = oc * cc if mult is None else oc * cc * mult
                out[tgt] = out[tgt] + term
        return TL3Element(tuple(out))

    def __pow__(self, k: int) -> "TL3Element":
        result = TL3Element.from_basis("1")
        base = self
        while k:
            if k & 1:
                result = result * base
            base = base * base
            k >>= 1
        return result

    # ------------------------------------------------------------- helpers
    def eval_complex(self, A: complex):
        return [c.eval_complex(A) for c in self.coeffs]


# ------------------------------------------------------------------ generators
def _sigma(A: LaurentPoly, which: int) -> TL3Element:
    return TL3Element.scalar(A) + TL3Element(
        (ZERO, A_INV if which == 1 else ZERO, A_INV if which == 2 else ZERO, ZERO, ZERO)
    )


def sigma1(A: LaurentPoly = A_VAR) -> TL3Element:
    return _sigma(A, 1)


def sigma2(A: LaurentPoly = A_VAR) -> TL3Element:
    return _sigma(A, 2)


def sigma1_inv(A: LaurentPoly = A_VAR) -> TL3Element:
    # (A + A^-1 e1)^-1 = A^-1 + A e1  (exact in TL_3(d))
    return TL3Element.scalar(A_INV) + TL3Element((ZERO, A_VAR, ZERO, ZERO, ZERO))


def sigma2_inv(A: LaurentPoly = A_VAR) -> TL3Element:
    # (A + A^-1 e2)^-1 = A^-1 + A e2  (exact in TL_3(d))
    return TL3Element.scalar(A_INV) + TL3Element((ZERO, ZERO, A_VAR, ZERO, ZERO))


# ------------------------------------------------------------------ Markov trace
_TR = (D_POLY ** 3, D_POLY ** 2, D_POLY ** 2, D_POLY, D_POLY)


def markov_trace(x: TL3Element) -> LaurentPoly:
    """Tr_M(x) = sum_i Tr(basis_i) * coeff_i(x)."""
    acc = ZERO
    for c, tr in zip(x.coeffs, _TR):
        acc = acc + c * tr
    return acc


# ------------------------------------------------------------------ pi2 module
def pi2_matrices(A: LaurentPoly = A_VAR) -> Tuple[Tuple[LaurentPoly, ...], ...]:
    """Return (E1, E2, M1, M2) as 2x2 tuples of LaurentPolys (row-major)."""
    E1 = (D_POLY, ONE, ZERO, ZERO)
    E2 = (ZERO, ZERO, ONE, D_POLY)
    M1 = (-A_INV ** 3, A_INV, ZERO, A)
    M2 = (A, ZERO, A_INV, -A_INV ** 3)
    return E1, E2, M1, M2


def _mat_mul(X, Y):
    return (
        X[0] * Y[0] + X[1] * Y[2],
        X[0] * Y[1] + X[1] * Y[3],
        X[2] * Y[0] + X[3] * Y[2],
        X[2] * Y[1] + X[3] * Y[3],
    )


def pi2(x: TL3Element, A: LaurentPoly = A_VAR) -> Tuple[LaurentPoly, ...]:
    """Apply the 2D cellular module to x, returning the 2x2 matrix as 4-tuple.

    pi2 is linear: pi2(sum_i c_i b_i) = sum_i c_i pi2(b_i).
    """
    E1, E2, M1, M2 = pi2_matrices(A)
    acc = (ZERO, ZERO, ZERO, ZERO)
    for name, c in zip(BASIS, x.coeffs):
        if c.is_zero():
            continue
        if name == "1":
            m = (c, ZERO, ZERO, c)
        elif name == "e1":
            m = (c * E1[0], c * E1[1], c * E1[2], c * E1[3])
        elif name == "e2":
            m = (c * E2[0], c * E2[1], c * E2[2], c * E2[3])
        elif name == "e1e2":
            m = tuple(c * x for x in _mat_mul(E1, E2))
        else:  # e2e1
            m = tuple(c * x for x in _mat_mul(E2, E1))
        acc = tuple(a + b for a, b in zip(acc, m))
    return acc


def pi1(x: TL3Element, A: LaurentPoly = A_VAR) -> LaurentPoly:
    """1D control module: pi1(1) = 1, pi1(e_j) = 0, pi1(sigma_j) = A.

    Since sigma_j = A*1 + A^-1*e_j and pi1(e_j) = 0, pi1(sigma_j) = A.
    Thus pi1(x) is just the coefficient of the identity basis element.
    """
    return x.coeffs[0]


def markov_trace_from_modules(x: TL3Element, A: LaurentPoly = A_VAR) -> LaurentPoly:
    """Tr_M(x) = d(d^2-2) pi1(x) + d tr(pi2(x)) (exact identity for all d)."""
    m = pi2(x, A)
    tr2 = m[0] + m[3]
    return (D_POLY * (D_POLY ** 2 - LaurentPoly({0: 2}))) * pi1(x, A) + D_POLY * tr2
