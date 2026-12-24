# -*- coding: utf-8 -*-
"""
laurent_poly.py — Exact Laurent polynomials over Z[A, A^-1] for OP-2026-08.

Immutable, hashable Laurent polynomials backed by ``dict[int, int]`` with
arbitrary-precision Python ``int`` coefficients (zero float64 / int64 anywhere).
"""
from __future__ import annotations

from typing import Dict, Iterator, Tuple


class LaurentPoly:
    """Immutable Laurent polynomial in A over Z, stored as {exponent: coeff}."""

    __slots__ = ("_d",)

    def __init__(self, d: Dict[int, int]):
        cleaned: Dict[int, int] = {}
        for k, v in d.items():
            k = int(k)
            v = int(v)
            if v != 0:
                cleaned[k] = cleaned.get(k, 0) + v
        self._d: Dict[int, int] = {k: v for k, v in cleaned.items() if v != 0}

    # ------------------------------------------------------------------ basic
    def to_dict(self) -> Dict[str, int]:
        """Return a copy as {str(exponent): int(coefficient)}."""
        return {str(k): int(v) for k, v in sorted(self._d.items())}

    def is_zero(self) -> bool:
        return not self._d

    def degree(self) -> int:
        return max(self._d) if self._d else 0

    def min_degree(self) -> int:
        return min(self._d) if self._d else 0

    def __eq__(self, other) -> bool:
        if isinstance(other, LaurentPoly):
            return self._d == other._d
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._d.items())))

    def __repr__(self) -> str:
        if not self._d:
            return "0"
        terms = []
        for k in sorted(self._d, reverse=True):
            c = self._d[k]
            if k == 0:
                terms.append(f"{c}")
            elif k == 1:
                terms.append(f"{c}*A" if c != 1 else "A")
            elif k == -1:
                terms.append(f"{c}*A^-1" if c != 1 else "A^-1")
            else:
                terms.append(f"{c}*A^{k}" if c != 1 else f"A^{k}")
        return " + ".join(terms)

    # ------------------------------------------------------------- arithmetic
    def __add__(self, other: "LaurentPoly") -> "LaurentPoly":
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        out = dict(self._d)
        for k, v in other._d.items():
            out[k] = out.get(k, 0) + v
        return LaurentPoly(out)

    def __sub__(self, other: "LaurentPoly") -> "LaurentPoly":
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        out = dict(self._d)
        for k, v in other._d.items():
            out[k] = out.get(k, 0) - v
        return LaurentPoly(out)

    def __neg__(self) -> "LaurentPoly":
        return LaurentPoly({k: -v for k, v in self._d.items()})

    def __mul__(self, other: "LaurentPoly") -> "LaurentPoly":
        if not isinstance(other, LaurentPoly):
            return NotImplemented
        out: Dict[int, int] = {}
        for k1, v1 in self._d.items():
            for k2, v2 in other._d.items():
                k = k1 + k2
                out[k] = out.get(k, 0) + v1 * v2
        return LaurentPoly(out)

    def __pow__(self, k: int) -> "LaurentPoly":
        if not isinstance(k, int) or k < 0:
            raise ValueError("exponent must be a non-negative int")
        result = ONE
        base = self
        while k:
            if k & 1:
                result = result * base
            base = base * base
            k >>= 1
        return result

    def __iter__(self) -> Iterator[Tuple[int, int]]:
        return iter(sorted(self._d.items()))

    # ------------------------------------------------------------- transforms
    def subst_neg_A(self) -> "LaurentPoly":
        """Substitute A -> -A (sign flips on odd exponents)."""
        return LaurentPoly({k: (v if k % 2 == 0 else -v) for k, v in self._d.items()})

    def as_t_poly(self) -> Dict[int, int]:
        """Return {m: coeff} in t = A^2; raises if any exponent is odd."""
        out: Dict[int, int] = {}
        for k, v in self._d.items():
            if k % 2 != 0:
                raise ValueError(f"exponent {k} is odd: not a polynomial in t = A^2")
            out[k // 2] = out.get(k // 2, 0) + v
        return out

    def eval_complex(self, A: complex) -> complex:
        """Evaluate at a complex A (numeric mode only; exact engine stays int)."""
        total = 0j
        for k, v in self._d.items():
            total += v * (A ** k)
        return total


# ------------------------------------------------------------------ constants
ZERO = LaurentPoly({})
ONE = LaurentPoly({0: 1})
A_VAR = LaurentPoly({1: 1})
A_INV = LaurentPoly({-1: 1})
D_POLY = LaurentPoly({2: -1, -2: -1})  # d = -A^2 - A^-2 = -(t + t^-1)
