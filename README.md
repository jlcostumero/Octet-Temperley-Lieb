# Non-Commutative B_3 / TL_3(d) Lifts, Diagonal Asymptotics, and Spectral Transitions on the 3D Octet Truss

**Study:** OP-2026-08 · **Version:** 1.0.0 · **License:** CC-BY-4.0 (text/data/figures), MIT (code)
**Author:** José Luis Costumero Burgos · **ORCID:** [0009-0009-6913-6954](https://orcid.org/0009-0009-6913-6954)
**Repository:** https://github.com/jlcostumero/Octet-Temperley-Lieb
**Derived from:** OP-2026-01, DOI [10.5281/zenodo.25465861](https://doi.org/10.5281/zenodo.25465861)

## Summary

This package accompanies the working paper *"Non-Commutative B_3 / TL_3(d) Lifts, Diagonal Asymptotics,
and Spectral Transitions on the 3D Octet Truss"*. It lifts the scalar Octet Truss 3D recurrence
(OP-2026-01, threshold $\alpha_c = 4$) to the non-commutative Temperley–Lieb algebra $TL_3(d)$ with
$d = -A^2 - A^{-2} = -t - t^{-1}$, $t = A^2$, via the Kauffman representation of the braid group $B_3$.
The 1D sector ($\pi_1$) acts as a inherited control; the genuine non-commutativity lives in the central
diagonal of the 2D sector ($\pi_2$), $Q_m^{(2)}(t) = \operatorname{tr}(\pi_2(\mathbf{W}(m,m,m)))$.

## Main theorems

1. **Model A (central scalar void, $\kappa_A = d^2\mathbf{1}$).** A three-phase dominance-relay map in the
   complex $t$-plane ($\text{sym}_+$, $\text{sym}_-$, non-symmetric $X\neq Y$) with a sharp **cusp at
   $t = -1$** ($d = +2$, $\mu = 16$, derivative jump $\Delta\mu'(-1) = 64$). The three cubic branches
   collapse onto the relay locus.
2. **Model B (purely ideal non-scalar void, $\kappa_B = d(e_1+e_2)$).** The non-symmetric ideal coupling
   produces an **irreducible quintic** $P_5(t,Z) = 0$ whose contributing root dominates the entire positive
   real axis, tracking the Richardson-extrapolated diagonal rate $\hat{\mu}_2^{(B)}$ to $0.06\%$ at $t=1$,
   $0.004\%$ at $t=2$, and $0.20\%$ at $t=\tau^2$.

## Contents

- `paper_op2026_08.pdf`, `paper_op2026_08.tex`, `references.bib` — manuscript and bibliography.
- `metrics_macros.tex`, `summary_metrics.json` — machine-generated metrics and LaTeX macros.
- `fig1..fig4.pdf` — figures (Model A relays/cusp/phase map, Model B irreducible ACSV, complex zeros).
- `tables/*.tex` — exact integer sequences and ACSV benchmark tables.
- `data/` — JSON/CSV outputs (`salidas/` remapped to `data/`).
- `scripts/`, `tests/`, `audit/independent_recheck.py` — reproduction code.
- `core/recurrence_engine.py`, `core/oeis_checker.py` — shared nucleus (read-only).
- `manifest.json` — SHA-256 integrity manifest.

## Reproduction

```bash
# Exact integer arithmetic and ACSV sweeps (~1.2 s for m=7)
python scripts/t020_acsv_full.py

# Figures, tables, macros, summary metrics
python scripts/t020_generate_figures_and_tables.py

# Independent re-check (no shared code path)
python audit/independent_recheck.py

# Unit tests
pytest tests/

# Compile the manuscript
SOURCE_DATE_EPOCH=0 tectonic paper_op2026_08.tex
```

All computations use exact integer arithmetic (`int`, `fractions.Fraction`); no `float64` inside the
exact engine. Machine-precision sweeps are declared explicitly in `summary_metrics.json`.

## Citation

```bibtex
@misc{costumero_burgos_2026_octet_tl3,
  author    = {Costumero Burgos, Jos\'e Luis},
  title     = {Non-Commutative B\_3 / TL\_3(d) Lifts, Diagonal Asymptotics, and Spectral Transitions on the 3D Octet Truss},
  year      = {2026},
  version   = {1.0.0},
  url       = {https://github.com/jlcostumero/Octet-Temperley-Lieb}
}
```

## License

See `LICENSE`. Text, data, and figures are CC-BY-4.0; code is MIT.