# Pair entropy validation archive

Reproduce with NumPy and serial LAMMPS containing EXTRA-COMPUTE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.pair_entropy \
  --lmp /path/to/lmp --out benchmarks/results/pair-entropy
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and numerical conventions](../../../docs/pair-entropy.md).

[results.json](results.json) retains 61 matched controls, 122 static
source frames, 34 independent checks, three separate audits and twelve
exact native continuations. Each static input runs one step without
integration to check repeated invocation. Raw data, source decks, screen
output, dumps, native raw/averaged values and density metadata are retained.

Controls cover global/local densities, center groups, neighbor averaging,
kernel widths, radial cutoffs, explicit source neighbor skins, empty shells
and primitive/supercell FCC, BCC and HCP environments. Local source density
uses the explicitly recorded force cutoff plus skin. Independent 80-digit
quadrature builds g(r) directly; a closed empty-shell sum gives timestep-
independent second-order radial-grid refinement with error ratios four.
Length-unit checks include 1e-200, 1e-160 and 1e200 in skew periodic cells.

Two origin audits retain nonfinite source outputs where the zero-bin
Gaussian contribution is nonzero, alongside finite native values from
omitting the singular origin sample. A separate HCP audit records a
0.001762 difference when coordinate roundoff moves neighbors across a
truncated kernel-window boundary. This window is shared with the source;
matched lattice controls use a width away from exact shell commensurability.

Continued native cases cover point, sphere and body states in NVE, NVT,
NPT and Langevin. Global/local and raw/averaged entropies, density metadata
and neighbor counts agree exactly after midpoint checkpoint continuation.
