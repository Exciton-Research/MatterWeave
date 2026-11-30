# Chunk dipole validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_dipoles \
  --lmp /path/to/lmp --out benchmarks/results/chunk-dipoles
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/chunk-dipoles.md).

[results.json](results.json) retains 673 matched controls and 1346 static
source frames, three separate audits, 55 independent checks and twelve
exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 6.162e-15. The largest 100-digit/closed-equation
absolute error is 4.441e-16. Raw decks, data, screens and native/source
results remain available.

Each control compares net chunk charge, all three moment components,
magnitude and the matching whole-group dipole. Labels include zero,
gaps, empty selected chunks and split TIP4P waters. Both atomic correction
centers, groups, four finite representations, laboratory/body moments,
orthogonal/tilted/unwrapped coordinates and two dimensions are covered.
Source static body controls receive current laboratory moments explicitly;
they do not validate agreement of rotational trajectories.

The matched dimensional-mass case preserves moment (-1,0,0) with masses
1e-300 and 1e300, light-owner x=1e300 and heavy-owner charge 1e300.
Its elongated box keeps source processor-grid arithmetic finite; a cubic
box of side 2e300 cannot initialize that source grid. This unrelated box
limit is excluded from moment errors.

Source audits preserve magnitude underflow and overflow from component
squaring at scales 1e-200 and 1e200. A charged geometric-center chunk
translated by 2**45 has a source component error 0.00260417; native agrees
with the stored-coordinate 100-digit moment within 5.56e-17. Nonfinite
source JSON values are strings; raw screens are unchanged.

Independent checks use 100-digit per-chunk moments, explicitly calculated
TIP4P charge sites with hydrogens outside selected chunks/groups, and closed
neutral charge separations with reciprocal charge/length scales. Twelve
point/sphere/body NVE/NVT/NPT/Langevin continuations reproduce centers,
charges, vectors, magnitudes, selected IDs and rotating body moments exactly.
