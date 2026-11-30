# CHARMM energy-switched soft-core LJ validation

Reproduce from the package root with NumPy installed:

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_charmm \
  --lmp build/reference-fep/lmp --out /tmp/softcore-charmm-results
```

The unchanged FEP/MOLECULE/KSPACE executable uses source revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
Its hash, Python/NumPy versions and all case results are in
[results.json](results.json); observed maxima are in [summary.json](summary.json).

There are 128 matched source controls and 1,592 frames: 64 orthogonal and
64 tilted cases, including explicit typed tables, molecular weights,
primitive images versus replicated supercells and six explicit CHARMM
1-4 trajectories. All six 1-4 trajectories retain identical initial energy
for activations zero, 0.3 and one. Pair activation does not soften those
separately configured dihedral interactions.

Ninety-six independent 120-digit controls check the switched energy,
radial force and activation derivative. Three additional 2,000-digit
controls cover tiny powers, enormous switch dimensions and a finite
switched product whose unswitched energy overflows. Three actual source
audits retain undefined overlap and extreme-range source results separately.
They are intentional differences, not matched precision controls.

Sixty-three native controls exercise points, spheres and bodies, deterministic
and stochastic baths, pressure options, protocol phases and all cutoff-mode
spellings. Checkpoints retain complete physical state. Individual directories
retain original source inputs, screen output, owners, native output and
model specifications. Source files and executables are unchanged.

Source and installed wheel each pass all 2,367 tests. The standard-library
run passes with 753 optional-dependency skips. Five older Morse checkpoints
and eleven historic checkpoints continue exactly. Point/body CLI output
preserves deleted-input continuation and exact source/installed bytes per
backend. All 306 package modules match source, wheel and installation.
Artifact hashes and final checks are in [validation.json](validation.json).
