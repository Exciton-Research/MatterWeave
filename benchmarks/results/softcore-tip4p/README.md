# Implicit soft-core TIP4P validation

Reproduce from the package root with NumPy installed:

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_tip4p \
  --lmp build/reference-fep/lmp --out /tmp/softcore-tip4p-results
```

The unchanged FEP/MOLECULE/KSPACE executable uses source revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Its hash, Python/NumPy versions,
all case results and original inputs are in [results.json](results.json).
Observed errors and counts are in [summary.json](summary.json).

There are 108 matched source controls and 972 frames, split equally between
orthogonal and tilted cells. They cover uniform/explicit typed activations,
zero/intermediate/full activation, both exponent choices, softened/unsoftened
cores, LJ energy shifts and 12 complete reciprocal PPPM/TIP4P controls.
The same explicit typed table determines LJ at nuclei and Coulomb at M sites;
water-hydrogen LJ epsilon is zero. Molecular exclusions subtract the bare
soft-core charge term. Source uses its polynomial erfc approximation while
native uses stable true screened kernels; raw differences are retained.
Mesh comparisons use source-compatible ik force differentiation.

Forty-eight independent site projections check randomly perturbed nuclear
coordinates, energies, projected forces and cell work across soft-core,
Gapsys and reciprocal kernels. Unit checks independently differentiate
nuclear coordinates and cell shape, and compare primitive images with a
27-cell supercell. Complete charge-only typed tables serialize and read in
both run-file forms; LJ-containing tables fail validation.

Thirty-five native controls exercise five kernel choices, flexible NVE,
NVT, NPT and Langevin, and fixed-cell rigid NVE, NVT and Langevin. Rigid NPT
is outside the existing RATTLE scope. All 143 saved physical continuations
compare exactly. Checkpoints preserve charges, projected forces, full cell
work, constraint impulses, baths and complete phase. Deleted-input protocol
continuation is checked separately.

Source and installed wheel each pass all 2,373 tests. The standard-library
run passes with 755 optional-dependency skips. Five older Morse checkpoints
and eleven historic checkpoints continue exactly. Point/body CLI output
preserves deleted-input continuation and exact source/installed bytes per
backend. All 306 package modules match source, wheel and installation.
Artifact hashes and final checks are in [validation.json](validation.json).
