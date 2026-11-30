# SNAP validation archive

Reproduce with NumPy and a serial LAMMPS executable containing ML-SNAP:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.snap \
  --lmp /path/to/lmp --out benchmarks/results/snap
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [model conventions](../../../docs/snap.md).

[results.json](results.json) records 167 matched controls, 455 source
frames, 56 independent checks, six separate source audits and 84 exact
continuations. Static controls have one frame. Moving source cases have
nine frames, including NVE/NVT/NPT and skew primitive cells. Forty-eight
additional native continuations cover point, sphere and body systems in
four baths, using the original chemical coefficient representations.

Maximum matched synthetic errors: energy 2.00e-15, force 3.22e-15,
pressure 1.22e-17, positions 3.56e-15 and cell 4.45e-16.
Published silicon linear/quadratic and tantalum components have energy,
force and virial errors below 5.0e-14. Published hashes identify the
original files; non-ASCII characters in archived comments are escaped
without changing numeric inputs. NVE timestep halving gives energy-drift
ratios from 3.99997 to 4.00010.

Matched chemical controls explicitly average equivalent redundant
coefficient permutations. The original representation is retained in an
audit: its source forces differ by 0.0193 despite unchanged energy.
An independent j=0 source adjoint predicts these forces to 2.09e-17;
the equivalent representation agrees with native forces to 2.09e-17.
Other audits retain radial sign-fold, near-core pruning, cutoff-tail and
zero radial-map differences. Nonfinite source dumps remain unchanged;
summary thermo JSON expresses nonfinite values as strings.

Independent controls include 100-digit chemical density products and
closed two-site angular polynomials. Full tests also check the coupling
algebra, analytic Cartesian and all affine derivatives, rotations, extreme
unit changes, primitive/supercell identity and embedded-file continuation.
