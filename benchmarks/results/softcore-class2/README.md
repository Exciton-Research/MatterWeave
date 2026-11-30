# Soft-core class-2 9-6 validation

Reproduce with NumPy and the unchanged FEP executable:

```sh
python3 -m benchmarks.softcore_class2 --lmp build/reference-fep/lmp \
  --out /tmp/softcore-class2-reproduction
```

[results.json](results.json) records the source revision and executable hash;
[reference-build.json](reference-build.json) records manual/source hashes.
The 244 matched controls contain 3,028 actual source frames, including 122
orthogonal and 122 tilted configurations. They cover uniform/typed
activation, real exponents, zero/nonzero softness, zero/full interactions,
two timesteps, raw/shifted energy, separate molecular weights and primitive
image sums versus source supercells. Raw inputs, source outputs, native
observations and checkpoints are retained.

Maximum differences are 8.89e-16 for positions, 2.78e-17 for velocities,
5.83e-16 for forces, 1.95e-16 for energy and 3.91e-18 for pressure components.
Ninety-six independent 120-digit law/activation-derivative controls and six
2,000-digit range controls agree after rounding to doubles. The range
controls include near-zero energy, a subnormal nonzero force and a severely
cancelled activation derivative. Unit finite differences verify Cartesian
forces and affine work; full activation recovers the exact class-2 minimum.

Three actual source audits separately distinguish deactivated singular
cores, underflowing sigma powers and cancellation near zero energy. Native
uses its rationalized analytic law. Source files and reference executables
are unchanged. Audits do not enter ordinary agreement gates.

Sixty-three further geometry/bath/protocol controls exercise every cutoff
mode, finite particles, optional pressure and deleted-input stages. Together
with dynamic source controls they provide 322 exact complete physical
continuations, including all kinetic/rotational energies, forces, cell,
orientations, pressure, random and protocol phases.

Source and installed wheel each pass all 2,308 tests. The standard-library
run passes with 741 optional-dependency skips. Five old soft-core Coulomb
checkpoints preserve every compared field byte-for-byte; eleven historic
checkpoints continue exactly. Point/body CLI outputs match per backend and
retain exact deleted-input continuation and current YAML geometry. All 296
Python modules match source, wheel and installation. Artifact hashes and
final checks are recorded in [validation.json](validation.json).
