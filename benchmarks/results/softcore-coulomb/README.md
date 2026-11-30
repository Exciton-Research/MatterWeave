# Soft-core Coulomb validation

Reproduce with NumPy and the unchanged FEP reference executable:

```sh
python3 -m benchmarks.softcore_coulomb --lmp build/reference-fep/lmp \
  --out /tmp/softcore-coulomb-reproduction
```

[results.json](results.json) retains the source revision and executable hash;
[reference-build.json](reference-build.json) records build and source hashes.
The 252 matched source controls produce 3,132 actual frames. Every family
contains orthogonal and tilted cells, totaling 126 controls of each kind.
Controls cover uniform/typed activation, real exponents, zero/nonzero
softness, two timesteps, two dielectrics, separate molecular Coulomb/LJ
weights, combined soft-core interactions and primitive images versus
3-by-3-by-3 source supercells. Inputs, screens, dumps, resolved native
models and full physical observations are retained.

Maximum differences are 8.89e-16 in positions, 1.39e-17 in velocities,
1.25e-16 in forces, 2.78e-16 in energy and 4.29e-18 in pressure components.
Ninety-six independent 120-digit charged energy/force/activation-derivative
controls and two 2,000-digit dimensional-range controls agree after double
rounding. Unit tests also check every Cartesian force component and all
nine affine cell derivatives, charge-specific image exclusions, weighted
cutoff shifts, input precision and bounded neighbor observation.

Four actual source audits separately demonstrate zero-activation overlap,
underflow/overflow in the denominator cube, and an unsoftened zero-charge
overlap. Native follows its analytic finite kernel and inactive-pair limit.
These audits are separate from agreement gates; source files and all
reference executables are unchanged.

Eighty-one charged geometry/bath/protocol controls include point, sphere and
oriented bodies; NVE, NVT, NPT and Langevin dynamics; every cutoff mode; and
optional pressure sampling. Together with dynamic source controls they
provide 348 exact full physical checkpoint continuations. All kinetic and
rotational energies, charges, forces, orientations, pressure, bath and
protocol phases are compared; protocol input paths are unavailable.

Source and installed wheel each pass all 2,302 tests. The standard-library
run passes with 739 optional-dependency skips. Five older soft-core LJ
checkpoints preserve every compared field byte-for-byte; eleven historic
checkpoints continue exactly. Charged point/body CLI outputs match per
backend and retain exact deleted-input continuation and current geometry.
All 295 Python modules match source, wheel and installation. Artifact hashes
and checks are recorded in [validation.json](validation.json).
