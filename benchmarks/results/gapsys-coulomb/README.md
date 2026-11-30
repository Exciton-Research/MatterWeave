# Charge-dependent Gapsys Coulomb validation

Reproduce with NumPy and the unchanged FEP reference executable:

```sh
python3 -m benchmarks.gapsys_coulomb --lmp build/reference-fep/lmp \
  --out /tmp/gapsys-coulomb-reproduction
```

[results.json](results.json) records the source revision and executable hash;
[reference-build.json](reference-build.json) records manual/source hashes.
The 188 matched source controls contain 2,300 actual trajectory frames.
They cover uniform/typed activation, two radius/charge scales, two timesteps,
two dielectrics, separate molecular Coulomb/LJ weights, combined soft-core
interactions, and primitive images versus source supercells. There are 94
orthogonal and 94 tilted controls, with both geometries in every family.
Source inputs, screens, dumps and native physical observations are retained.

Maximum differences are 8.89e-16 for positions, 1.39e-17 for velocities,
1.25e-16 for forces, 3.89e-16 for energy and 4.29e-18 for pressure components.
Ninety-six independent 120-digit energy/force/activation controls, three
2,000-digit range controls and a 2,000-digit activation-gap control verify
the analytic law. Unit tests check radial transition smoothness, Cartesian
forces, affine cell work, charged overlaps, molecular weights and bounds.

Three separate actual source audits demonstrate underflowing squared
distances, source forces beyond cutoff when the inner radius reaches the
neighbor skin, and zero-charge overlap. Native enforces cutoff and its
documented inactive-charge limit. Audits do not enter the agreement gates.
Source files and reference executables are unchanged.

Eighty-one charged geometry/bath/protocol controls include point, sphere and
oriented bodies; NVE, NVT, NPT and Langevin dynamics; every cutoff mode; and
optional pressure. Together with dynamic source controls they provide 284
exact complete physical continuations. All kinetic/rotational energies,
charges, forces, orientations, pressure, bath and protocol phases are
compared, with original protocol paths unavailable during continuation.

Source and installed wheel each pass all 2,314 tests. The standard-library
run passes with 743 optional-dependency skips. Five older class-2 checkpoints
preserve every compared field byte-for-byte; eleven historic checkpoints
continue exactly. Charged point/body CLI outputs match per backend and
retain exact deleted-input continuation and current YAML geometry. All 297
Python modules match source, wheel and installation. Artifact hashes and
final checks are recorded in [validation.json](validation.json).
