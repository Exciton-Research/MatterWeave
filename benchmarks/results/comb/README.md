# Second-generation COMB source controls

Reproduce from the package root with NumPy and serial LAMMPS including
MANYBODY, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/comb.py --lmp /path/to/lmp \
  --potential benchmarks/results/comb/ffield.comb --out /tmp/mw-comb
```

The unchanged published `ffield.comb` SHA256 is
`45c08614b7b2f54ea1ac04209402d120e487b55910656ff17ad464b540f97d8b`.
The archive retains 30 baseline source inputs/dumps, three matched source
trajectories (33 frames), source charge-fix diagnostics, 1,116 corrected
source energy probes, 268 energy-only charge-search samples and 18 exact
continuation checkpoints. Probe JSON files retain individual energies;
the driver regenerates their source inputs and dumps. All models run
inside the package; LAMMPS is an external validation executable.

Maximum raw source energy/force/work differences are
`1.61e-3` / `6.70` / `13.72`. Independent accounting for the source's
electrostatic lookup convention reduces energy differences to `4.41e-13`.
Four-point derivatives of corrected unchanged source energies agree with
native analytic Cartesian forces and affine work within
`2.30e-8` / `2.26e-8`. Raw source forces remain in the record because
several source oxide, coordination and electrostatic terms do not
differentiate the reported source energy.

Four symmetric oxide energy-only minima agree with native charges within
`3.30e-8` and energies within `1.83e-12`. Source `qeq/comb` charges are
reported separately; the Ti/O example differs by `0.0411` in charge and
has a native charge-gradient residual of `0.427`. The native solve
minimizes the complete energy instead. A synthetic quartic reference
with a known analytic minimum is also checked by unit tests.

Matched neutral source trajectories have exactly equal positions and
velocities here; maximum force difference is `4.17e-15`. Metal-unit
inertial masses and pressures are converted explicitly. Five native
energy refinements have ratios `3.99093` through `4.01137` when halving
dt. NVE/NVT/NPT and source-trajectory checkpoints retain exactly equal
continued positions, velocities, forces, charges, cell and thermodynamics.

[Equations, source conventions and branch limitations](../../../docs/comb.md)
