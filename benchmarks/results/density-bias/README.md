# Collective density-mode bias validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [mode, cell and pressure conventions](../../../docs/density-bias.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.density_bias \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/density-bias
```

[results.json](results.json) records 653 unchanged-source controls and
13713 matched frames. The 648 main controls span 2/4/8 owners, three
wavevectors including zero, three signed stiffnesses, four signed/zero
targets, full/half groups and NVE/NVT/selected-axis NPT. Source inputs
enable bias energy and retain its omitted global virial. Real/imaginary
mode components and amplitude are compared at the final frame in addition
to energy, forces, positions, velocities, pressure and cell lengths.
Maximum force/energy errors are 4.897e-14/2.754e-14; final mode error is
7.930e-15. Cell lengths agree exactly.

Five additional controls cover primary-cell winding during NVE, NVT and
changing-cell NPT, and explicit Cartesian wavevectors in two tilted-cell
trajectories. Winding inputs force source neighbor rebuild/remapping every
step. The earlier default-rebuild-schedule mismatch remains under
before-winding-remap-schedule and is excluded from matched totals. A fixed
wavevector can become noncommensurate during cell changes, so the source
remap schedule affects its field. Native wrapped coordinates remap at
every density evaluation. The initial frame-diagnostic and protocol-mode
setup failures are also retained separately.

Sixty independent two-particle checks use rho=sqrt(2)*cos(theta/2) on its
positive branch, its analytic energy and derivative. The largest independent
error is 2.665e-15. Tests additionally
check all nine affine work components, arbitrary force gradients, signed
stiffness, permutation invariance, finite dimensional cancellation,
tilted reciprocal capture, minimization and second-order NVE energy drift.

Two snapshot-only zero-mode audits retain actual source nonfinite forces
at exact cancellation. Native gives the smooth zero-target limit and
rejects the nonzero-target amplitude cusp. Their source data use a
nonperiodic box centered at zero and k=(1,0,0); no wrapping or external
coordinate modification is needed. These audits do not increase matched
frame totals.

All 662 continuations are exact: the 653 source-matched paths, eight extra
point/sphere NVE/NVT/Langevin/NPT paths and a deleted-input NVE/NPT protocol.
The 18-frame protocol embeds the captured Cartesian wavevector and retains
forces, mode energy, positions, pressure and ensemble phase across the
stage transition. Source inputs, screens, dumps, native checkpoints and
summary records are retained. No parent LAMMPS source was modified.
