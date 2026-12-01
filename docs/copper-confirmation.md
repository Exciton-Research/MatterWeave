# Copper temperature and volume confirmation

The frozen design in `paper/copper-confirmation-protocol.json` tests how much
the isothermal response of FCC copper changes with temperature at fixed volume,
and how much changes when the material expands. It uses the existing
`Cu_u3.eam` potential; this is a simulation study of that model.

Eight independent initial states at each temperature and cell size give 48
zero-pressure NPT parents: 108, 256 and 864 atoms at 300 and 600 K. Each parent
runs for 64 ps; the primary lattice average uses [16,64) ps. Six signed strain
branches per parent run for 48 ps, with [16,48) ps as the primary interval.
An additional strain amplitude is tested for one 108-atom parent per
temperature. Each 864-atom cold parent also supplies six 600-K strain branches
at its own cold mean volume. There are 396 trajectories per engine.

Initial Gaussian velocities have their center velocity subtracted once, without
speed rescaling. The thermal count is explicitly `3*N-3`. NVT uses Langevin
dynamics with zero net random force. Reported temperature, internal temperature,
full `3*N` temperature, momentum and center-of-mass kinetic fraction are retained
separately. Declaring `extra_dof=3` alone does not remove center momentum.

## Collection

Commit the runtime, protocol and collectors first. From the package root, with
NumPy installed and a local LAMMPS executable:

```sh
python -m benchmarks.copper_momentum --out build/copper-momentum-confirmed \
  --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam
python -m benchmarks.copper_confirmation pilot --out build/copper-confirmation-pilot \
  --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 6
python -m benchmarks.copper_confirmation npt --out build/copper-confirmation \
  --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 16
python -m benchmarks.copper_confirmation nvt --out build/copper-confirmation \
  --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 16 --resume
```

Native parents define the common branch reference cells and starting phases
for both programs. The reference cell is `(side*mean(a))^3`, using the
mean instantaneous lattice parameter; this is distinct from `mean(V)`.
Source NPT runs independently measure expansion; they do
not prepare different source strain cells. Stress comparisons therefore hold
branch inputs fixed.

The independent pilot is excluded from production. Completed cases are checked
against their hashes when resuming. A changed protocol, program, helper, runtime
or executable requires a new collection. Failed cases retain their inputs and
errors for inspection; do not silently replace them with favorable seeds.

## Interpretation

Uncertainty uses independent NPT parents, with strain signs and modes paired
within each parent. Frames are correlated measurements, not independent
replicas. The approximate pointwise intervals use eight parents and seven
degrees of freedom. Half-window and 4-ps block comparisons remain visible;
their agreement does not certify equilibration.

Write A=C(300 K,V300), B=C(600 K,V300), C=C(600 K,V600). The temperature
contribution is B-A; the volume contribution is C-B. These contrasts share B
and have covariance `(Cov(A,B)-Var(B))/8`. Retaining that covariance makes
their summed uncertainty agree with the direct total C-A. The volume fraction
`(C-B)/(C-A)` is reported only when the total interval excludes zero. It can
fall outside [0,1] when contributions oppose.

The decomposition follows this specified volume path. It is not a unique
material partition. Finite strains, sampling, cell size and one classical
potential limit interpretation. Matched LAMMPS agreement tests implementation,
while experimental comparisons assess the model under their stated conditions.
No production result is claimed by the protocol alone.
