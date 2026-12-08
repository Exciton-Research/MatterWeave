# Diagnostic sampling follow-up for copper shear

The registered design is `benchmarks/protocols/copper-sampling-protocol.json`, with analysis
definitions in `benchmarks/protocols/copper-sampling-analysis-protocol.json`. It follows the
complete common-window study and addresses two findings: the Mishin A
curvature-minus-strain interval excludes zero, while the D interval includes
zero; the Mishin C curvature has a positive late-minus-early window contrast.
The original tables and trajectories remain unchanged.

The follow-up is conditional on those observations. It reuses all eight
original parent clusters at each selected reference temperature and adds no
independent NPT parents. Repeated windows, thermostat branches and larger-cell
configurations do not increase the parent count.

| Collection | Conditions | Trajectories | Duration each |
| --- | --- | --- | --- |
| Native exact continuation | Mishin A/C, original Langevin phase | 16 | 800 ps |
| LAMMPS sampler and timestep | A: Langevin/Nose-Hoover at 2 fs; C: both at 1/2 fs | 48 | 800 ps |
| LAMMPS strain | A: Langevin +/-0.005 and +/-0.0025, NH +/-0.005; C: NH +/-0.005 | 64 | 800 ps |
| LAMMPS larger cell | C, 2048 atoms, NH at 2 fs, unstrained and +/-0.005 | 24 | 800 ps |

There are 12.8 ns of native continuations and 108.8 ns of source trajectories.
Native continuation preserves the original checkpoint's complete physical
phase and counter-based random stream. Source runs are new branches from
the corresponding native checkpoint coordinates and velocities. They are
not exact continuations of earlier source trajectories. The 2048-atom cells
start from newly perturbed FCC configurations at each original parent's
lattice length per unit cell. This compares size and fresh preparation at
a matched lattice length; it does not isolate their separate effects.

Every analysis uses elapsed time since the new branch begins. Primary means
use [320,800) ps, with [320,560) and [560,800) ps halves. Native elapsed zero
corresponds to step 80000 of the original 160-ps unstrained branch. Scalars
and potential virials are recorded every 0.05 ps, configurations every 10 ps.
The primary window contains 9600 virial observations and 48 configurations
per parent. Prefix windows and virial-cadence comparisons are specified in
the protocol before collection. All runs stop at 800 ps regardless of outcome.

Paired intervals retain the eight original parent clusters. Numerical margins
are +/-0.2 GPa using the whole interval; inconclusive and failed comparisons
are reported. A null contrast is not proof of exact canonical sampling.
This targeted design does not establish a thermodynamic size limit or repeat
the complete four-corner interaction at the larger size. The new-minus-
original native contrast changes elapsed time, window length and recording
cadence together; it does not isolate one of those effects.

The separate mechanism analysis splits regular EAM curvature into
`sum F''(rho)*(rho')^2` and the remaining radial/geometric curvature. Their
sum must reproduce the earlier analytic result. Linear density-transfer and
density-rescaling controls test their gauge invariance. This is an exploratory
analysis of the existing four-corner data; it adds no independent parents.

The completed mechanism archive is `benchmarks/results/copper-mechanism`.
All 3072 primary configurations reproduce the original regular curvature;
maximum closure and gauge errors are both 9.1e-13 eV. For Mishin the remaining
regular mixed contrast is -0.41602 [-0.48211,-0.34994] GPa, compared with
+0.00123 [0.00098,0.00148] GPa from the nonlinear density term. The
fluctuation interaction and summed analytic interaction still include zero.
This resolves a regular contribution, not the complete microscopic origin
of the independently measured finite-strain interaction. The two groups do
not identify unique electronic or phonon mechanisms.

![Gauge-invariant thermal changes and mixed curvature contrasts for both copper models](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-mechanism-components.png)

The figure uses the original four-corner configurations. It is separate
from the conditional longer-trajectory experiment described above.
The [visual gallery](gallery.md) also includes recorded-coordinate videos
and the temperature-matched experimental comparison.

The explicit `F''(rho)*(rho')^2` contribution increases between A and C:
+0.02396 GPa for universal-3 and +0.01378 GPa for Mishin. It therefore
opposes the total softening in these configurations. The remaining regular
contribution decreases by 3.81490 and 2.89369 GPa, respectively. It contains
`F'(rho)*rho''` as well as pair and geometric terms, so this result does not
identify a purely pair-driven mechanism or remove embedding nonlinearity
from the response.

The original paper's A/D interval wording is corrected using generated
full-precision decisions, with a regression against the original parent
values. The reviewed sources, PDFs and receipts remain byte-exact under
[archived common-window report](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/history/copper-ensemble-2026-12-03/README.md). The original Mishin C late-minus-
early response is 0.689 [0.179,1.198] GPa; agreeing derivative routes on the
same data cannot remove that sampling qualification.

## Completed conditional study

All 16 native continuations and 136 source branches completed their fixed
800-ps durations, with no failed cases. The archive retains 2,432,152 scalar
rows and 5832 saved unstrained configurations. A separate execution of the
same registered analysis on the published archive reproduces every case
and the cohort inference. All 2,176,136 source scalar
rows match an independent decoding of the original consoles exactly; all
16 terminal native checkpoints reproduce their final coordinates and scalar
fields. Configuration energy, virial, regular closure and gauge checks pass
at every saved unstrained frame. These recording and derivative checks
remain separate from statistical and physical conclusions.

![Primary Mishin curvature and finite-strain responses, with registered half-window contrasts](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-sampling-controls.png)

The source A Langevin curvature-minus-strain intervals include zero and lie
inside the declared margin at both amplitudes. Halving the strain changes
the response by only about -0.001385 GPa, much less than the original
0.193-GPa residual. The native A curvature separately changes by
-0.224 [-0.384,-0.063] GPa between original and longer windows. That contrast
changes elapsed time, window length and cadence together, so it does not
isolate one sampling effect. The later native C half-window contrast includes
zero but remains inconclusive at the +/-0.2-GPa margin. The source NH residual
and both C size/preparation comparisons also remain inconclusive at that margin.

| Registered contrast | GPa: mean [pointwise interval] | Whole interval within +/-0.2 GPa |
| --- | --- | --- |
| Native A: new minus original curvature window | -0.224 [-0.384, -0.063] | no |
| Native C: late minus early curvature | 0.003 [-0.233, 0.240] | no |
| Source A Langevin: curvature minus strain, h=0.005 | 0.007 [-0.022, 0.036] | yes |
| Source A Langevin: curvature minus strain, h=0.0025 | 0.008 [-0.021, 0.037] | yes |
| Source A NH: curvature minus strain | -0.168 [-0.342, 0.005] | no |
| Source A Langevin: h=0.0025 minus h=0.005 strain | -0.001385 [-0.001395, -0.001375] | yes |
| Source C Langevin: 1 fs minus 2 fs curvature | 0.082 [-0.013, 0.177] | yes |
| Source C NH: 1 fs minus 2 fs curvature | 0.083 [-0.115, 0.281] | no |
| Source C: NH minus Langevin curvature, 2 fs | -0.005 [-0.152, 0.143] | yes |
| Source C: 2048 minus 864 atoms, curvature | 0.075 [-0.062, 0.212] | no |
| Source C: 2048 minus 864 atoms, strain | 0.050 [-0.208, 0.309] | no |
| Source C Langevin, 2 fs: 1-ps minus 0.05-ps virial cadence | 0.419 [0.172, 0.666] | no |

Coarsening virial observations holds the affine configurations fixed, so its
response change comes entirely from the finite-record virial variance.
The C Langevin 1-ps cadence comparison illustrates that sensitivity even
when derivative routes agree. A failed margin can reflect wide uncertainty;
it does not alone identify a systematic bias. No sampler, timestep or
cadence is selected as preferred after inspecting these results.

The complete primary energy-route C-A contrasts are:

| Conditions | Curvature C-A (GPa) |
| --- | --- |
| Source Langevin, 2 fs, 864 atoms | -6.836 [-6.946, -6.725] |
| Source Nose-Hoover, 2 fs, 864 atoms | -6.797 [-6.925, -6.670] |
| Native exact continuation, 2 fs, 864 atoms | -6.801 [-6.912, -6.690] |

Cold and warm groups have independent original reference-cell preparations;
both group variances enter each thermal interval. These are conditional
unstrained curvature measurements and do not supply the missing B/D
continuations or new four-corner volume fractions. All 222 registered
pointwise contrasts, including failed margins, remain in the
[full-precision diagnostic CSV](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-sampling-diagnostics.csv)
and supporting information. Repeated branches are eight reused parent
clusters per state, with uncalibrated coverage and no simultaneous guarantee.
The 2048-atom result changes size and fresh preparation together at C.

## Numerical conventions and reproduction

Recorded pressure is positive in compression, in GPa, with tensor order
xx, yy, zz, xy, xz, yz. Potential virials are in eV. Source extraction uses
[`compute pressure NULL virial`](https://docs.lammps.org/compute_pressure.html)
to exclude kinetic contributions; native extraction subtracts the kinetic
momentum tensor from total pressure times volume. The conventions follow
LAMMPS `src/compute_pressure.cpp`. The explicit three-variable chain and one
thermostat loop follow [`fix nvt`](https://docs.lammps.org/fix_nh.html) and
`src/fix_nh.cpp`. Uniform Langevin noise and zero net random force follow
[`fix langevin`](https://docs.lammps.org/fix_langevin.html) and
`src/fix_langevin.cpp`. Native counter-based random streams differ from source
streams, so only deterministic Nose-Hoover gates compare time traces.

From the engine checkout, with the recorded NumPy environment, original
potential file and matching source executable available. The collector expects
`potentials/Cu_mishin1.eam.alloy` in the [LAMMPS source checkout](installation.md#checks-without-extras), with
SHA-256 `213fbe42fa3df6dfc12138426db23659ff16e46feefe7f5fb7c34fb769911d41`.
Use the unchanged table from that source tree. Choose worker
counts appropriate to the machine when starting a fresh collection:

```bash
python -m benchmarks.copper_sampling --run-gates \
  --out build/copper-sampling-gates --lmp build/reference-extra/lmp
python -m benchmarks.copper_sampling \
  --out build/copper-sampling --lmp build/reference-extra/lmp \
  --gates build/copper-sampling-gates/results.json \
  --native-workers 16 --source-workers 8
```

Commit the collector and protocol before production. Use new output directories;
an explicit unchanged `--resume` can reuse verified completed cases. Retain
partial and failed outputs before recovery. The implementation gates compare
same-state fields and all five recorded scalar-time points in each
deterministic Nose-Hoover gate; Langevin random streams
differ between the two engines. Native recording separately preserves an exact
restart trace and the original input checkpoint bytes.

Complete reanalysis uses the full Git checkout, published raw archives and
recorded registration commit. The source distribution includes programs,
papers and inference summaries; obtain the raw trajectories from the repository
for the commands below. Use fresh analysis directories and matching dependency
versions for byte-identical receipts:

```bash
python -m benchmarks.copper_mechanism \
  --data benchmarks/results/copper-ensemble \
  --out build/copper-mechanism-reanalysis --workers 2
python -m benchmarks.copper_sampling_analysis \
  --data benchmarks/results/copper-sampling \
  --out build/copper-sampling-reanalysis --workers 2
python -m benchmarks.publish_copper_sampling verify \
  --out benchmarks/results/copper-sampling --workers 2
```

The full source-table and terminal-checkpoint audit is a separate receipt:

```bash
python -m benchmarks.verify_copper_sampling \
  --data benchmarks/results/copper-sampling \
  --out build/copper-sampling-production-reanalysis.json
```
