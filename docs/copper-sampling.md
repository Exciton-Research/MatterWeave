# Diagnostic sampling follow-up for copper shear

The registered design is `paper/copper-sampling-protocol.json`, with analysis
definitions in `paper/copper-sampling-analysis-protocol.json`. It follows the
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
lattice length per unit cell; this isolates size at a matched lattice length.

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
the complete four-corner interaction at the larger size.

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

The original paper's A/D interval wording is corrected using generated
full-precision decisions, with a regression against the original parent
values. The reviewed sources, PDFs and receipts remain byte-exact under
`paper/history/copper-ensemble-2026-12-03`. The original Mishin C late-minus-
early response is 0.689 [0.179,1.198] GPa; agreeing derivative routes on the
same data cannot remove that sampling qualification.

From the engine checkout, with the recorded NumPy environment, original
potential file and matching source executable available:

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
same-state fields and deterministic Nose-Hoover traces; Langevin random streams
differ between the two engines. Native recording separately preserves an exact
restart trace and the original input checkpoint bytes.
