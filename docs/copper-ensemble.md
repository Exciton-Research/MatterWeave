# Independent common-window copper confirmation

This experiment follows the stress and curvature study in
[copper-response.md](copper-response.md). Its frozen design is
`benchmarks/protocols/copper-ensemble-protocol.json`. The two identified original copper
tabulations are unchanged. Both use 864 atoms, eight fresh parents at each
of 300 and 600 K, and a common [64,160) ps interval for every NPT and NVT
mean. The halves are [64,112) and [112,160) ps. The integration step is 2 fs.

There are 32 independent NPT parents and 192 fixed-cell branches: both signs
of simple shear +/-0.005 and an unstrained branch at both temperatures for
every parent. All 224 native/LAMMPS pairs last 160 ps, totaling 35.84 ns per
engine. A/B share cold parents, C/D share warm parents; the groups are
independent. Native NPT mean lattice parameters define the branch cells
in both programs. Source NPT supplies a separately evaluated expansion comparison
from matched initial states; it does not add independent parents.
Fresh seeds are checked against the previous cohorts. No old parent or
trajectory is counted as new replication.

[![Recorded Mishin copper NPT parent at 600 K](media/webgl/mishin-T600.gif)](media/webgl/mishin-T600.mp4)

One 864-atom Mishin parent, with all 81 saved frames from 0 to 160 ps.
The loop is a display of recorded coordinates, not an equilibration test.
[Full video](media/webgl/mishin-T600.mp4) and
[all four model/temperature recordings](gallery.md#recorded-fcc-copper-trajectories).

Before production, eight deterministic source gates cover both potentials
and temperatures in NPT and Nose-Hoover NVT, including exact native restart.
The recording code must reproduce the earlier native collector's trajectory
and scalar observations exactly in a short independent control. These
implementation checks are distinct from equilibration and sampling checks.
One worker owns a parent and its six children, preventing overlapping
worker pools from claiming the same output directory.

## Ensemble curvature comparison

Each unstrained branch saves configurations every 2 ps and potential virial
every 0.2 ps. The primary mean uses 48 configurations and 480 virial samples
per parent: 3072 primary configurations in the complete cohort. These
correlated observations are not independent replicas. The potential virial
is total pressure times volume minus the kinetic tensor, and is checked
against direct frozen-configuration evaluation.

All estimators follow the same volume-preserving path Fxy=gamma. Compare
finite energy curvature, finite differences of the conjugate potential
virial, and analytic EAM curvature inside the cutoff supplemented by an
explicit boundary contribution. The canonical total subtracts
Var(Wxy)/(V*kB*T). No extra kinetic term is added along this path; the local
second Piola tangent adds total Pyy, as in the preceding study.
These canonical identities are applied to finite-step Langevin samples with
uniform random forces. Numerical derivative checks do not establish exact
canonical sampling; thermal moments and window contrasts remain separate
diagnostics.

For a smooth EAM configuration the regular second derivative is

    U'' = sum_i [F''(rho_i)*(rho'_i)^2 + F'(rho_i)*rho''_i]
          + sum_pairs [phi''(r)*(r')^2 + phi'(r)*r'']
    r' = dx*dy/r
    r'' = dy^2/r - (dx*dy)^2/r^3

The density derivatives use the corresponding first and second radial
derivatives of the tabulated density function. Cubic Hermite table
derivatives are taken from the same interpolation coefficients as the
recorded runtime. This is the simple-shear derivative, not an interchange
with a Born tensor defined using Green strain.

When density and pair energy vanish at the cutoff but the inside force does
not, the boundary contribution is

    -sum_pairs q_c*(r')^2*delta(r-r_c)
    q_c = phi'(r_c) + [F'(rho_i)+F'(rho_j)]*f'(r_c)

Use symmetric uniform shells of halfwidth 0.0003, 0.001, 0.003, 0.01 and
0.03 angstrom to estimate the delta function from ensemble samples. This
retains the original potential and its cutoff. Neither smoothing the force
field nor subtracting a fitted correction from the registered data is part
of the experiment. Cutoff energy continuity must be checked numerically;
an appreciable energy jump invalidates this boundary-only expression.

Energy/virial strain increments are 0.001, 0.0003, 0.0001, 0.00003 and
0.00001. The declared primary increment is 0.0001 and primary shell
halfwidth is 0.003 angstrom. A systematic 64-configuration source oracle
checks the first primary configuration of every unstrained branch at all
five increments, with both energy and potential virial retained. The
implementation is compared with LAMMPS `pair_eam.cpp`, and the mechanical
conventions with [Krief and Ashkenazy](https://doi.org/10.1103/PhysRevE.103.063307)
and the [LAMMPS numerical Born documentation](https://docs.lammps.org/compute_born_matrix.html).
The canonical covariance is negative; the deformation convention is stated
explicitly rather than equating differently defined Born tensors.

## Declared decision and uncertainty

The independent derivative implementation passes a preflight on all 72
earlier static source controls. At increment 0.0001 the maximum energy and
conjugate-virial differences are 5.69e-11 and 3.66e-13 eV; the maximum
energy- and virial-curvature differences are 0.000212 and 8.17e-11 GPa.
All outcomes and source hashes are retained in the
[preflight record](../benchmarks/results/copper-ensemble-preflight/README.md).
These are checks on existing configurations, not fresh replica evidence.

Report all state estimates, estimator differences, window contrasts and
parent covariances. Approximate pointwise t7 intervals have uncalibrated
coverage. The convergence diagnostic requires each specified paired
interval to lie wholly within +/-0.2 GPa: energy versus virial curvature at
0.0001; energy increments 0.0003 and 0.00003 versus 0.0001; and analytic
shell widths 0.001 and 0.01 versus 0.003 angstrom. Report every condition's
result even if this criterion fails. This declared margin is a numerical
diagnostic, not a universal accuracy standard or a simultaneous confidence
statement. Do not select a preferred increment or extend sampling based on
which outcomes look favorable.
The separately frozen `benchmarks/protocols/copper-ensemble-analysis-protocol.json` also
checks the primary analytic-plus-shell estimate against the primary energy
estimate, using the same margin. This prevents an internally stable shell
sweep from being mistaken for agreement between the different routes.

The new four-corner fractions use only this cohort's common window and
fresh parent preparations. Earlier reports remain unchanged. Longer runs
and diagnostic agreement do not establish equilibration, a thermodynamic
size limit, or a material-wide microscopic allocation.

## Local execution

Commit the protocol and producer before running. From the engine checkout,
with NumPy, the identified potential tables in the [LAMMPS source checkout](installation.md#checks-without-extras),
and the matching LAMMPS executable:

```bash
python -m benchmarks.copper_ensemble_gates \
  --out build/copper-ensemble-gates --lmp build/reference-extra/lmp
python -m benchmarks.copper_ensemble \
  --out build/copper-ensemble --lmp build/reference-extra/lmp \
  --gates build/copper-ensemble-gates/results.json --workers 16
```

Use a fresh directory or explicit `--resume` with unchanged producer,
runtime, potential and gate fingerprints. Existing incomplete case
directories are not overwritten. Retain failures before any explicit
recovery. No remote workflow is required.

After committing the analysis helpers and their separate prospective definition,
collect frozen-configuration sweeps in a small, separate worker pool. This pool
only reads completed unstrained pairs; it never claims simulation directories:

```bash
python -m benchmarks.copper_ensemble_sweeps \
  --data build/copper-ensemble --workers 3 --wait
python -m benchmarks.copper_ensemble_analysis --data build/copper-ensemble
python -m benchmarks.copper_ensemble_oracle \
  --data build/copper-ensemble --lmp build/reference-extra/lmp
python -m benchmarks.copper_ensemble_media --data build/copper-ensemble
python -m benchmarks.publish_copper_ensemble \
  --source build/copper-ensemble --gates build/copper-ensemble-gates \
  --dest benchmarks/results/copper-ensemble --workers 8
```

The final commands require every declared simulation and all 64 derivative
sweeps. The publisher requires all 960 static source evaluations as well. It
losslessly compresses large input/console text, checks every original digest,
recomputes all 5184 saved configuration sweeps (3072 primary configurations),
and reproduces the complete statistical analysis exactly. Numerical diagnostic
failures remain in the archive. A different output directory is required for
a new cohort; existing published evidence is never replaced.

The final archive also compresses the eight implementation-control coordinate
dumps. This explicit storage step preserves their original digests and the
preceding publication manifest and verification under `storage-history/`, then
repeats complete verification:

```bash
python -m benchmarks.repack_copper_ensemble_controls \
  --data benchmarks/results/copper-ensemble --workers 8
```

Repeat verification locally with:

```bash
python -m benchmarks.publish_copper_ensemble \
  --verify --dest benchmarks/results/copper-ensemble --workers 8
```

This verifies the source log observations and recomputes their 960 corresponding
native static states. It does not require rerunning MD. All 310 runtime modules
must still match the pre-collection commit and the earlier four complete test
matrices before their validation can be reused. Tests of the added derivative,
statistics, reader and archive tools are separate from those runtime matrices.

Use the recorded numerical environment for an exact floating-point comparison.
Production used Python 3.14.4 and NumPy 2.5.5; the final verification also records
the extended-precision accumulator's mantissa bits. Separate Python 3.10 /
NumPy 1.24.4 helper tests establish compatibility, not bit-identical tiny energy
differences across library versions or platforms. The stored raw observations,
potential files and derivative definitions remain the scientific inputs.

## Verified fresh-cohort results

![Shear response and dilation fractions along both paths and stress conventions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-ensemble-paths.png)

The upper panels show all four states; the lower panels show the two
orders of heating and dilation. Bars retain parent-level uncertainty.

All 224 pairs, 32 independent new parents, 5184 saved configuration sweeps and 960 static source evaluations are verified. All source observations and numerical diagnostic outcomes remain available.

| Potential | Engine | Stress | C-A (GPa) | Volume share original | Volume share reverse | Interaction (GPa) |
|---|---|---|---|---|---|---|
| Universal-3 | MatterWeave | Cauchy | -7.225 [-7.252, -7.198] | 0.5680 [0.5649, 0.5710] | 0.5664 [0.5641, 0.5687] | -0.011 [-0.044, 0.021] |
| Universal-3 | MatterWeave | Second Piola | -7.224 [-7.251, -7.197] | 0.8351 [0.8325, 0.8377] | 0.8373 [0.8344, 0.8401] | 0.016 [-0.015, 0.046] |
| Universal-3 | LAMMPS | Cauchy | -7.206 [-7.224, -7.188] | 0.5678 [0.5658, 0.5699] | 0.5667 [0.5649, 0.5684] | -0.009 [-0.030, 0.013] |
| Universal-3 | LAMMPS | Second Piola | -7.208 [-7.226, -7.191] | 0.8357 [0.8342, 0.8372] | 0.8377 [0.8360, 0.8395] | 0.015 [-0.003, 0.032] |
| Mishin EAM1 | MatterWeave | Cauchy | -6.776 [-6.799, -6.753] | 0.6393 [0.6370, 0.6416] | 0.5694 [0.5676, 0.5712] | -0.474 [-0.498, -0.449] |
| Mishin EAM1 | MatterWeave | Second Piola | -6.780 [-6.804, -6.756] | 0.9352 [0.9324, 0.9380] | 0.8679 [0.8658, 0.8700] | -0.456 [-0.482, -0.431] |
| Mishin EAM1 | LAMMPS | Cauchy | -6.782 [-6.817, -6.746] | 0.6385 [0.6355, 0.6416] | 0.5672 [0.5643, 0.5702] | -0.484 [-0.520, -0.447] |
| Mishin EAM1 | LAMMPS | Second Piola | -6.782 [-6.818, -6.745] | 0.9337 [0.9304, 0.9369] | 0.8657 [0.8616, 0.8698] | -0.461 [-0.500, -0.422] |

| Potential | Corner | Finite strain (GPa) | Energy (GPa) | Virial (GPa) | Analytic + shell (GPa) | Checks within margin |
|---|---|---|---|---|---|---|
| Universal-3 | A | 69.025 [69.016, 69.035] | 69.087 [68.942, 69.232] | 69.097 [68.957, 69.237] | 69.114 [68.972, 69.255] | 6 / 6 |
| Universal-3 | B | 65.904 [65.885, 65.923] | 65.819 [65.382, 66.255] | 65.772 [65.302, 66.242] | 65.790 [65.328, 66.251] | 6 / 6 |
| Universal-3 | C | 61.801 [61.776, 61.826] | 61.704 [61.248, 62.160] | 61.721 [61.284, 62.158] | 61.716 [61.319, 62.113] | 6 / 6 |
| Universal-3 | D | 64.933 [64.923, 64.943] | 64.948 [64.797, 65.098] | 64.937 [64.773, 65.101] | 64.929 [64.771, 65.086] | 6 / 6 |
| Mishin EAM1 | A | 71.714 [71.702, 71.727] | 71.907 [71.737, 72.077] | 71.907 [71.737, 72.077] | 71.907 [71.737, 72.077] | 6 / 6 |
| Mishin EAM1 | B | 69.271 [69.262, 69.279] | 69.109 [68.611, 69.607] | 69.109 [68.611, 69.607] | 69.109 [68.611, 69.607] | 6 / 6 |
| Mishin EAM1 | C | 64.939 [64.920, 64.958] | 64.952 [64.527, 65.377] | 64.952 [64.527, 65.377] | 64.952 [64.527, 65.377] | 6 / 6 |
| Mishin EAM1 | D | 67.856 [67.845, 67.868] | 68.008 [67.862, 68.155] | 68.008 [67.862, 68.155] | 68.008 [67.862, 68.155] | 6 / 6 |

The full six-check numerical diagnostic is met in 8/8 states. Each check uses the whole paired interval against +/-0.2 GPa. The remaining results are retained and are not assumed to have converged. These pointwise intervals do not certify equilibration or calibrated coverage.

| Potential | Engine | Mean a300 (angstrom) | Mean a600 (angstrom) | Log expansion (1e-6 / K) |
|---|---|---|---|---|
| Universal-3 | MatterWeave | 3.632745 | 3.651902 | 17.532 [17.510, 17.554] |
| Universal-3 | LAMMPS | 3.632754 | 3.651920 | 17.540 [17.505, 17.575] |
| Mishin EAM1 | MatterWeave | 3.631853 | 3.650567 | 17.132 [17.095, 17.169] |
| Mishin EAM1 | LAMMPS | 3.631859 | 3.650551 | 17.112 [17.082, 17.141] |

The four movies in `benchmarks/results/copper-ensemble/media/` replay all recorded frames from individual NPT parents, with source steps and physical-time labels. The browser Analysis page supports all eight conditions through **Curvature and cutoff diagnostics**, with their recorded bounds and diagnostic decisions.
