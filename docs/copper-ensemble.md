# Independent common-window copper confirmation

This experiment follows the stress and curvature study in
[copper-response.md](copper-response.md). Its frozen design is
`paper/copper-ensemble-protocol.json`. The two identified original copper
tabulations are unchanged. Both use 864 atoms, eight fresh parents at each
of 300 and 600 K, and a common [64,160) ps interval for every NPT and NVT
mean. The halves are [64,112) and [112,160) ps. The integration step is 2 fs.

There are 32 independent NPT parents and 192 fixed-cell branches: both signs
of simple shear +/-0.005 and an unstrained branch at both temperatures for
every parent. All 224 native/LAMMPS pairs last 160 ps, totaling 35.84 ns per
engine. A/B share cold parents, C/D share warm parents; the groups are
independent. Native NPT mean lattice parameters define the branch cells
in both programs. Source NPT remains an independent expansion comparison.
Fresh seeds are checked against the previous cohorts. No old parent or
trajectory is counted as new replication.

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
The separately frozen `paper/copper-ensemble-analysis-protocol.json` also
checks the primary analytic-plus-shell estimate against the primary energy
estimate, using the same margin. This prevents an internally stable shell
sweep from being mistaken for agreement between the different routes.

The new four-corner fractions use only this cohort's common window and
fresh parent preparations. Earlier reports remain unchanged. Longer runs
and diagnostic agreement do not establish equilibration, a thermodynamic
size limit, or a material-wide microscopic allocation.

## Local execution

Commit the protocol and producer before running. From the engine checkout,
with NumPy, the identified potential tables in `../potentials/`, and the
matching LAMMPS executable:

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
