# Stress conventions and independent shear response

The frozen follow-up in `benchmarks/protocols/copper-response-protocol.json` retains all eight
parents in three selected conditions: universal-3 Cu with 108 atoms at 300 and
600 K, and Mishin Cu with 864 atoms at 600 K, each at its original native mean
NPT cell. It uses the original phase and bath seed. These are conditional
sampling controls, not new independent replicas.

There are 96 paired-sign strain runs (2 fs and 1 fs) and 24 unstrained runs,
each 160 ps: 120 native/LAMMPS pairs, or 19.2 ns per engine. The primary
interval is [64,160) ps, with halves [64,112) and [112,160). All outcomes are
retained. A longer interval does not certify equilibration or guarantee that
an earlier discrepancy disappears.

## Exact transformation of existing measurements

For simple shear Fxy=gamma, det(F)=1, pressure P and tensile stress sigma=-P,
the second Piola stress is S=F^-1 sigma F^-T. Thus
Sxy=-Pxy+gamma*Pyy, and the paired secant obeys
G_S=G_Cauchy+(Pyy_plus+Pyy_minus)/2. This uses the same loaded states and
does not unload the solid. The Cauchy secants remain the primary results.
Each deformation is relative to that corner's local unsheared cell. These
are local responses, not tensors pulled back to one common cold reference.
`benchmarks/copper_stress_conventions.py` transforms the original saved
case means, verifies their decompressed hashes, and propagates the joint
parent covariance into both path fractions and their changes.

## Measured effect of stress convention

The secondary analysis transforms 202 saved strain pairs. All six complete
Cauchy four-corner reports reproduce the earlier primary results exactly.
The following native volume fractions use the same loaded states and parents:

| Model / atoms | Route | Cauchy fraction | Second Piola fraction |
| --- | --- | --- | --- |
| Universal-3 / 864 | Original | 0.5685 [0.5611, 0.5758] | 0.8369 [0.8301, 0.8437] |
| Universal-3 / 864 | Reverse | 0.5681 [0.5631, 0.5731] | 0.8396 [0.8344, 0.8449] |
| Universal-3 / 1372 | Original | 0.5713 [0.5680, 0.5746] | 0.8383 [0.8358, 0.8409] |
| Universal-3 / 1372 | Reverse | 0.5660 [0.5626, 0.5694] | 0.8366 [0.8326, 0.8407] |
| Mishin / 864 | Original | 0.6385 [0.6345, 0.6426] | 0.9353 [0.9316, 0.9391] |
| Mishin / 864 | Reverse | 0.5691 [0.5662, 0.5721] | 0.8687 [0.8651, 0.8723] |

Intervals are approximate pointwise 95% intervals with uncalibrated
coverage. The matched LAMMPS analysis retains the same pattern. Both programs,
all state responses, covariance matrices and paired changes of fractions are
in `benchmarks/results/copper-response/stress-conventions.json`.
The pressure correction changes the assignment substantially: these ratios
are properties of the declared model, path and mechanical observable. They
do not identify a unique microscopic mechanism or a universal copper fraction.

## Independent configurational estimator

Let U(gamma) be the energy of an affinely sheared instantaneous configuration
with cell and coordinates transformed together. The configurational partition
function along this volume-preserving path gives

    G = <U''>/V - (<U'^2>-<U'>^2)/(V*kB*T)
    U' = -Wxy

where W is the potential virial, with no kinetic stress in the variance.
Physical momentum integration, including the constraint of zero total
momentum, contributes a constant along det(F)=1. There is consequently no
additional kinetic term for this particular path. A Green-strain Born term
has different geometric and kinetic contributions; the total Green-shear
tangent adds the total normal pressure Pyy. An ideal gas has zero simple-shear
curvature and zero configurational stress variance under this definition.

The implementation differences frozen potential energies at increments
+/-0.0001 every 0.2 ps, independent of the +/-0.005 production strain
branches. It samples the potential virial at the same times. The variance
uses the population moment within each window; correlations and estimating
the mean from a finite trajectory can bias it downward. Whole-window and
half-window estimates and increment sweeps on saved configurations must be
reported. The estimator is an infinitesimal derivative; the strain branches
remain finite secants. Agreement is a diagnostic, not a theorem at finite
strain, timestep, and sampling time.

The mean-stress centering term `<Wxy>^2/(V*kB*T)` is also retained, in GPa.
It quantifies the difference from using an uncentered second moment; it is
not a bias correction or a claim that the true shear stress is zero.
The fluctuation runs use 2 fs. Comparing them with the 1 fs strain profile
also changes timestep; the 2 fs strain comparison holds timestep fixed.
At 300 K the new strain condition measures C11/C12. Its C44 fluctuation
estimate has a secondary reference to the earlier 2 fs shear response over
[32,96) ps, with the distinct window stated explicitly.

This follows the canonical derivative identity and the distinction between
Green strain and Cauchy response in Krief and Ashkenazy,
Phys. Rev. E 103, 063307 (2021), equations 21--28 and Appendix A
(https://doi.org/10.1103/PhysRevE.103.063307).
LAMMPS `compute born/matrix` and `src/EXTRA-COMPUTE/compute_born_matrix.cpp`
provide the reference numerical differentiation conventions. Its 2026 manual
prints a positive covariance sign; we use the negative canonical covariance
derived from differentiating exp(-U/kBT), as in the primary paper.
We compare frozen-configuration energy curvature directly with LAMMPS rather
than equating differently defined Born tensors. The fluctuation estimate here
uses native configurations; source MD is a paired strain-response control,
not an independently implemented source fluctuation estimator.
In particular, `displace_atoms()` applies symmetric half-shears and
`virial_addon()` adds the normal-virial corrections to its Born matrix.
Our one-sided displacement-gradient path Fxy=gamma is a different derivative;
the energy-curvature oracle applies exactly that same path in both engines.

## Measured 160-ps controls

All 120 matched pairs and all 72 static source configurations pass the
declared gates. Exact reanalysis reproduces the published estimates.
The 80 matching strain prefixes reproduce every original numeric scalar
observation in both engines, totaling 6.912 ns per engine. The eight Mishin
unstrained controls use a different bath seed from the earlier prestress
runs and are not replayed prefixes. All controls still reuse their original
parents. The three copper archives contain 1060 records and 78.656 ns
per engine, including 11.008 ns of replayed prefixes across both follow-ups.

Every new 1-fs-minus-2-fs response interval and every native-minus-source
response interval includes zero. For 2-fs C44 the warm universal-3 engine
gap is -0.0112 [-0.0979, 0.0755] GPa and the Mishin gap is
0.0111 [-0.0171, 0.0392] GPa. Sampling sensitivity remains: the source
cold C11 late-minus-early change is -0.0973 [-0.1871, -0.0076] GPa.
The native cold 1-fs C12 shift from [32,96) to [64,160) ps is
-0.0346 [-0.0532, -0.0160] GPa. These are unadjusted pointwise intervals;
including zero does not certify equivalence or equilibration. Earlier
intervals remain reported, and the new C estimate is not substituted alone
into the earlier four-corner partition.

The native configurational estimates at the declared energy-strain
increment 0.0001 are:

| Model / atoms / target | Affine term (GPa) | Fluctuation term (GPa) | Total (GPa), pointwise interval |
| --- | --- | --- | --- |
| Universal-3 / 108 / 300 K | 72.3612 | -3.1650 | 69.1962 [68.9839, 69.4085] |
| Universal-3 / 108 / 600 K | 68.3519 | -6.4378 | 61.9142 [61.6229, 62.2055] |
| Mishin / 864 / 600 K | 72.3772 | -7.5003 | 64.8769 [64.4514, 65.3025] |

The paired configurational-minus-2-fs-secant differences are
-0.0197 [-0.2848, 0.2455] GPa for warm universal-3 and
-0.0507 [-0.4855, 0.3840] GPa for Mishin. The cold difference from the
earlier shear secant is 0.1139 [-0.0971, 0.3250] GPa, with its different
window retained. Between the universal-3 endpoints, the affine and
fluctuation terms change by -4.0092 [-4.1229, -3.8956] and
-3.2728 [-3.6732, -2.8724] GPa. Both temperature and volume change;
this is not a heating-versus-dilation decomposition.

## Curvature-increment limitation

Those component intervals are conditional on the declared increment and
omit an increment-convergence uncertainty. The original static source gate
passes with a largest curvature difference of 0.0000826 GPa at 0.0001,
but universal-3 frozen-configuration curvatures can change substantially
with increment. The largest 0.00001-minus-0.0001 change in the 72 saved
configurations is -63.153 GPa, at an initial configuration excluded from
the primary average. These static extrema do not bound the production mean.

A separate [post hoc static diagnosis](../benchmarks/results/copper-curvature-diagnostic/README.md)
retains four selected configurations and 84 independent LAMMPS energies
over seven increments. The largest energy difference is 1.55e-11 eV.
Universal-3 density and pair energy approach zero at the cutoff, but their
inside radial derivatives do not. Cutoff crossings produce a strong
increment dependence that is closely tracked by a local linearized cutoff
calculation in both engines. At tiny increments, cancellation of total
energies additionally amplifies numerical differences. Mishin has much
smaller cutoff derivatives in the selected configuration.

No potential, trajectory or primary estimate is corrected or removed.
The configurational totals agree with strain estimates at the stated
increment, but the universal-3 component partition is not established as
an increment-converged microscopic explanation. Direct finite-strain
contrasts and the exact stress transformation remain separate measurements.
All 28 additional curvature comparisons, selection rules and original
source energies are retained and exactly reanalyzed.

## Inspect in the browser workbench

In **Analysis**, choose **Experiment summary** and load the published
`summary.json` to inspect the 120 records and filter by model, target and atom
count. For the four-corner comparison, choose **Four-state scientific results**
and load `stress-conventions.json`. Select the program and stress measure.
The table shows A--D, both routes, the interaction and untrimmed volume
fractions with their saved parent-level intervals.

## Reproduction

Commit the protocol and collector before production. The collector expects
the identified copper tables in the [LAMMPS source checkout](installation.md#checks-without-extras),
the two earlier complete copper archives, and a compatible LAMMPS executable.
Run from the engine root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.copper_response \
  --out build/copper-response --lmp build/reference-extra/lmp --workers 8
python -m benchmarks.copper_response_analysis \
  --data build/copper-response --oracle build/reference-extra/lmp
python -m benchmarks.copper_stress_conventions \
  --out build/copper-stress-conventions.json
```

Use the project's NumPy environment. Existing output requires `--resume`,
which checks the protocol, collector, runtime, prior analyses, potential
tables, and source executable. An incomplete case is not silently overwritten.
Check `collection.json` for failures and retain failure records before any
explicit retry. Do not replace either earlier copper archive.

Only after all 120 pairs and 72 static configurations pass, copy the
stress report to `benchmarks/results/copper-response/stress-conventions.json`
and publish the complete new cohort:

```bash
python -m benchmarks.publish_copper_response \
  --source build/copper-response --dest benchmarks/results/copper-response
python ../../papers/generate_copper_response.py
python -m unittest tests.test_copper_response -v
```

The publisher refuses to replace an existing observation manifest. For an
already published archive use `--verify` instead of `--source`. This repeats
original-byte checks and exact analysis from retained observations; no MD
is rerun. Figure regeneration requires Matplotlib as well as NumPy.

The additional static diagnosis uses the published source-oracle results
to select configurations; its design is explicitly post hoc:

```bash
python -m benchmarks.copper_curvature_diagnostic \
  --out build/copper-curvature-check --lmp build/reference-extra/lmp
python -m benchmarks.verify_copper_curvature --out build/copper-curvature-check
```

The second command recomputes static derivatives and reparses retained
source energies without running LAMMPS or dynamics. Use a fresh output
directory for the first command. The paper generator
[figure generator](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/generate_copper_curvature.py) uses the verified published diagnostic.
