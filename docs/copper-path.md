# Copper convergence and the reverse temperature-volume path

The frozen design in `paper/copper-path-protocol.json` specifies 544 matched
native/LAMMPS case pairs, or 39.680 ns per implementation. It follows the
[eight-parent copper study](copper-confirmation.md). The original observations,
including small-cell window shifts and component differences between programs,
remain available without replacement or retrospective exclusions.

## Questions and controls

| Question | Registered comparison |
| --- | --- |
| Do longer windows change the response? | 96-ps strain runs; primary [32,96) ps versus the original [16,48) ps |
| Is the result sensitive to timestep? | 1 fs versus 2 fs, with the same parent reference cells |
| Is it sensitive to bath coupling? | 0.2-ps versus 0.1-ps damping at 2 fs |
| Does the volume partition depend on path? | Add 300-K branches at the original 600-K reference volumes |
| How much pressure accompanies fixed-volume heating? | Unstrained NVT at all four temperature-volume corners |
| Does the shear result persist across size and potential? | Fresh 1372-atom universal-3 cells and 864-atom Mishin EAM1 cells |

The convergence study targets C11/C12 at 108 atoms and 300 K, and C44 at
108 atoms/300 K, 108 atoms/600 K and 256 atoms/300 K. Three numerical profiles
use the original eight parent preparations and branch bath seeds. These are
conditional sensitivity measurements, not 24 independent replicas. The 80
long2 runs reproduce every original scalar value in both engines
exactly over their replayed prefixes. The additional windows extend
those same trajectories. Changing
timestep changes the number of random draws per physical time; equal seeds
do not imply coupled Brownian paths.

Separate 128-ps NPT runs at 108 atoms and both temperatures retain the
original initializations and use [32,128) ps. They diagnose temperature and
lattice sampling. Their cells do not replace the original strain-reference
cells, so the strain sensitivity holds volume preparation fixed.

The larger-cell and second-potential campaigns each use eight fresh parents
at both temperatures. NPT lasts 64 ps with primary [16,64) ps; NVT lasts
48 ps with primary [16,48) ps. These campaigns measure shear and unstrained
pressure, rather than every tensor component. Both use their own native
NPT parents to define the common source/native branch cells. Reference
volume is `(side*mean(a))^3`, not `mean(V)`.

## Both paths and shared uncertainty

Let A=C(300 K,V300), B=C(600 K,V300), C=C(600 K,V600), and D=C(300 K,V600).
The original route heats at V300, then dilates at 600 K: B-A and C-B.
The reverse route dilates at 300 K, then heats at V600: D-A and C-D.
Their total is always C-A. Their interaction is A-B+C-D, which measures
how either contribution changes along the alternative route.

A and B share cold parents; C and D share warm parents. The two parent
groups are independent. Both covariance blocks enter every contrast and
ratio, so each path's summed variance agrees with the direct total variance.
Volume fractions use joint delta-method uncertainty and are withheld when
the total interval includes zero. Fractions are never clipped to [0,1].
Uncertainty is approximate pointwise Student uncertainty with seven degrees
of freedom, without calibrated or simultaneous coverage.

Unstrained cells need not be unstressed. The pressure controls report the
scalar and all six tensor components directly. Elastic responses remain
Cauchy-stress tangents at their specified states, including possible
prestress; no unstressed energy-Hessian or phonon interpretation is imposed.

## Measured reverse path in the original model

The original 864-atom universal-3 cohort gives the following native
estimates. Each interval uses eight independent parents, with the two
shared-parent covariance blocks retained.

| Response | Original volume fraction | Reverse volume fraction | Interaction (GPa) |
| --- | --- | --- | --- |
| C11 | 0.707 [0.703, 0.712] | 0.693 [0.689, 0.696] | -0.210 [-0.297, -0.123] |
| C12 | 1.001 [0.995, 1.007] | 0.975 [0.969, 0.982] | -0.214 [-0.291, -0.137] |
| C44 | 0.568 [0.561, 0.576] | 0.568 [0.563, 0.573] | -0.003 [-0.070, 0.065] |
| B | 0.866 [0.863, 0.869] | 0.845 [0.841, 0.849] | -0.216 [-0.270, -0.162] |

Shear gives nearly the same volume share along both routes; its interaction
interval includes zero. C11, C12 and bulk interactions are small but resolved
at the reported pointwise precision. For C12, heating at the expanded volume
gives -0.205 [-0.264, -0.147] GPa, whereas the cold-volume temperature contrast was
unresolved. An unresolved shear interaction does not prove exact separability.

The unstrained pressure controls identify the actual reference loads:

| Corner | Temperature (K) | Reference volume | Native pressure (GPa) |
| --- | --- | --- | --- |
| A | 300 | V300 | 0.002 [-0.002, 0.006] |
| B | 600 | V300 | 1.930 [1.923, 1.937] |
| C | 600 | V600 | -0.006 [-0.014, 0.003] |
| D | 300 | V600 | -1.954 [-1.961, -1.947] |

Fixed-volume heating produces compression and cooling at the warm volume
produces tension. A and C pressure intervals include zero over these NVT
windows. These measurements support interpreting the intermediates as loaded
Cauchy-stress reference states; they do not supply a Born/fluctuation
decomposition or an unstressed energy-Hessian conversion.

## Measured conditional convergence

The native paired stiffness shifts are:

| N / T / response | Long2-old (GPa) | Fine1-long2 (GPa) | Weak2-long2 (GPa) |
| --- | --- | --- | --- |
| 108 / 300 K / C11 | -0.036 [-0.130, 0.059] | -0.015 [-0.137, 0.108] | 0.071 [-0.047, 0.189] |
| 108 / 300 K / C12 | 0.017 [-0.046, 0.079] | 0.004 [-0.058, 0.065] | 0.044 [-0.060, 0.148] |
| 108 / 300 K / C44 | 0.008 [-0.043, 0.058] | 0.013 [-0.036, 0.062] | 0.016 [-0.019, 0.052] |
| 108 / 600 K / C44 | 0.013 [-0.080, 0.107] | -0.039 [-0.090, 0.013] | -0.041 [-0.096, 0.013] |
| 256 / 300 K / C44 | 0.016 [-0.023, 0.054] | 0.003 [-0.026, 0.033] | 0.005 [-0.026, 0.036] |

These native shifts and all five native long2 half-window intervals include
zero. They leave sensitivity to the selected changes unresolved; they do not
establish equilibration or a zero-timestep limit. Source C11/C12 at 108 atoms
and 300 K retain resolved window and late-minus-early shifts, as reported
in the supporting information.

The two original resolved component gaps become unresolved in long2:
C11 at 108 atoms/300 K and C44 at 256 atoms/300 K. A different gap remains
resolved: 108-atom/600-K C44 is 0.084 [0.014, 0.155] GPa higher in the native
long2 run. That interval includes zero in fine1 and weak2. The pattern remains
visible without a claim of simultaneous coverage or global engine equivalence.

All twelve longer NPT internal-temperature intervals include the target.
The source long2 300-K pressure retains a small resolved offset of
0.000295 [0.000081, 0.000510] GPa. All profiles and pressure estimates remain
in the archive. Longer NPT volumes do not replace the original strain cells,
so this is a conditional test of sampling and integration at fixed preparation.

## Shear robustness across size and potential

Complete eight-parent estimates for both routes are:

| Model / atoms | Engine | Original volume fraction | Reverse volume fraction | Interaction (GPa) |
| --- | --- | --- | --- | --- |
| Universal-3 / 864 | Native | 0.568 [0.561, 0.576] | 0.568 [0.563, 0.573] | -0.003 [-0.070, 0.065] |
| Universal-3 / 864 | LAMMPS | 0.573 [0.567, 0.579] | 0.567 [0.562, 0.571] | -0.047 [-0.107, 0.013] |
| Universal-3 / 1372 | Native | 0.571 [0.568, 0.575] | 0.566 [0.563, 0.569] | -0.038 [-0.078, 0.001] |
| Universal-3 / 1372 | LAMMPS | 0.569 [0.565, 0.573] | 0.567 [0.564, 0.569] | -0.016 [-0.055, 0.022] |
| Mishin EAM1 / 864 | Native | 0.639 [0.635, 0.643] | 0.569 [0.566, 0.572] | -0.470 [-0.509, -0.432] |
| Mishin EAM1 / 864 | LAMMPS | 0.640 [0.633, 0.646] | 0.569 [0.565, 0.572] | -0.480 [-0.534, -0.426] |

Both larger-cell native fraction intervals overlap their corresponding
original 864-atom estimates. The larger-cell shear interaction interval
includes zero. For this larger universal-3 cell, shear path dependence
remains unresolved at that precision; this does not establish size
independence or exact separability.
Each potential uses its own prepared reference cells. Changing potential
changes the sampled configurations, absolute geometry and expansion as well
as the response at a fixed volume.

The Mishin native shear interaction is -0.470 [-0.509, -0.432] GPa. Its interval excludes zero. The full state values and both engines remain in the article and supporting tables.

All added paths retain parent-paired late [32,48) minus early [16,32) ps diagnostics. Neither half is an independent replica. The following pointwise intervals exclude zero:

- Mishin EAM1 / 864, 600 K/V600, C44, LAMMPS: 0.044 [0.011, 0.077] GPa.

Nominal zero-pressure preparation does not force every NVT endpoint to zero. Resolved residual endpoint loads are retained:

- Universal-3 / 1372, 600 K/V600, LAMMPS: -0.003689 [-0.006810, -0.000568] GPa.

These are approximate pointwise intervals across correlated comparisons,
without simultaneous coverage or combined model/experimental uncertainty.
The [material article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-elasticity.pdf),
[supporting information](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-confirmation-si.pdf) and
[complete archive guide](../benchmarks/results/copper-path/README.md)
retain the state values, both implementations and every registered case.

## Reference preparation across models

Secondary postprocessing of the required fresh NPT parents gives:

| Model / cell | Native logarithmic expansion (10^-6/K) | Source logarithmic expansion (10^-6/K) |
| --- | --- | --- |
| Universal-3 / 1372 atoms | 17.541 [17.501, 17.581] | 17.526 [17.485, 17.568] |
| Mishin EAM1 / 864 atoms | 17.153 [17.106, 17.200] | 17.107 [17.061, 17.153] |

Each estimate uses eight fresh parents at each temperature and [16,64) ps
lattice means. This is additional context from the required preparations,
with no new runs or changes to the primary shear estimands. The larger
universal-3 coefficient is consistent with the original 864-atom estimate.
Both native intervals lie below the 17.827 x 10^-6/K certificate point.
These are sampling intervals, without combined experimental/model uncertainty.

The prepared zero-pressure cells belong to each model. Relative expansion
and absolute reference geometry answer different questions, and changing
potential also changes the response at a fixed reference volume.

## Inspect with the desktop

In MatterWeave GUI, choose **Experiments**, then **Open experiment summary...**
and open the published `benchmarks/results/copper-path/summary.json`.
The index contains one native saved result for each of the 544 matched case
pairs. Source observations remain in each case's `lammps/` directory.

To compare timestep conditions, select a 256-atom, 300-K positive-shear run
and choose **Open selected run**. This loads its units, declared window and
all numeric observables. In **Measurements**, select `pxy`. Return to
**Experiments**, select the eight `long2` and eight `fine1` positive-shear
runs at that same size and temperature, then choose
**Compare paired conditions (4-16 runs)**.

The comparison matches their eight explicit parent identities and uses
[32,96) ps at the common 0.05-ps observation cadence. Timesteps differ
(2 fs and 1 fs); the physical windows agree. Read the caption for the A/B
direction. The plotted values are paired pressure-tensor run means, not
elastic constants. The study analysis combines both strain signs to obtain
C44 and its parent-level uncertainty.

Unstrained pressure controls at 300 K and 600 K with V300 provide another
eight-parent comparison over [16,48) ps. Recordings and the two exported
movies show physical time explicitly; displayed movie seconds are separate
from the 48-ps trajectories.

## Reproduce

Use a Git checkout with the arrays extra, a local MANYBODY-enabled LAMMPS
executable and the exact two potential files identified by the protocol.
The original `benchmarks/results/copper-confirmation` archive is required.
Collectors check committed definitions, runtime hashes and original receipts.

```sh
python3 -m benchmarks.copper_path gates --out build/path-gates --lmp build/reference-extra/lmp
python3 -m benchmarks.copper_path primary --out build/path-study --lmp build/reference-extra/lmp
python3 -m benchmarks.copper_path robust_roots --out build/path-study --lmp build/reference-extra/lmp --resume
python3 -m benchmarks.copper_path robust_branches --out build/path-study --lmp build/reference-extra/lmp --resume
python3 -m benchmarks.copper_path_analysis --data build/path-study
python3 -m benchmarks.publish_copper_path publish --data build/path-study --gates build/path-gates --out build/path-published
python3 -m benchmarks.publish_copper_path verify --out build/path-published
python3 ../../papers/generate_copper_path.py --data build/path-published
```

Inspect the eight deterministic source gates before production. They cover
both temperatures and Nose-Hoover NVT/NPT in the larger cell and second
potential, with a 1e-8 absolute field bound and exact native restart checks.
Use fresh output directories. Resume verifies completed cases; failed cases
retain their original inputs and cannot be replaced by a favorable seed.
Resume in the producing Python/NumPy environment recorded in the metadata.

Every scalar row and native final checkpoint is retained. Data and console
screens are losslessly compressed; original receipts apply after decompression.
The two recorded movies include every saved frame, with physical-time labels
and distinct reference-volume labels. They illustrate motion without
certifying equilibration, defects, or material accuracy.

The collector and analysis require complete declared cohorts. Diagnostics,
software agreement, reference-volume choices and model discrepancy answer
separate questions. Two potentials and a larger periodic cell still do not
establish a unique partition, a thermodynamic limit or general copper accuracy.
