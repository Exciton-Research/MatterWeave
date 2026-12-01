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
conditional sensitivity measurements, not 24 independent replicas. Changing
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
python3 paper/generate_copper_path.py --data build/path-published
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
