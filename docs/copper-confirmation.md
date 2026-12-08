# Copper temperature and volume confirmation

The frozen design in `benchmarks/protocols/copper-confirmation-protocol.json` tests how much
the isothermal response of FCC copper changes with temperature at fixed volume,
and how much changes when the material expands. It uses the existing
`Cu_u3.eam` potential; this is a simulation study of that model.

The [reverse-path and convergence follow-up](copper-path.md) extends this
frozen cohort without replacing its observations. It measures the alternate
path, loaded reference pressures and shear robustness across size and model.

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
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam
python -m benchmarks.copper_confirmation pilot --out build/copper-confirmation-pilot \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 6
python -m benchmarks.copper_confirmation npt --out build/copper-confirmation \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 16
python -m benchmarks.copper_confirmation nvt --out build/copper-confirmation \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 16 --resume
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

## Completed material response

The complete cohort retains 396 native and 396 source trajectories, or
19.776 ns per implementation. All eight independent parents contribute to
each condition; the secondary strain and coordinate recordings do not add
replicas. The 864-atom native logarithmic expansion is
17.556 [17.493, 17.618] x 10^-6/K. The matching-temperature NIST coefficient
is 17.827 x 10^-6/K. The native point is about 1.52% lower; its interval
represents replica sampling, not combined experimental and model uncertainty.

At 864 atoms, the native contrasts are:

| Response | Heating at V300 (GPa) | Dilation at 600 K (GPa) | Total change (GPa) |
| --- | --- | --- | --- |
| C11 | -4.149 [-4.210, -4.087] | -10.034 [-10.143, -9.925] | -14.183 [-14.277, -14.089] |
| C12 | 0.009 [-0.042, 0.059] | -8.342 [-8.429, -8.255] | -8.333 [-8.408, -8.259] |
| C44 | -3.106 [-3.158, -3.054] | -4.092 [-4.153, -4.031] | -7.198 [-7.234, -7.162] |
| B | -1.377 [-1.408, -1.346] | -8.911 [-8.979, -8.842] | -10.288 [-10.353, -10.222] |

Dilation supplies 0.568 [0.561, 0.576] of shear softening along this path,
compared with about 0.707 for C11 and 0.866 for B. The C12 fixed-volume
interval spans zero; it does not prove an exactly zero temperature effect.
The warm-at-cold-volume state can carry prestress, so these are Cauchy-stress
tangents at the specified states rather than unstressed energy Hessians.
The [article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-elasticity.pdf) and
[Supporting Information](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-confirmation-si.pdf) retain both
implementations, every component, size/window/strain sensitivity and all controls.

The smallest cell retains window sensitivity: its late-minus-early C44
changes are 0.080 [0.028, 0.131] GPa at 300 K and
0.213 [0.030, 0.395] GPa at 600 K. Two unadjusted paired native-minus-source
component intervals exclude zero: C11 at 108 atoms/300 K is
0.216 [0.096, 0.336] GPa, and C44 at 256 atoms/300 K is
-0.037 [-0.063, -0.011] GPa. These long-window observations remain visible;
short deterministic agreement does not establish ensemble equivalence or
isolate their cause. No multiple-comparison-adjusted inference is made.

Four native movies replay the prespecified 864-atom recordings: 300-K and
600-K NPT parents, a 600-K shear branch at its own mean volume, and the
corresponding warm-at-cold-volume branch. The latter two are separately
labeled V600 and V300. Every saved frame is shown: 321 NPT or 241 NVT frames,
with physical times from 0 to 64 or 48 ps. Playback at 16 frames/s takes
20.06 or 15.06 seconds; it is not the simulated timescale. The structural
figure describes these selected recordings, without independent-replica
intervals or a defect classification.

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
The protocol defines the comparison; the completed observations and verification
records supply the reported results.

## Analysis, controls and publication

After both complete collections succeed, run the conservative-dynamics and
serial performance controls. They require the original runtime, executable,
potential and parent phases. Timings run after production on one pinned,
unreserved CPU; keep all repeats and alternate engine order.

```sh
python -m benchmarks.copper_confirmation_controls timestep \
  --data build/copper-confirmation --out build/copper-confirmation-controls/timestep \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam
python -m benchmarks.copper_confirmation_controls timing \
  --data build/copper-confirmation --out build/copper-confirmation-controls/timing \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam
python -m benchmarks.copper_confirmation_controls backend \
  --data build/copper-confirmation --out build/copper-confirmation-controls/backend \
  --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam
python -m benchmarks.copper_confirmation_analysis --data build/copper-confirmation
```

The analysis requires every planned successful case and verifies its original
files. It keeps detailed case diagnostics in lossless compressed JSON and
reports group estimates separately. Native parents supply the common strain
cells in both engines; temperature groups are independent, while the cold
and warm-at-cold-volume responses retain their common parent covariance.

The preserved all-3N default regression is generated with the original study's
first declared case. From a checkout with NumPy and the two local inputs:

```python
import json
from pathlib import Path
from benchmarks import copper_temperature as previous
from benchmarks.reference_paths import lammps_potentials
from matterweave import EAM

settings = json.loads(previous.PROTOCOL.read_text())
case = previous.cases(settings)[0]
potential = lammps_potentials() / "Cu_u3.eam"
lmp = Path("build/reference-extra/lmp").resolve()
previous.short_control(Path("build/copper-default-regression"),
    previous.initial(case, settings), EAM.from_funcfl(potential, element="Cu"),
    case, settings, lmp, potential)
```

With the GUI's optional media dependencies available, curate all scalar
records, native final checkpoints, original inputs, controls and four native
coordinate movies into a new archive:

```sh
python -m benchmarks.publish_copper_confirmation publish \
  --data build/copper-confirmation --out build/copper-confirmation-curated \
  --controls build/copper-confirmation-controls --momentum build/copper-momentum-confirmed \
  --legacy build/copper-default-regression/comparison.json
python -m benchmarks.publish_copper_confirmation verify \
  --out build/copper-confirmation-curated
python ../../papers/generate_copper_confirmation.py --data build/copper-confirmation-curated
```

Initial JSON, source data files and console screens are losslessly compressed;
the original receipts apply to their decompressed bytes. Every scalar row and
all native final phases are retained. Large force-coordinate dumps from the
short implementation gates remain local with their hashes recorded. The
archived source inputs preserve their original paths; the collectors accept
local executable and potential paths when repeating the study.

The figure generator checks observations and analysis helpers before deriving
tables, numerical prose and figures. A secondary structural check of the four
preselected recordings counts neighbors inside 3.1 angstrom and measures
normalized reciprocal-cell density peaks. Its ideal-FCC and deformation
controls are in `benchmarks/test_copper_structure.py`. These are descriptive
coordinate checks, without independent-replica intervals or a complete defect
classification. Their full time series remains available alongside the figures.

Published observations and movies are under
`benchmarks/results/copper-confirmation/`; repeat collections use fresh build
folders so the published archive stays available. Full observations and movies
are repository evidence. The installed wheel
contains the simulation engine; it does not include the complete raw archive.
