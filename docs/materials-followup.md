# Fixed material precision and refined-salt follow-up

This follow-up retains the preceding 92-trajectory campaign and every
inconclusive or failed comparison as a separate cohort. Parameters and
stopping rules are fixed before collection in the
[fresh precision protocol](../benchmarks/materials-precision-protocol.json)
and [salt thermal protocol](../benchmarks/materials-salt-thermal-protocol.json).

| Cohort | States and seed groups | Sampling window | Count |
| --- | --- | --- | --- |
| Fresh argon-scaled fluid | 108 atoms, 89.85/119.8 K, 16 fresh groups | [50,250) ps | 32 |
| Fresh eight-bead melts | 64/512 beads, reduced temperature 0.8, 16 fresh groups | [1000,2000) tau | 32 |
| Fresh SW silicon | 64/216 atoms, 295.65/900 K, four fresh groups | [10,30) ps | 16 |
| Refined NaCl continuations | All 16 original salt endpoints, both sizes/temperatures | [4,12) ps after restart | 16 |

The fresh groups use seeds 202612081-202612096, with the first four for
silicon. Argon and polymer use pointwise Student intervals with 15 degrees
of freedom. Silicon and the salt continuations use three degrees of freedom.
Size contrasts retain the envelope of independent-group and paired-seed
intervals. The original argon pressure/energy and polymer window/size margins
remain unchanged. Zero inclusion alone does not establish equivalence.
Every outcome is reported after its complete fixed cohort; there is no
optional stopping or pooling with the preceding observations.

The protocol copies retain unchanged model and helper tables for families
and controls that are not rerun here. The `design` fields and environment
job lists identify the actual collected cases. Inherited inactive entries
do not add trajectories. The preserved reference file's four-group context
describes the preceding campaign; the new precision intervals use the
sixteen/four-group counts above. External reference uncertainties are unchanged.
The original analytic LJ check evaluates the force-shifted law at 1.3 sigma;
its legacy protocol label does not denote a pair-minimum or cutoff evaluation.

The silicon diagnostics additionally declare practical bounds of 1% of the
temperature target and 100 bar for pressure. These assess the finite-window
bath variables; they are not experimental model-accuracy tolerances.
Measured temperatures and pressures remain available regardless of outcome.

Salt continuation meshes are 72^3/96^3 at alpha 0.6/A, order five, exactly
the doubled meshes that passed the preceding short source controls. The
physical potential, 9 A cutoff and pressure targets are unchanged. Saved
positions, velocities and cells are preserved; piston and thermostat chains
are reset without rescaling velocities. The 16 continuations add zero new
independent native parents. Their [4,12) ps window corresponds to original
parent age [12,20) ps. They are actual refined thermal runs, separately from
the earlier short numerical-control branches.

Longer independent LAMMPS calculations use four fresh source seed groups,
both sizes and temperatures and both original/doubled meshes: 32 source
trajectories. A 2 ps hot preparation precedes 40 ps NPT sampling, with the
primary window [10,40) ps. Source seed groups and native parent groups are
reported separately. The source-grid density margin is 0.02 g/cm3. No
parameter is fitted to the experimental NaCl density correlation.

The collection driver supplies the new immutable protocol paths to the
unchanged original collector in each worker process. A separate environment
record hashes the driver, original collector, inputs and all 310 physics
modules. The original program files and published evidence are preserved.

With the array extra and the pinned silicon parameter file, run from the
engine checkout into a new output directory:

```bash
python -m benchmarks.materials_followup \
  --out build/materials-followup/production \
  --parents build/materials-campaign/production \
  --si-potential ../potentials/Si.sw --workers 12
```

The parent directory must contain all sixteen original salt checkpoints.
The evidence selection retains all sixteen initial salt checkpoints and
all 96 native final checkpoints. It retains every scalar/RDF trace and
summary, four native coordinate histories and all 32 source histories,
inputs, console outputs and structural records. Unselected native
coordinates remain local and can be regenerated. Original data are never
overwritten by the follow-up.

Run the independent source cohort with a LAMMPS executable that includes
KSPACE, MANYBODY, MOLECULE and EXTRA-PAIR:

```bash
python -m benchmarks.materials_source_followup \
  --out build/materials-followup/source --lmp /path/to/lmp --workers 4
python -m benchmarks.materials_followup_controls \
  --production build/materials-followup/production \
  --out build/materials-followup/controls --lmp /path/to/lmp \
  --si-potential ../potentials/Si.sw
```

The source seeds are 202612101-202612104. Shared source seeds across
grid/temperature branches do not multiply the independent group count.
Retained scheduling records identify twelve already fixed late-queue source
cases collected on four additional spare workers. The unchanged collector
and job inputs are reused; the main queue verifies and reuses their complete
records. This adds no trajectories or independent seed groups.
A subsequent private-output backfill uses the same spare workers for the
remaining twelve fixed queued cases. Complete outputs are supplied while
the main queue remains safely behind. In-progress files are never replaced;
any full duplicate replays stay local and add no independent seed groups.
The retained scheduling/completion records identify the actual case status.
After source backfill, the same four spare workers collect the sixteen
already fixed 64-bead melt cases. Native scheduling records identify this
work separately from the original twelve-worker dispatcher. The frozen
native collector and all seed groups, windows and model parameters remain
unchanged. Complete private records are supplied only while enough earlier
jobs remain to keep the main queue safely behind.
The same spare capacity then collects the thirty-two already fixed fluid
cases while the earlier long silicon jobs run. Fluid scheduling and replay
records remain separate. This changes neither the 96-case native design
nor the sixteen seed groups per fluid state.
The hot stage must disorder the original rocksalt, and every step enforces
a cell face above twice the cutoff. Source structural statistics use 30
primary frames per trajectory. The first-seed final endpoint guards use
the original force, energy, independent derivative and NVE tolerances at
both timesteps. Their seven selected parent states add no thermal replicas.

Publish only complete fixed cohorts into a new directory, then regenerate
the outcome-bound article and results guide:

```bash
python -m benchmarks.publish_materials_followup \
  --native build/materials-followup/production \
  --source build/materials-followup/source \
  --parents build/materials-campaign/production \
  --controls build/materials-followup/controls \
  --out benchmarks/results/materials-followup
python paper/generate_materials_followup.py
tectonic --keep-logs paper/materials-followup.tex
python devtools/materials_followup_media.py --out docs/media/materials-followup
python paper/verify_materials_followup.py
```

Reanalysis from the published evidence does not need to rerun dynamics:

```bash
python -m benchmarks.publish_materials_followup \
  --data benchmarks/results/materials-followup \
  --out build/materials-followup-reanalysis
```

An archived checkout also contains the original salt restart checkpoints:
use `benchmarks/results/materials-followup/initial-native-parents` for
`--parents` when rerunning the native cohort into a new output folder.
Use `benchmarks/results/materials-followup/inputs/Si.sw` for
`--si-potential`; its digest is checked against the fixed protocol.
The source executable is identified by its SHA256 in the collection
environment and version in the retained console output; rebuilding another version may change floating-point
trajectories. The source coordinate dumps are compressed without changing
their original decompressed byte identities.

The [reference build record](../benchmarks/materials-followup-reference-build.json)
identifies LAMMPS 13 Nov 2026, source revision, compiler, double-precision
KISS FFT and the exact executable digest. This pre-existing validation build
contains a two-assignment granular region-wall contact-history patch,
retained with the evidence. That fix is not invoked in any material
trajectory here; the patch changes no pair, bonded, electrostatic or NPT
routine used in this follow-up.

The four targeted fresh comparisons retain the original margins. Eighteen
additional declared diagnostics retain fluid energy checks, silicon bath
bounds, native salt density-window bounds and source density-grid bounds.
All 22 outcomes are reported pointwise, without familywise error control.
Experimental reference uncertainty remains separate. Native versus source
uses independent seed intervals and different preparations/windows; it is
not a pure engine-effect estimate. The native parent-to-continuation
contrast changes age and mesh together. Only the separately controlled
source grid branches address that grid comparison.

The supplementary [literature record](../benchmarks/materials-followup-literature.json)
corrects the earlier frozen reference file's informal Janz `et al.` label
to the single author G. J. Janz, without changing its density correlation.
It also records qualitative historical pair-model context. No parameter
is fitted to remove the physical density error, and no microscopic cause
is inferred from source agreement alone.
