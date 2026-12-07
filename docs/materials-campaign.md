# Fresh material studies and sampling follow-ups

This fixed campaign studies argon-scaled fluid, crystalline silicon and molten
NaCl, and collects fresh water and short-chain polymer preparations. It is
separate from the earlier [additional-system study](system-expansion-results.md).
The [protocol](../benchmarks/materials-campaign-protocol.json) fixes parameters,
seeds, windows, comparisons and practical margins before collection. The
[reference records](../benchmarks/materials-campaign-references.json) distinguish
published simulation data, experiments, parameter tables and their uncertainties.
Cost, initialization and file-output pilots are excluded from scientific results.

| Family | Base sizes | Temperatures | Primary sampling window | Ensemble |
| --- | --- | --- | --- | --- |
| Argon-scaled LFS LJ | 108, 256 atoms | 89.85, 119.8 K | [20,100) ps | NVT, rho*=0.8 |
| SW silicon | 64, 216 atoms | 295.65, 900 K | [2,6) ps | NPT, zero pressure |
| Tosi-Fumi NaCl | 216, 512 ions | 1083, 1300 K | [3,8) ps | NPT, 1 bar |
| Refined rigid water | 64, 125 molecules | 300, 350 K | [2,8) ps | NVT, 1 g/cm3 |
| Eight-bead polymer melts | 64, 512 beads | 0.8, 1.2 reduced | [500,1000) tau | NVT, rho*=0.85 |

Four independent seed groups support each state. Temperatures share the
seed-specific preparation; water cutoff branches also share initial states.
These paired branches must not be counted as additional independent replicas.
There are 80 base trajectories, eight paired 125-molecule water cutoff branches,
and four larger 216-molecule water trajectories at 300 K: 92 thermal runs.

## Models and preparation

Argon uses epsilon/kB = 119.8 K, sigma = 3.405 A and mass 39.948 amu. The
interaction is explicitly force-shifted at 2.5 sigma. A 4 ps hot stage at
239.6 K disorders the starting FCC lattice before the production thermostat
is initialized. The long primary window follows a further 20 ps preparation.
The matched external benchmark is NIST's LFS LJ equation of state at reduced
density 0.8 and temperatures 0.75 and 1.00. NIST uses 10000 particles and a
much longer trajectory. Its model reference is distinct from an experimental
argon equation of state, and finite-cell differences remain measurable.

Silicon uses the original Stillinger-Weber `Si.sw` coefficients, pinned by
SHA256 in the protocol, with mass 28.0855 amu and initial diamond lattice
5.4309 A. Three-element thermostat and piston chains control temperature
and zero pressure. Its lower temperature matches the 22.5 C reference
temperature of CODATA's silicon lattice parameter. The zero-temperature
model scan and the finite-temperature experimental comparison are kept
separate. Tetrahedral order uses the four nearest neighbors; coordination
counts neighbors within 3 A.

NaCl uses the complete Born-Mayer-Huggins law
`A*exp((sigma-r)/rho) - C/r^6 + D/r^8`, with the signed D values from
Table I of Shah et al. (2023), unit charges and masses 22.98977/35.453 amu.
The short-range energy is shifted at 9 A, with no dispersion tail correction.
PPPM uses alpha 0.6/A, order five and meshes 36^3/48^3. The parameter-source
paper uses a different electrostatic approximation; its predicted properties
are not treated as matched-Hamiltonian reference values. A 2 ps, 2500 K NVT
stage melts the initial rocksalt at density 1.5 g/cm3. Its final number-density
Bragg order must fall below the fixed 0.1 preparation bound. Velocities are
then rescaled to target temperature and fresh NPT chains are initialized.
The NPT density is a prediction, rather than a supplied final value. Opposite
ion coordination uses a fixed 3.8 A radius. The Janz calibration correlation
provides an ambient-pressure density comparison within its 1080-1300 K range.
Finite cells, cutoffs and classical potential error remain distinct from
the historical calibration accuracy.

Water retains the earlier SPC/E charges, masses, geometry and shifted O-O LJ
definition, with fresh seeds and Haar-random molecular orientations. It now
uses alpha 0.6/A, mesh 32^3/40^3, and order five in actual thermal sampling.
Paired 125-molecule branches change the LJ/electrostatic cutoff from 6 to
7.5 A at both temperatures. A 216-molecule state at 300 K uses 7.5 A and
mesh 48^3 for a size comparison at the longer cutoff. The shifted LJ,
omitted dispersion tail and omitted constant polarization energy still
define a finite-cutoff model. This comparison does not certify bulk water
or eliminate all cutoff dependence.

Polymer parameters retain WCA/FENE connectivity, density 0.85 and eight beads
per chain. Legal exchanges of equal-length chain tails randomize the initial
lattice paths while preserving occupancy and bond lengths. Independent
small positional jitter and velocities follow. This construction is an
initialization procedure, not an equilibrium sampler. The fresh 500-1000 tau
window is fixed independently of its outcomes. Chain shapes are measured
after unwrapping each connected chain, rather than wrapping individual beads.

All initial velocities have zero mass-weighted center velocity and target
kinetic temperature. Three COM degrees are subtracted once; rigid water
also excludes three distance constraints per molecule. There are no
subsequent momentum resets. Dynamics use unwrapped coordinates. NPT motion
subtracts affine cell dilation before reporting displacement. No diffusion
coefficient or phase-transition temperature is fitted.

## Uncertainty and declared checks

The statistical unit is the seed group within a state. Four-parent means
use pointwise Student t intervals with three degrees of freedom. Temperature,
cutoff and window contrasts pair the parents. Size contrasts use independent
group standard errors and the conservative same t multiplier. These
exploratory intervals have no multiple-comparison correction.

An [additional analysis record](../benchmarks/materials-analysis-protocol.json),
fixed before computing the new size contrasts, addresses shared seeds across
sizes. It retains the declared independent-group interval and adds a paired
seed sensitivity interval. Practical size checks require the envelope of both
intervals to lie inside the margin. This conservative clarification leaves
all collection parameters and original intervals unchanged.

Practical checks require the entire interval to fall inside both bounds.
The large-polymer early/late Rg^2 margin is 0.05 sigma^2; its size-comparison
margin is 0.10 sigma^2. These are about 3% and 6% of the earlier planning
gyration values, fixed before this collection. Water comparisons use margins
0.05 directed hydrogen bonds per molecule and 0.20 O neighbors. Argon's
reference pressure/energy margins are 0.08 and 0.03 in reduced units.
An interval containing zero does not establish practical equivalence.
Every failed or inconclusive comparison remains reported.

Numerical controls include matched LAMMPS forces, energies and trajectories,
NPT checks for Si/NaCl, paired-timestep NVE branches, independent atomic
energy derivatives, electrostatic mesh refinement, a silicon energy-volume
scan, an ionic-crystal scan and the analytic NaCl Madelung energy. They are
separate from the thermal parents and physical-reference comparisons.
Every frame must satisfy the minimum-image cutoff condition. Water also
retains explicit rigid-distance error checks.

The protocol's abbreviated static-control label says "LJ analytic pair
minimum and cutoff force". The implemented analytic pair check is at the
fixed separation `r = 1.3*sigma`, with the cutoff-shift terms included in
both energy and force. It does not measure a minimum or separately evaluate
the force at the cutoff. The retained control records the actual separation;
this description correction changes no collection setting or margin.

## Reproduction

A separate [salt numerical-refinement record](../benchmarks/materials-salt-refinement-protocol.json)
retains the original failed force comparisons and fixes one doubled-mesh
follow-up at the same two endpoint states. Native analytic mesh forces are
the derivatives of their mesh energy; LAMMPS additionally subtracts an
approximate mesh self force. The [mesh guide](mesh-electrostatics.md) documents
this convention difference. Refinement is tested with the original bounds;
it does not replace the original settings, thermal traces or density results.

From an engine source checkout with the array extra installed, supply the
pinned `Si.sw` from the
[recorded LAMMPS revision](https://raw.githubusercontent.com/lammps/lammps/06428256f980b63d014d81b9ad973a6141976a1b/potentials/Si.sw).
Use a new output directory:

```bash
python -m benchmarks.materials_campaign \
  --out build/materials-campaign/production \
  --si-potential /path/to/lammps/potentials/Si.sw --workers 12
python -m unittest tests.test_materials_campaign -v
```

Choose `--workers` for the available CPU cores; each worker runs a separate
trajectory. Per-case elapsed times describe this concurrent collection,
not an isolated kernel-throughput benchmark.

After the thermal collection finishes, run the registered numerical controls
with a compatible local LAMMPS executable. The static scans are separate:

```bash
python -m benchmarks.materials_controls \
  --production build/materials-campaign/production \
  --out build/materials-campaign/controls \
  --si-potential /path/to/lammps/potentials/Si.sw --lmp build/reference-facet-audit/lmp \
  --static-only
python -m benchmarks.materials_controls \
  --production build/materials-campaign/production \
  --out build/materials-campaign/controls \
  --si-potential /path/to/lammps/potentials/Si.sw --lmp build/reference-facet-audit/lmp
python -m benchmarks.analyze_materials_campaign \
  --data build/materials-campaign/production \
  --controls build/materials-campaign/controls \
  --out build/materials-campaign/published --publish
```

The executable path is an example local build, not a bundled binary. Build
LAMMPS out of source with KSPACE, MANYBODY, MOLECULE and EXTRA-PAIR support,
or supply an existing compatible executable. Replace both local executable
and potential paths as needed. The controls generate new source inputs for
those locations. Publication uses a new output directory and retains every
declared practical outcome; it requires all families and numerical reports.
The published repository copy is `benchmarks/results/materials-campaign`.

Reproduce the separate salt refinement from the ten published checkpoints,
using a fresh output directory and the same source executable/potential:

```bash
python -m benchmarks.materials_salt_refinement \
  --production benchmarks/results/materials-campaign \
  --original-controls benchmarks/results/materials-campaign/controls/salt.json \
  --out build/materials-campaign/refined-controls \
  --si-potential /path/to/lammps/potentials/Si.sw --lmp build/reference-facet-audit/lmp
```

The collector retains scalar and RDF CSVs, coordinates, complete checkpoints,
preparation traces, source hashes and failures. NPT coordinates use compressed
LAMMPS dumps with the cell recorded at every saved frame. Fixed-cell arrays
retain the compatibility field `elapsed_ps`; polymer values are explicitly
reduced tau. Figure regeneration requires Matplotlib. Optional publication
movies require the sibling GUI's WebGL rendering tools.

The force conventions follow LAMMPS's
[SW manual](https://docs.lammps.org/pair_sw.html), `pair_sw.cpp`,
[Born manual](https://docs.lammps.org/pair_born.html), `pair_born.cpp`,
`pair_born_coul_long.cpp`, `pair_lj_smooth_linear.cpp`, `pppm.cpp` and
`fix_nh.cpp`. Reference source is revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Analytic mesh self-force and
rounded Coulomb-constant differences are retained in the reported source
residuals instead of being hidden by a claim of identical electrostatics.
