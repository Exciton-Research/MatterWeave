# Free-energy workflows

MatterWeave provides composable alchemical pair energies, saved activation
paths, immutable perturbation observations and free-energy analysis. This
guide connects the APIs; each linked reference defines its numerical law,
source comparison and limits.

| Task | API and reference |
| --- | --- |
| Beutler LJ 12-6 | [SoftCoreLennardJones](softcore-lj.md) |
| Beutler class-2 LJ 9-6 | [SoftCoreClass2LennardJones](softcore-class2.md) |
| CHARMM energy-switched Beutler LJ | [SoftCoreCharmmLennardJones](softcore-charmm.md) |
| Cut Beutler Coulomb | [SoftCoreCoulomb](softcore-coulomb.md) |
| Screened real-space Beutler Coulomb | [SoftCoreEwaldReal](softcore-ewald-real.md) |
| Gapsys LJ 12-6 and class-2 9-6 | [GapsysLennardJones, GapsysClass2LennardJones](gapsys-lj.md) |
| Gapsys Coulomb | [GapsysCoulomb](gapsys-coulomb.md) |
| Soft-core Morse | [SoftCoreMorse](softcore-morse.md) |
| Implicit water and reciprocal composition | [TIP4PCharges](softcore-tip4p.md) |
| Held or delayed activation paths | [ActivationSchedule](activation-schedule.md) |
| Fixed-coordinate energy changes and exponential averaging | [energy_perturbation, free_energy_difference](free-energy.md) |
| BAR, TI, finite-difference TI and staged FEP | [Free-energy estimators](free-energy-estimators.md) |
| Multistate energy vectors and a native MBAR solver | [multistate_energies, multistate_free_energy](multistate.md) |
| Source-compatible vector files and unequal-count pooling | [MBARWriter, iter_mbar, read_mbar](mbar-files.md) |
| Volume-preserving test-area perturbations and tension | [test_area_perturbation, test_area_tension](test-area.md) |

## Choose the physical endpoint

For Beutler LJ/Coulomb and soft-core Morse, activation zero disables the
configured component. For the Gapsys models, activation zero is the ordinary
interaction; increasing activation grows the smoothed core. The models'
activation parameters therefore describe different physical paths.

Screened soft-core Coulomb modifies the real-space component. Separate
reciprocal, self and background terms remain as configured, using physical
charges. Match the real/reciprocal screening and dielectric conventions.
Annihilating a charged site requires an explicit charge path as well as its
real-space activation. CHARMM explicit dihedral 1-4 terms are also separate,
unsoftened interactions; they can remain active at ordinary pair activation
zero. TIP4P projects charge forces from implicit M sites while LJ remains
centered at the atoms.

Use complete explicit typed coefficients and molecular/image exclusions.
Screened molecular corrections subtract a bare soft-core charge term;
a zero molecular weight can retain a nonzero screened correction. The
individual references show where those corrections belong.

## Run and resume a path

```python
from matterweave import ActivationSchedule, SoftCoreLennardJones

pair = SoftCoreLennardJones(epsilon=.2, sigma=1.1, cutoff=3.5)
path = ActivationSchedule(pair,
    points=((0,.2), (8,.8), (20,.4), (40,1.)), every=3, after=True)
```

Pass `[path]` as the potential list. The
[point run file](../examples/activation_schedule.json) embeds that path;
[body](../examples/activation_schedule_body.json),
[image](../examples/activation_schedule_images.json) and
[water/reciprocal](../examples/activation_schedule_tip4p.json) examples
show other compositions. From the package root with NumPy installed:

```sh
PYTHONPATH=. python3 -m matterweave \
  --input examples/activation_schedule.json --backend numpy --pressure \
  --checkpoint /tmp/path-phase.npz --dump /tmp/path.yaml --dump-format yaml
PYTHONPATH=. python3 -m matterweave \
  --resume /tmp/path-phase.npz --steps 3 --pressure
```

Choose a fresh dump path: trajectory writers create files exclusively.
The checkpoint embeds the complete future path, held update phase, physical
forces, cell, bath state and rotational/protocol state where present.
Continuation does not depend on the original run file. Protocol stages
preserve the absolute activation clock when timestep or bath changes.

## Observe and estimate

`energy_perturbation(state, reference, perturbed, temperature)` evaluates
two explicit potential sequences at the same geometry, with optional
perturbed physical charges. Componentwise subtraction retains small changes
beneath large common energies. Read `delta_energy` or `log_factor` when
constructing an ensemble estimate; forming an exponential is optional.

`free_energy_difference` performs stable weighted exponential averaging.
Weights can represent explicit importance weights or volume factors;
apply each factor once. BAR consumes forward and reverse perturbation
samples and accounts for unequal sample counts. TI consumes ensemble-mean
activation derivatives on an explicit increasing parameter grid. Finite-
difference TI estimates those means from perturbation samples. None of
these functions infers equilibrium, decorrelation or statistical uncertainty.
Pair `activation_derivative` methods follow their documented raw laws. For
activation-dependent cutoff shifts or other composed terms, include every
term in the derivative of the complete energy, or use full-energy
perturbations with finite-difference TI. The TI parameter grid contains
activation values, independently of the integration-step update schedule.

The standard-library-only
[two-configuration example](../examples/free_energy_workflow.py) connects
physical pair energies to exact canonical weights, perturbation observations,
weighted FEP and TI. Its finite discrete configuration space can be summed
exactly; it is a controlled example, not a sampled fluid calculation.

```sh
PYTHONPATH=. python3 examples/free_energy_workflow.py \
  --out /tmp/free-energy-workflow.json
```

For that example, the exact partition-function difference is
`0.46342207494382087`; weighted FEP differs by about `1.1e-16`.
Doubling TI intervals from 250 to 500 reduces its trapezoidal error by
about four. The command above regenerates the complete workflow output;
the [activation-path report](../benchmarks/results/activation-schedule/README.md)
describes the accompanying source and continuation controls.

## Pool multistate samples

Evaluate every target model on every pooled configuration using
`multistate_energies`. Keep a consistent physical energy unit and temperature.
An optional common reference removes componentwise configuration-dependent
energy offsets before reduction. The MBAR solver accepts target rows by
pooled sample columns, with explicit counts for the sampled states; target
states can have zero samples.

`MBARWriter` emits source-compatible vector blocks. `read_mbar(path, window)`
retains all samples and constructs the solver matrix/counts, including unequal
window populations. Exact boundary steps belong to the previous window;
step zero belongs to the first. Reading a compatible file does not establish
whether its samples are equilibrated or independent. See the
[file example](../examples/mbar_io.py) and
[solver example](../examples/multistate.py).

For test-area calculations, `test_area_perturbation` changes two selected
lattice vectors and compensates the third to preserve volume. It holds
fractional coordinates fixed and reevaluates neighbors. Convert sampled
work to tension with an explicit area change and interface count using
`test_area_tension`; the [test-area reference](test-area.md) defines tilted
face geometry and source differences.

## Coverage boundary

The APIs above implement these numerical workflows and their documented
compositions. They do not execute arbitrary LAMMPS input scripts or import
every source force field. General `fix adapt/fep` attributes beyond pair
activation, arbitrary coefficient/charge/K-space schedules, automatic
statistical uncertainty and all LAMMPS formats/accelerators remain outside
this workflow set. The [native coverage page](native-coverage.md) records
broader remaining families. Each feature links its manual/source references,
independent checks, matched source results and intentional differences.

## Reproduce reference validation

Use a LAMMPS checkout at the revision cited by the feature references. From
its top level, build the required reference packages out of source:

```sh
cmake -S cmake -B matterweave/build/reference-fep-build \
  -D CMAKE_BUILD_TYPE=Release -D BUILD_MPI=off -D BUILD_OMP=off \
  -D DOWNLOAD_POTENTIALS=off -D PKG_FEP=on -D PKG_MOLECULE=on \
  -D PKG_KSPACE=on -D FFT=KISS
cmake --build matterweave/build/reference-fep-build
```

From the MatterWeave package root, with NumPy installed:

```sh
PYTHONPATH=. python3 -m benchmarks.activation_schedule \
  --lmp build/reference-fep-build/lmp --out /tmp/activation-reference
PYTHONPATH=. python3 -m unittest discover -s tests
```

Other feature benchmarks accept the same `--lmp` and `--out` options. Their
saved records include the executable hash, source revision, Python/NumPy
versions, original source inputs, raw observations, independent controls
and checkpoint results. Compare the recorded physical errors rather than
assuming bitwise identity between different reference compilers.

## Numerical convergence and execution cost

[MBAR convergence](multistate.md) uses a bracketed two-state equation or a
conditioning-aware multistate correction. A rounded small fixed-point update
is insufficient evidence of convergence. Numerically unresolved overlap
reports an error; sampling quality and uncertainty still need separate
assessment. [Reference-kernel costs](reference-performance.md) describe the
measured soft-core throughput and dimensional range safeguards.
