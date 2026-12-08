# Interacting-fluid free energy and local structure

This guide describes the exploratory pilot. The [fixed follow-up](fluid-confirmation.md)
uses fresh seeds and three particle counts; it does not establish the
small-system precision gain at the current uncertainty and exposes weak
large-system connectivity. The paper presents both records.

This example calculates the excess Helmholtz free energy of a specified
finite Lennard-Jones fluid and tests a targeted change to its alchemical
sampling schedule. It uses `NumpySoftCoreLennardJones` for trajectories,
cross-state energies and force-shifted endpoint controls.

For a shorter example with an exact free-energy answer, start with the
[sampled harmonic calculation](scientific-example.md). The fluid study has
interacting particles and no exact finite-density free-energy reference.

## Model and sampling

The model contains 32 identical particles in a periodic cube at density
0.2 and temperature 1.5, with epsilon, sigma, mass and Boltzmann's constant
equal to one. The Beutler law uses exponent 2, softness 0.5, cutoff 2.5 and
`force_shift`. No tail correction is added. Activation zero is the ideal
gas; activation one is ordinary force-shifted LJ. The cutoff is below half
the cell length.

Each trajectory starts from perturbed FCC positions and Maxwell velocities.
Langevin damping time is 0.5. Center-of-mass momentum is retained; temperature
and ideal pressure use all 3N degrees of freedom. After four equilibration
time units, configurations are recorded every 0.1 units for sixteen further
units. Timesteps are 0.004 and 0.002, with eight independent replicas each.

The pilot activations are `[0, 0.2, 0.4, 0.6, 0.8, 0.9, 1]`. Its weakest
adjacent overlap identifies 0.2 to 0.4. Refinement adds 0.3, retaining the
other window seeds. All 17,920 common observations reproduce the pilot
values exactly. The new window uses an unused seed offset. Complete seed
rules are recorded in `environment.json`.

## Reproduce

Install the arrays extra and run from a repository checkout:

```sh
python3 -m pip install -e '.[arrays]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.fluid_free_energy \
  --out build/fluid-pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.fluid_free_energy \
  --refine --pilot build/fluid-pilot --out build/fluid-refined
```

These are full simulations. `--smoke` makes a short execution check whose
results must not be presented as the full study. To analyze existing
observations without integrating again:

```sh
python3 -m benchmarks.fluid_free_energy --analyze-only --out build/fluid-refined
```

The directory must already contain `environment.json`, `samples.csv` and,
for the refined structural analysis, `structure.csv`. Work on a copy to
preserve published records. During collection the program checks recorded
energies, ideal pressure identities, ordinary-LJ endpoint agreement and
shell-count/coordination consistency.

## Analysis and observed result

MBAR uses all cross-state energies; adjacent BAR is a second estimator on
the same samples. Initial positive autocorrelation sums for energy, kinetic
energy and bounded neighboring-state work determine thinning. Structural
correlations are retained separately. Full-path estimates across eight
replicas give approximate pointwise 95% Student intervals.

The paired seven-state control removes the midpoint ensemble from refined
data, retaining identical selected configurations in common windows. A
zero-sample midpoint control adds its energy row without its observations
and leaves the endpoint invariant. The comparison tests the information
from sampling the extra ensemble.

| Timestep | Seven-state F_ex/N | Eight-state F_ex/N | Variance-times-call-cost ratio |
| --- | --- | --- | --- |
| 0.004 | -0.2568 +/- 0.0650 | -0.2927 +/- 0.0142 | 0.056 [0.012, 0.146] |
| 0.002 | -0.2762 +/- 0.0610 | -0.2930 +/- 0.0314 | 0.308 [0.138, 0.642] |

Free-energy uncertainties are Student half-widths; bracketed ratio intervals
are paired percentile bootstrap intervals from 10,000 replica resamples.
Cost counts integration force calls and cross-state energy calls, including
equilibration, for one execution of each schedule. It excludes pilot design,
the replay used to verify retained observations, analysis and structural
diagnostics. It is not a wall-clock measurement. Ratios below one favor
refinement under this proxy.

At the finer timestep, coordination within one sigma decreases from 0.670
through 0.493 to 0.370 at activations 0.2, 0.3 and 0.4. Mean coarse overlap
0.031 becomes two links of 0.201 and 0.224. Pair distributions show the
development of excluded-volume structure along this artificial Hamiltonian
coordinate. Finite-N normalization uses N(N-1)/2 possible pairs, giving
ideal-gas g(r)=1.

## Interpretation and saved evidence

The added state lowers observed cost-normalized variance in this exploratory
study. Its selection followed the pilot. Shared configurations make the
protocols dependent; paired analysis accounts for that dependence. Short
correlation diagnostics and fixed equilibration do not prove all slow modes
are sampled. Eight replicas do not establish interval coverage or absolute
interacting free-energy accuracy. No timestep trend is resolved at this precision.

F_ex/N is the excess Helmholtz free energy per particle of this finite,
force-shifted model. It is not a chemical potential, a thermodynamic-limit
prediction, a phase boundary or a prediction for a particular material.

Published records: `benchmarks/results/fluid-pilot/` and
`benchmarks/results/fluid-free-energy/`. They include observations, pair
distributions, replica estimates, overlap matrices, prefix analyses, seeds
and runtime digests. See [the paper guide](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md) for the main
scientific manuscript and its reproduction commands.
