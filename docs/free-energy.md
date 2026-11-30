# Energy perturbations and free-energy averaging

`energy_perturbation` evaluates reference and perturbed native models at
fixed coordinates. `free_energy_difference` applies exponential averaging
to the resulting energy differences.

```python
from dataclasses import replace
from matterweave import SoftCoreLennardJones, energy_perturbation

reference = SoftCoreLennardJones(activation=.3)
perturbed = replace(reference, activation=.4)
observation = energy_perturbation(state, [reference], [perturbed],
                                 temperature=.7)
print(observation.delta_energy, observation.log_factor)
```

The input is an immutable `State`. A perturbed model is an explicit model
or list of models, including complete typed tables or periodic image sums.
`perturbed_charges` optionally supplies one replacement physical charge per
owner. The cell, coordinates, velocities, masses, types, body orientations,
angular momenta, and original charges remain unchanged. No dynamics step
or random draw is performed. The returned `PerturbationObservation` contains
reference and perturbed energies, their difference, temperature, Boltzmann
constant, cell volume (or `None` without a cell), the volume-weighting flag,
and `log_factor`.

```text
delta_energy = U1 - U0
log_factor = -delta_energy/(boltzmann*temperature)
log_factor += log(volume), if volume_weighted=True
```

Temperature and Boltzmann constant must be positive; the default Boltzmann
constant is one in consistent reduced units. Volume weighting requires a
positive finite cell volume. `boltzmann_factor` computes `exp(log_factor)`
on request. It can underflow to zero, and raises a clear error on overflow;
the logarithmic observation remains usable when the factor overflows.
Volume is combined in the logarithm before exponentiation, preserving a
finite volume-weighted factor when the unweighted exponential underflows.

Every supplied potential energy is included. To reproduce source pair-only
observations, supply only pair and relevant reciprocal-space models. Bonded
terms, external fields, backgrounds and other native models can be included
explicitly. There is no implicit kinetic or analytic tail contribution.
Parameter mutation, source style/type wildcard syntax and automatic force-field
assignment are not inferred. Shared background components are subtracted
before rounding the total energy difference, so a large unchanged background
does not hide a small changed interaction. All requested final energies,
energy differences and logarithms must fit a finite float.

```python
from matterweave import free_energy_difference

change = free_energy_difference(delta_energies, temperature=.7)
volume_corrected = free_energy_difference(delta_energies, temperature=.7,
                                          weights=cell_volumes)
```

The estimator is

```text
Delta F = -kT*log(sum(w_i*exp(-delta_energy_i/kT))/sum(w_i))
```

Weights default to one, must be nonnegative, and must match the sample
count. At least one must be positive; zero-weight samples are omitted.
Using cell volumes reproduces source's ratio of volume-weighted averages.
The estimator evaluates logarithmic sums with 120-digit arithmetic and
never forms an overflowing raw Boltzmann factor. It accepts finite energies
whose individual `delta_energy/kT` ratios exceed float range, provided the
final free-energy difference is representable. A single or constant-work
sample returns that work, including at extreme temperatures.

These are observations and estimators, so they add no checkpoint state.
Save the underlying physical trajectory normally and evaluate observations
on its immutable snapshots. Sampling must represent the intended reference
ensemble. The function does not infer equilibrium, overlap, sample
independence, uncertainty, or kinetic mass corrections.
An [executable example](../examples/free_energy.py) reads a run file and
writes per-frame observations and the final estimate.

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[compute fep manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_fep.rst)
and [compute_fep.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/compute_fep.cpp).
The fixed-coordinate energy difference, physical charge perturbation,
Boltzmann factor, volume multiplication and normalized averaging were
checked against both references.

Source subtracts rounded total energies and exponentiates before multiplying
volume. Native retains component differences and combines the volume in
logarithmic form. Actual source audits demonstrate a lost small perturbation
under a large common background and an underflowed source exponential whose
volume-weighted native result remains finite. Source files are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.free_energy \
  --lmp build/reference-fep/lmp --out /tmp/free-energy-results
```

The [saved benchmark](../benchmarks/results/free-energy/README.md) covers
pair activation, nonlinear Morse coefficients, physical charge perturbation,
volume weighting, distinct orthogonal and tilted cells, shifted LJ/Morse
energies, independent partition sums, and complete physical continuations.
Source cut soft-core Coulomb has no energy shift, so its matched controls
use the unshifted law. Observations preserve the reference forces and
trajectory, including exact point/body random continuations.

[Absolute-step activation schedules](activation-schedule.md) add saved
piecewise linear paths, held and delayed updates, explicit typed/image/TIP4P
composition, and exact physical continuation across protocol stages.

The [free-energy workflow guide](free-energy-workflows.md) connects
the pair laws, activation paths, perturbation measurements, estimators and
multistate files, with an exactly enumerable end-to-end example.
