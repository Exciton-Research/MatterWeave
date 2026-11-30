# Adaptive FIRE relaxation

Use method='fire' for damped artificial dynamics with an adaptive timestep:

```python
from matterweave import FIRESettings, MinimizationSettings, minimize

result = minimize(state, potentials,
    MinimizationSettings(method='fire', dt=.005, ftol=1e-9,
        maxiter=10000, fire=FIRESettings(integrator='verlet', abcfire=True)))
```

The minimizer starts with zero artificial velocity, except for the
leapfrog half-step initialization. A positive global velocity-force
contraction mixes velocity with the force direction. After a configured
delay it increases the timestep and decreases the mixing parameter.
Nonpositive power resets velocity, can reduce the timestep, and can move
backward by half a step before the next forward move. The mixing
coefficients use the velocity and force before the forward kick, following
the source algorithm. The default integrator kicks, mixes, then drifts.

FIRESettings is accepted as a Python object or a dictionary in
MinimizationSettings.fire. Its options follow the source names:

| Option | Default | Meaning |
| --- | --- | --- |
| integrator | eulerimplicit | Kick/mix/drift; alternatives are verlet, leapfrog and eulerexplicit. |
| abcfire | False | Apply the ABC-FIRE correction to mixing coefficients. |
| tmax / tmin | 10 / .02 | Maximum/minimum adaptive timestep relative to the initial minimizer dt. |
| delaystep | 20 | Delay before increasing dt or testing energy convergence after a reset. |
| dtgrow / dtshrink | 1.1 / .5 | Timestep growth and reduction factors. |
| alpha0 / alphashrink | .25 / .99 | Initial mixing parameter and its decay on timestep growth. |
| vdfmax | 2000 | Maximum consecutive nonpositive-power iterations; zero disables this limit. |
| halfstepback | True | Apply the backward correction on nonpositive power. |
| initialdelay | True | Delay timestep reduction near the start of relaxation. |

Multipliers contain the initial timestep: tmax >= 1 and 0 <= tmin <= 1.
Growth is at least one; shrink, initial mixing and mixing decay lie in
(0,1]. Integer limits are nonnegative and switches are actual booleans.
The timestep shrinks only when the proposed reduction remains at or
above tmin*dt_initial, matching the source floor rule. The adaptive dt is
private to this relaxation; it does not change subsequent MD settings.
line_search applies to the line-search methods rather than FIRE.

## Integrators, geometry and physical state

Verlet uses half kicks around drift and evaluates its second kick at the
new configuration. Explicit Euler mixes and drifts before the full kick.
Leapfrog initializes velocity with a negative half kick, then uses the
implicit-Euler loop. With halfstepback enabled this initialization also
affects the first corrected position. On a reset, ordinary FIRE evaluates
forces at the backward pose; ABC-FIRE retains the pre-correction force
for that forward kick, following the source implementation.

The [QuickMin geometry conventions](quickmin.md#geometry-and-retained-snapshot-state)
apply to point/sphere centers, body quaternions, mass preconditioning,
static subspaces, distance constraints and variational charges. Artificial
rotational rows use owner mass, generalized coordinate rotation_scale*angle
and force torque/rotation_scale. These are optimization variables, rather
than physical angular momenta. Each accepted step respects dmax per
Cartesian component and amax in angular path length. Bounds include the
backward correction, static projection and distance retraction. Excessive
or invalid trial moves reduce the effective trial timestep and retry.

Static projectors also constrain artificial velocities and anchored
displacements. In particular, an averaged-force group moves together even
with unequal masses. Source aveforce changes forces only; its unequal-mass
FIRE velocities can move owners out of that displacement subspace.
Matched source average-force cases therefore use equal masses. Unequal
masses remain covered by native geometric checks and a separate source
audit. Line-projected matched cases include unequal masses.

The returned State retains physical velocities, spin/angular momenta,
cell and MD step. A new call starts a new artificial trajectory. Source
FIRE overwrites atomic velocities and advances its minimization clock;
those changes do not become native MD phase changes. Body orientation and
RATTLE are native extensions validated independently.

## Arithmetic, stopping and source differences

Finite-input power contractions use exact products; scaled norms avoid
squared-force underflow. Native mixing has no fixed force-squared cutoff.
ABC-FIRE uses a stable expm1/log1p denominator and the source lower mixing
bound 1e-10. Mass kicks combine their dimensional factors before rounding.
Final positions, forces, energies and artificial velocity components still
must be representable.

All existing force norms and native inclusive tolerance rules apply.
Energy tolerance uses the existing native relative energy scale after
more than delaystep iterations since a reset. Source adds a fixed 1e-8
energy normalization. A nonpositive-power limit is an unsuccessful result,
as are exhausted iteration/evaluation budgets. A fixed pose alone is not
a stall while artificial velocity, force, charges or adaptation can change.

The evaluation budget includes the initial force evaluation, attempted
forward trials and additional force evaluations at corrected poses.
Rejected attempts consume the budget. A limit retains the last accepted
configuration and its evaluation. This includes a reset whose corrected
pose was evaluated but whose forward trial could not finish. Source FIRE
omits its maximum-evaluation stop in the iteration loop.

Source dmax limits an estimate before the kick; ordinary FIRE can exceed
it after mixing, and ABC-FIRE's first kick precedes its positive-power
clamp. Native checks the actual accepted displacement and reduces the
trial timestep. Matched source comparisons keep these caps inactive;
separate audits record both source cap violations. The inspected KOKKOS
source shares the force cutoff, cancellation-prone ABC denominator,
separated dt/m kick and missing evaluation-budget check. It was not run.

## Inputs and completed-relaxation restart

```json
{"minimize": {"method": "fire", "dt": 0.005, "ftol": 1e-9,
              "fire": {"integrator": "verlet", "abcfire": true}}, "steps": 0}
```

The minimizer dt is independent of top-level MD dt. See the
[input](../examples/fire.json) and [runner](../examples/fire.py).
Minimization stages embed all FIRE controls in protocol checkpoints.
Checkpoints after a completed relaxation preserve physical state and the
remaining dynamics, including continuation after deleting the source input.
They do not save artificial velocities or a partially completed minimization.

```sh
PYTHONPATH=. python3 examples/fire.py
PYTHONPATH=. python3 -m matterweave --input examples/fire.json \
  --backend numpy --pressure --checkpoint relaxed.npz
```

## Validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [style manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_style.rst),
[controls manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_modify.rst),
[FIRE source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_fire.cpp) and
[KOKKOS source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/min_fire_kokkos.cpp).
The [archive](../benchmarks/results/fire/README.md) reports matched source
endpoints in 800 controls (1600 initial/final configurations) for all four integrators and ABC switches, different adaptation
settings, point/sphere systems, static groups, tilted cells and timesteps.
Ninety-eight independent checks cover 100-digit adaptive recurrences, projected minima,
a rotor and a constrained dimer. Source numerical/geometric differences
are kept in separate audits. Forty-eight exact continuations span all shapes and
ensembles, constraints, relaxed charges and a deleted-input protocol.
