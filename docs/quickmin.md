# QuickMin damped relaxation

Set method='quickmin' to minimize conservative energy through damped
artificial dynamics:

```python
from matterweave import MinimizationSettings, minimize

result = minimize(state, potentials,
    MinimizationSettings(method='quickmin', dt=.03, ftol=1e-9,
                         maxiter=10000))
```

The artificial velocity starts at zero. At each iteration, a negative
global v dot F resets it to zero; otherwise it is projected onto the
current global force vector. Coordinates advance by dt_effective*v,
then the artificial velocity receives dt_effective*F/m. This explicit
Euler order leaves the first iteration's coordinates unchanged while
building its first velocity. The projection is global over the active
generalized coordinates, following the source implementation.

MinimizationSettings.dt defaults to .005. It is an explicit minimizer
setting, independent of the timestep used for subsequent MD. dmax caps
each Cartesian displacement component by reducing the current effective
timestep. The fixed configured dt is used again on the next iteration.
line_search remains an input setting for the other methods and does not
alter QuickMin's damped steps.

## Geometry and retained snapshot state

Point and sphere translations use the current particle masses. Native
body/mixed systems also relax quaternion orientation. Their generalized
rotational coordinate is rotation_scale*angle, its force is torque divided
by rotation_scale, and each owner mass preconditions its corresponding
rotational row. amax bounds the angle per accepted step. Quaternion
increments are composed in the world frame and normalized. This angular
extension is validated independently; source QuickMin advances atomic
positions rather than these native body orientation coordinates.

The existing [static subspaces](projected-minimization.md) retain anchored
coordinates for a final fixed zero/None mask, zero-offset average, or
line/plane projection. The existing [distance minimizer](constrained-minimization.md)
projects forces and artificial velocities onto the current tangent and
retracts positions onto RATTLE distances. Static force projectors and
RATTLE remain separate supported paths. All underlying models must satisfy
the ordinary conservative-minimization checks.

The returned State retains real MD velocities, angular momenta/spin,
cell and MD step. Only relaxed positions/orientations and variational
charges change. Artificial velocities are private optimization variables.
Source overwrites its velocity array and increments its minimization
step counter; those are not native MD phase changes. A new minimize call
restarts artificial velocities at zero.

## Stopping, arithmetic and budgets

All three existing force norms, two/max/inf, select the stopping criterion.
Initial zero-force/tolerance checks and evaluation budgets retain native
minimization conventions. An optional energy tolerance uses the existing
relative native energy scale, after more than five steps since the last
negative-power reset. Source adds a fixed 1e-8 energy normalization and
uses strict threshold inequalities; native retains its established energy
scale and inclusive tolerance rule. Default etol=0 uses force stopping.

Projection dot products and squared forces use exact finite-input
contractions. The mass kick combines dt*F/m before rounding, avoiding
loss from a separately underflowing dt/m. Angular displacement bounds
use scaled norms, so a finite capped rotation survives an unrepresentable
raw angular speed. Rotation increments likewise combine their dimensional
factors before rounding. Final coordinates, artificial velocity components,
energies and selected norms still must be representable.

Invalid trial configurations shorten the effective step and retry within
maxeval. The initial evaluation and attempted trials count toward that
budget. Exhaustion retains the last accepted state. A damped motion
stalled result requires the pose, force, charges and artificial velocity
to have all become fixed; it does not loosen force tolerance. Small forces
can build momentum over several steps before a coordinate can move. Iteration/evaluation
limits remain unsuccessful minimization results, as in cg/sd.

## Inputs and continuation

In JSON, dt belongs inside minimize:

```json
{"minimize": {"method": "quickmin", "dt": 0.03,
              "ftol": 1e-9, "maxiter": 10000}, "steps": 0}
```

See the [input](../examples/quickmin.json) and
[runner](../examples/quickmin.py). A zero-step protocol stage can minimize
before dynamics. Its method and dt are embedded in protocol checkpoints.
Checkpoints after the completed relaxation retain physical state and the
remaining dynamics; they do not save a minimization halfway through its
artificial trajectory. Subsequent dynamics and protocol continuation work
after deleting the source input.

```sh
PYTHONPATH=. python3 examples/quickmin.py
PYTHONPATH=. python3 -m matterweave --input examples/quickmin.json \
  --backend numpy --pressure --checkpoint relaxed.npz
```

## Source and independent validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [style manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_style.rst),
[control manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_modify.rst),
[explicit Euler implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_quickmin.cpp),
[base minimization](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min.cpp) and
[KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/min_quickmin_kokkos.cpp).
The KOKKOS source was inspected but not executed.

The [archive](../benchmarks/results/quickmin/README.md) records 409 directly
matched source cases and 24909 iteration configurations. Full energy,
position and force paths include points/spheres, skew/unwrapped cells,
selected/empty groups, displacement caps and all static projector families.
Forty-three independent checks include 100-digit damped recurrences and
projected minima, a closed rotor, a constrained dimer and the scaled
angular bound. Forty-eight exact follow-up continuations include all
shapes/ensembles, body orientation, constrained dynamics, relaxed charges
and a deleted-input staged workflow.

Two actual source audits are separate from matched controls. A finite
mass kick is lost through source dt/m underflow, while native advances the
finite coordinate. Source QuickMin also completes four iterations despite
maxeval=1; native returns at its initial evaluation. The source KOKKOS
loop has the same budget-check omission and separated mass division.
