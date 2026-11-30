# Gaussian isokinetic integration

IsokineticIntegrator advances all fixed-cell point particles while holding
nuclear kinetic energy at its initial positive value. A force-flow half step,
full coordinate drift and second force-flow half step implement the Gaussian
isokinetic equations used by source fix nvk:

```python
from matterweave import IsokineticIntegrator

integrator = IsokineticIntegrator()
```

Pass it as integrator to array_md.periodic_md. Run-file integrator style
isokinetic selects NumPy automatically. It performs complete integration;
no separate NVE integrator or heat bath is needed. Like source nvk, it acts
on all owners and does not accept particle selections. Initial velocities
set the kinetic energy; there is no independent temperature parameter or
removal of center-of-mass motion.

## Force flow and captured energy

For a half-step duration h, kinetic energy K, velocities v_i, masses m_i and
held forces F_i, define

    a = sum(F_i dot v_i)/(2*K)
    b = sum(F_i dot F_i/m_i)/(2*K)
    s = a/b*(cosh(h*sqrt(b))-1) + sinh(h*sqrt(b))/sqrt(b)
    D = a/sqrt(b)*sinh(h*sqrt(b)) + cosh(h*sqrt(b))
    v_i' = (v_i + s*F_i/m_i)/D

This is the analytic held-force Gaussian thermostat flow. The first flow
uses the old force and h=dt/2; coordinates then receive dt*v'. Native
coordinate operations run before new force evaluation, and a second flow
uses the refreshed force. Scheduled end operations retain their normal
placement. Velocity-dependent saved forces retain their integration-phase
meaning.

Initial K is the exact sum of binary input component products m_i*v_i^2/2,
stored as an integer ratio in the portable phase. The kinetic energy must be
positive and representable. isokinetic_target(frame) returns that captured
value as a float; ordinary Frame.kinetic_energy summation can differ in its
last bit. Charge kinetic energy and rotational degrees are excluded. This
point path does not supply rotational integration.

Native computes each held-force flow on the current kinetic shell and
projects rounding drift back toward the original captured shell. This keeps
kinetic energy constant to floating-point precision. A velocity operation
that changes K by more than 1e-10 of the target is rejected on the following
flow. This tolerance admits rounding, not a second temperature control.
Do not combine this integrator with operations that deliberately change the
nuclear kinetic energy. External coordinate operations can change potential
energy while leaving its kinetic constraint intact.

The thermostat removes or supplies the work required by its kinetic
constraint. Potential plus kinetic energy is therefore not a conserved
microcanonical quantity. No automatic extended-energy or heat ledger is
exposed. Fixed kinetic energy alone does not establish ergodic sampling or
assign a material temperature convention.

## Finite force limits and numerical range

The displayed s,D equations have removable singularities when b=0. Native
uses identity velocity flow when the total force is zero, so free motion
remains inertial. A force globally collinear with the mass-weighted velocity
also has identity constrained flow, including an exactly opposite force.
The consulted source evaluates singular or overflowing expressions in these
cases and can emit nonfinite motion despite returning success.

For small h*sqrt(b), exact component products and convergent hyperbolic
series avoid subtracting cosh from one. For larger intervals, decaying
exponentials and separate parallel/transverse components avoid cancellation
for an almost opposite force. Small transverse components are retained.
Non-collinear flow requires h*sqrt(b)<=700; larger intervals report an error
requesting a smaller timestep. Exact zero-force/collinear limits do not
require that coefficient calculation. Output centers, velocities and the
captured kinetic energy must remain finite. max_atoms defaults to one million.

The implementation accepts fixed-cell point geometry with native forces,
including dynamic charges. Radii, quaternion bodies, RATTLE and simultaneous
NVT/NPT or another Langevin bath are rejected. It implements the source
single-step Verlet arrangement; rRESPA, distributed execution and changes
in owner count are not represented.

## Continuation and input

The portable phase matterweave.isokinetic-v1 stores the captured exact kinetic
ratio, owner count, completed-step count and half-step flag. It has no random
stream. The initial frame already contains its captured target. Only a
completed half=0 phase can be restarted; the internal intermediate has half=1.

A retained isokinetic stage carries its original target across timestep and
resource-limit changes. Disabling the integrator and later re-entering it
starts a new segment and captures the then-current velocities. Native
checkpoints retain this target, cached velocity-dependent force phase,
independent charge state and embedded protocol without original inputs.
A coordinate trajectory alone starts a fresh segment; it does not retain the
original exact target or protocol. Generic user CustomIntegrator callbacks
retain their original callback needs.

```json
{"integrator": {"style": "isokinetic"}}
```

See the [input](../examples/isokinetic.json) and
[trajectory/kinetic-energy runner](../examples/isokinetic.py). The example
starts with nonzero velocities and combines a conservative field with
particle springs. Its potential energy can change while K stays fixed.

## References and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nvk.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_nvk.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_nvk.h). Global group scope, captured K,
force-flow/drift order and mass factors follow source. Exact target capture,
rounding projection, safe force limits, explicit numerical bounds and portable
continuation are intentional native conventions. Source recalculates its
floating-point target when initialized for another run; native retains its
original exact target across a continued stage.

The [benchmark](../benchmarks/isokinetic.py) and
[raw results](../benchmarks/results/isokinetic/results.json) include 96 matched
source trajectories (864 frames), crossing four force families, two cells,
four timesteps and three mass scales. Twenty-four independent 100-digit
coupled recurrences and eight closed hyperbolic turns check motion and
kinetic energy. Four 500-digit cases cover large velocities, tiny forces,
strong turns and an almost opposite force. Actual source zero-force,
collinear-overflow and near-opposite cancellation failures are archived
separately from matched trajectories. Native charges, active forces,
recentring, segment changes and a matched two-stage source timestep protocol
exercise complete physical and kinetic-shell continuation.
