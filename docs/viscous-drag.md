# Translational viscous drag

`ViscousDrag` applies laboratory-frame friction to selected particle centers:

    force_i = -gamma*type_scale_i*velocity_i
    removed_power = sum(gamma*type_scale_i*|velocity_i|**2)

```python
from matterweave import ViscousDrag, evaluate

model = ViscousDrag(.1, particles=(0, 2), type_scales=((1, .5), (3, 2.)))
result = evaluate(state, (model,))
print(result.forces, model.total_force(state), model.dissipation_rate(state))
```

The force is independent of mass; mass sets the relaxation time through
acceleration. Positive coefficient products drain translational energy and
negative ones amplify motion. The stationary implicit bath defines the
laboratory frame, so a common velocity boost changes the force. The model
acts on points, spheres, bodies and mixed point/body systems and applies
no intrinsic spin torque. Sphere angular velocities and body angular
momenta are unchanged by this term alone.

## Parameters, work and force moments

gamma is a finite signed force/velocity coefficient, in consistent native
units. type_scales is a bounded sequence of distinct positive Type/ratio
rows, with finite signed ratios. Unspecified types use one. particles=None
selects all owners; explicit IDs must be distinct and present. Empty
selection and zero gamma are inactive. max_atoms defaults to 1000000 and
bounds selected IDs and type-scale constructor iterators. Invalid values,
limits, IDs, duplicate types or unrepresentable requested quantities raise
ValueError.

Default virial_mode='none' excludes the external bath force from pressure,
matching the source. Optional virial_mode='position' reports the full force
moment about the fixed origin, with upper xx,yy,zz,xy,xz,yz and lower yx,zx,zy.
This is an applied-force moment, not a derivative of scalar cell energy.

Viscous drag has no potential energy: its Evaluation.energy is zero.
`dissipation_rate(state)` reports positive power removed, or negative power
for active drive. `total_force(state)` reports the summed applied force.
Dimensional products avoid first forming gamma*type_scale, so finite
forces/power can survive coefficient-product overflow or underflow.

The model is velocity-dependent and dynamics-only. Energy minimization
rejects it. No random force or thermostat is installed; existing ensemble
controls may be combined explicitly. Velocity-dependent sphere contacts
and spin drag retain their sphere requirements, while center drag allows
point/body run files. Trajectories omit a conservative extended-energy
value for this dissipative model.

## Source integration and cached forces

For an isolated particle with lambda=gamma*type_scale, c=lambda*dt/mass
and initial v0, source-compatible velocity-Verlet gives, for n>=1,

    v_n = (1-c/2)**2*(1-c)**(n-1)*v0
    x_n = x0 + dt*(1-c/2)*(1-(1-c)**n)/c*v0

Zero lambda gives ballistic motion. The velocity approaches
v(t)=v0*exp(-lambda*t/mass) at first order in dt. The recurrence decays
for 0<c<2; resolving the relaxation time requires a suitably smaller dt.
The model does not clip coefficients or adjust timestep. With a constant
applied force, the terminal velocity is force/lambda and the same discrete
rule applies to velocity relative to that terminal value.

The integration force uses velocity before the final half kick. It can
differ from a new force evaluation on a completed frame's final velocity.
This distinction matters for exact restart and for interpreting a recorded
force versus the instantaneous power diagnostic.

Point trajectories with velocity-dependent native forces use checkpoint
version 27. It wraps the existing point format and saves integration
forces, potential energy and upper/lower virial. It can also wrap the
version-26 charge-phase format. Point force moments are measured for the
cache even without requested pressure output, allowing a later restart
with pressure enabled. Extra force callbacks combined with point drag
must therefore supply their virial as well. Malformed/missing cache state
is rejected; an older-format point-drag checkpoint without that state
cannot claim exact continuation.

Finite-particle formats already preserve integration forces/torques and
retain their existing format numbers. All prior checkpoint formats remain
readable. JSON, staged protocols and deleted source files preserve the
model, selection and cached integration state.

## Examples and source references

The [example run](../examples/viscous_drag.json) combines drag and a constant
applied force. The [Python example](../examples/viscous_drag.py) reports
final velocity, kinetic energy and current removed power:

```sh
PYTHONPATH=. python3 examples/viscous_drag.py
PYTHONPATH=. python3 -m matterweave --input examples/viscous_drag.json \
  --backend numpy --pressure --checkpoint viscous-drag.npz
```

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [viscous manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_viscous.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_viscous.cpp)
- [velocity-Verlet integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve.cpp)
- [rotational counterpart](sphere-rotational-drag.md)

Native follows signed gamma, per-type defaults and force/velocity units.
Source precomputes gamma*scale and can lose finite final forces through
product overflow/underflow; separate audits retain these cases. Source
repeated type rows keep the last value; native rejects duplicates. Source
adds no default virial or potential energy. Its damped nonconservative
minimizers may use the fix, whereas native energy minimizers reject it.
Native moment/power diagnostics are explicit extensions. Accelerated
variants and RESPA levels were not executed.

The [archive](../benchmarks/results/viscous-drag/README.md) retains matched
source force/energy/default-virial and center trajectories across shapes,
geometries, groups and planar/spatial controls, separate range/parameter
audits, 100-digit discrete motion/power, continuous and driven limits,
and sixteen exact native ensemble continuations. Point-cache unit checks
also cover pressure requested only after restart and malformed archives.
