# Spatial and step-dependent intrinsic torques

`IntrinsicTorque` accepts a finite number or a mathematical expression for
each space-frame component. It retains the constant model's selection,
region, force schedule, spin integration and embedded continuation.

```python
from matterweave import IntrinsicTorque

model = IntrinsicTorque(('drive*cos(.2*s)', 'drive*x/mass', 0.),
                        parameters=(('drive', .01),), every=3)
```

Here s is the global State.step, x is the current primary x coordinate,
and mass is the owner's mass. Numeric, equal-style and per-owner components
can be mixed. Expressions supply torque directly; a mass factor is applied
only if the formula requests it. Values are evaluated at scheduled force
evaluations, including step zero.

## Available inputs

| Name | Meaning |
|---|---|
| s | Global integer step converted to the scalar expression's floating point input |
| x,y,z | Primary coordinates on periodic axes; raw coordinates on nonperiodic axes or without a cell |
| xu,yu,zu | Supplied unwrapped Cartesian State positions |
| vx,vy,vz | Current translational velocity components |
| id | Native particle ID, using the package's zero-based convention |
| type | Current positive particle type |
| mass | Current particle mass |
| q | Current State charge, including the State default zero |

Inputs read the State supplied to force evaluation. No extra charge
self-consistency iteration or spin thermostat is installed. Scalar input
values, including large IDs/steps, follow double-precision expression
arithmetic; selection IDs themselves retain their integer identity.
A step that cannot convert to a finite scalar is rejected when required.

Named parameters are distinct finite scalar name/value pairs. They cannot
shadow inputs, constants or function names. Constants pi and e and the
existing restricted mathematical functions are available. Arithmetic uses
Python-style expressions, with ^ also accepted for powers. Semicolon
local definitions are supported, for example `a; a=drive*sqrt(x*x)`.
Attributes, indexing, imports, arbitrary function calls and cyclic or
unknown definitions are rejected. rc has no meaning in a torque field
and is rejected. Input code is never executed.

s measures steps, not elapsed physical time. For fixed dt, a formula such
as drive*cos(omega*s*dt) can use explicit omega and dt parameters. Changing
an integrator timestep does not automatically update a formula parameter
or reconstruct elapsed time under a variable-timestep protocol.

## Selection, bounds and continuation

Candidate IDs and region membership follow
[intrinsic torque](intrinsic-torque.md). Only active owners inside the
selected region are evaluated. A singular formula outside the region or
on an inactive every step does not act. Selected nonzero torque still
requires a finite-size particle; a computed zero contributes no torque,
including on an intrinsic point slot.

Expressions have at most 32768 characters and 8192 compiled operations
each. At most 256 bounded name/value parameters are read. max_operations,
default 10000000, bounds active-owner count times the sum of compiled
component operation counts before evaluation. max_atoms retains its
candidate selection bound. Invalid formulas, work limits or nonfinite
requested values raise ValueError. Numeric constants use no expression
operations and preserve the existing constant-field behavior.

Primary wrapping uses full coordinate modulo for orthogonal cells.
Restricted triclinic wrapping uses the established fractional-coordinate
convention and requires representable wrapped geometry. Unwrapped inputs
use the raw State coordinates. Expressions and parameters are serialized;
compiled arithmetic is reconstructed after restart. JSON, staged protocols
and deleted source files retain the same restored field and schedule.
External torque work has no scalar potential energy or virial, and energy
minimization remains rejected.

The [example run](../examples/torque_fields.json) drives spherical spin
with mixed step/position components:

```sh
PYTHONPATH=. python3 examples/intrinsic_torque.py --input examples/torque_fields.json
PYTHONPATH=. python3 -m matterweave --input examples/torque_fields.json \
  --backend numpy --pressure --checkpoint torque-fields.npz
```

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [addtorque/atom manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_addtorque_atom.rst)
- [constant/equal/atom-style implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_addtorque_atom.cpp)
- [source variable language](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/variable.rst)

The source evaluates equal/atom-style variables during scheduled force
evaluations. Matched controls exercise all-equal, all-atom and mixed
constant/equal/atom components. Source atom-style expressions are evaluated
for the candidate group before region filtering, so a singular value on
an excluded owner can reject a run. Native evaluates only the active
region owners; a separate audit retains that difference.

The native language is a bounded mathematical subset with explicit State
inputs, rather than an arbitrary source input-script variable interpreter.
Native s maps to source step in the benchmark. Native IDs map to source
id-1 for its contiguous matched fixtures. Source bare xu/yu/zu are not
valid variable keywords in this revision; matched unwrapped fields use
compute property/atom xu yu zu instead. Native q is available from State;
a corresponding source field requires an atom style with charge storage.
Source coordinate remapping can be tied to neighbor rebuilds, whereas
native primary inputs are wrapped at each force evaluation. Short matched
trajectories stay inside those primary boundaries.

The [archive](../benchmarks/results/torque-fields/README.md) retains source
fields, torques, spin and original-torque reports, an excluded-owner
singularity rejection, 100-digit ramp/spatial spin integrals, a continuous
cosine-drive convergence check and twelve exact finite-shape ensemble
continuations. Constant point-slot/open-region differences remain in the
[constant archive](../benchmarks/results/intrinsic-torque/README.md).
Accelerated variants and RESPA levels were not executed.
