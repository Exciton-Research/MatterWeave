# Expression and outside harmonic walls

`ExpressionWall` (`expression_wall`) accepts a mathematical wall-energy
formula and computes its analytic radial derivative natively. It provides
the same six Cartesian faces, fixed positions, selections, periodic-image
handling, reaction force and three virial conventions as
[analytic walls](planar-walls.md). Scalar forces/minimization/dynamics use
the standard library; NumPy adds thermostats, pressure control, finite
bodies, protocols and exact restart.

```python
from matterweave import ExpressionWall, OutsideHarmonicWall

morse = ExpressionWall(
    "depth*(a*a-2*a);a=exp(-alpha*(r-r0));r0=.9",
    parameters=(("depth",.3),("alpha",1.3)),
    face="zlo", position=0., cutoff=2.5)
outside = OutsideHarmonicWall(face="zhi", position=6., epsilon=.4)
```

## Formula syntax and derivatives

Expressions support numeric literals, names, `+`, `-`, `*`, `/`, `^`
(or `**`), unary signs, parentheses and the functions below. `r` is the
positive inward center distance to the plane; `rc` is the cutoff.
`pi` and `e` are native constants. Optional `parameters` are distinct
name/value pairs. Semicolon-separated definitions can reference each
other in any acyclic order; the first expression is the energy. Repeated,
reserved, unknown and cyclic names are rejected, even in unused definitions.

```text
sqrt exp log sin cos sec csc tan cot asin acos atan
sinh cosh tanh erf erfc abs min max delta step floor ceil select
```

All functions except `min`, `max` and `select` take one argument.
`min`/`max` take two; `select(condition,a,b)` returns a when condition
is nonzero, otherwise b. Native `expm1` and `log1p` are also available
for small exponential/logarithmic increments. Angles are in radians.

The evaluator propagates energy and its first derivative through each
operation. It does not finite-difference the energy. `step(x)` is one
at x>=0, otherwise zero; `delta(x)` is one only at x=0. Their derivatives,
and those of floor/ceil, are zero. Abs chooses the positive-side slope at
zero; min chooses its second argument at ties, max its first. These match
the local Lepton operation conventions. Such piecewise functions can
introduce force or energy jumps and do not imply conservative trajectories
across their discontinuities. Every evaluated argument must be in its
real domain, including arguments to select; intermediates and derivatives
must remain finite. Constant subexpressions have zero derivative.
An undefined local slope is rejected even if a neighboring derivative
vanishes: `sqrt(r^2)` at zero is rejected; `abs(r)` instead chooses the
explicit kink convention above. No symbolic cancellation of singular
intermediates is assumed.

Formula syntax is inspected and converted into a fixed arithmetic sequence.
Input never executes Python code: imports, attributes, indexing, arbitrary
calls, comparisons, comprehensions and assignments outside named definitions
are rejected. Expression size is limited to 32768 characters and 8192
operations. There are no dynamic LAMMPS `v_name` variables or external custom
functions. Unused definitions are validated but not evaluated.

`cutoff_mode` is `energy_shift` by default, subtracting U(rc). `none` retains
the bare energy; `force_shift` subtracts the tangent at rc as well. Finite
energy alone is sufficient for an energy shift; a force shift also requires
a finite cutoff derivative. At/beyond rc the interaction is zero.
Shift subtraction uses ordinary floating-point arithmetic, so the smallest
near-cutoff energies may lose relative precision. The specialized analytic
and tabulated wall classes retain their factored endpoint formulas.

## Outside-only restraints

`OutsideHarmonicWall` (`outside_harmonic_wall`) gives zero energy/force
inside or on the plane. Outside, penetration d is the negative of the
signed inward distance, and U=epsilon*d^2 with inward force 2*epsilon*d.
Epsilon is nonnegative and has energy/distance^2 units. Default
`cutoff=None` keeps this restoring law for every outside penetration.

An explicit positive cutoff instead reproduces `wall/harmonic/outside`:
only 0<d<cutoff interacts; at/beyond cutoff energy and force are zero.
Its outer energy jump is epsilon*cutoff^2. Particles can escape that
finite band; this truncation is preserved explicitly for reference
compatibility. The unbounded default has no such outer jump.

Default `virial_mode="wall"` reproduces the reference's unsigned
penetration times inward force, a positive diagonal moment for an outside
restraint. `position` supplies the full Cartesian coordinate-work moment,
which can have the opposite sign. For a low plane at the origin an outside
particle has negative coordinate and positive restoring force. That
negative coordinate-work moment is the derivative under cell dilation.
Use the work convention appropriate to the intended cell deformation.
`none` excludes the external moment.

```json
{"style":"expression_wall", "expression":"k*(r-rc)^2",
 "parameters":[["k",0.3]], "face":"zlo", "cutoff":2.5}
```

```json
{"style":"outside_harmonic_wall", "face":"zhi", "position":6,
 "epsilon":0.4, "cutoff":null}
```

Both styles embed all formula/coefficient/geometry settings into checkpoints.
Point, sphere and ellipsoid runs use the same center forces without wall
torque. [RegionWall](region-walls.md) applies analytic/table/formula laws
to region surfaces. [MovingRegion](moving-regions.md) supplies translation
and rotation; [hard reflection](reflection.md) supplies discrete Cartesian
center boundaries.

## Reference conventions and validation

The local manual `doc/src/fix_wall.rst`, `doc/src/lepton_expression.rst`,
`src/LEPTON/fix_wall_lepton.cpp`, `src/fix_wall_harmonic_outside.cpp` and
`lib/lepton/src/Operation.cpp` were consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).

Lepton wall force and energy match the native energy-shift law. Its
`wall_particle` routine passes **negative** distance times particle force
to the virial tally, opposite the analytic wall styles. Its reported
wall-force vector also has the particle-force sign. Native reaction is
opposite particle force and native default traction follows the analytic
styles. The benchmark retains raw pressure differences and the explicit
two-times-traction correction separately. It controls transverse xy
pressure for z walls so the source sign error does not drive its piston.
The reference also unconditionally requests `r` in its compiled derivative;
expressions with constant derivatives can fail with unknown variable r.
Native evaluation handles these cases, and five failures are recorded.

[Reproducible results](../benchmarks/results/expression-walls/README.md)
include 91 successful reference cases, 199 snapshots and 18 exact restarts.
Tests independently compare all smooth functions to complex-step or
five-point derivatives, analytic LJ/harmonic/Morse laws, nonsmooth
conventions, invalid syntax/domains, scalar/array dynamics, finite bodies
and protocols. Halving timesteps for an unbounded outside restraint reduces
energy error by a factor of four.
