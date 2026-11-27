# Native formula and outside-only wall validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.expression_walls \
  --lmp /path/to/lmp --out /tmp/expression-walls
python3 -m unittest tests.test_expression_walls -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with LEPTON enabled.
[results.json](results.json) records 91 successful cases, 199 snapshots
and 18 exact checkpoint continuations. Five further cases retain the
reference's constant-derivative failures explicitly. Native evaluation
supports those formulas and is tested independently.

Successful comparisons cover LJ/harmonic/Morse formulas, named
subexpressions, variable powers, every listed Lepton mathematical function,
six faces, selected particles, periodic override, outside harmonic bands
and NVE/NVT/coupled xy NPT. Discrete functions include a quadratic term
so their reference derivative retains r. Dynamics use resolved wall
distances; static LJ checks also include the steep repulsive core.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 2.67e-15 |
| Velocities | 1.05e-12 |
| Forces | 1.46e-11 |
| Potential energy | 3.42e-13 |
| Kinetic energy | 8.93e-13 |
| Corrected pressure tensor | 1.07e-14 |
| Box lengths | 0 (identical) |

LEPTON wall virial has the opposite sign from analytic wall styles:
`wall_particle` adds its particle force but tallies negative distance
times that force. Raw pressure discrepancies reach 25.24 in the steep
LJ case and are preserved in every result. The correction adds twice
the source particle-force traction divided by volume. Force and energy
comparisons need no correction. Native traction follows the analytic
walls; native wall reaction is opposite the summed particle force.
Pressure trajectories control xy with z walls, so the reference sign
error does not enter its piston; MTK is disabled to match its partial-axis
equations. Independent thermo computes measure completed velocities.

For pure step/delta/floor/ceil and linear r formulas, the source requests
r in a compiled derivative which is constant and raises
`getVariableReference: Unknown variable 'r'`. Those failures are recorded
separately, alongside native energy/force values.

Outside-band comparisons retain the reference's abrupt outer energy
truncation and unsigned penetration traction. The native default without
a cutoff is checked separately: timesteps .004, .002, .001 give maximum
energy errors 3.10416e-8, 7.76039e-9, 1.94010e-9, with refinement factors
4.000006 and 4.000002.

Independent tests check analytic wall laws, complex-step derivatives for
all smooth elementary functions, five-point erf/erfc derivatives, tie
conventions, singular local slopes, constant expressions, invalid formula
syntax/domains, scalar/array agreement, sphere/ellipsoid ensembles and
restart after deleting protocol input. Arbitrary code cannot be executed
by the formula parser.

All 446 source and installed-wheel tests pass. The standard-library run
passes with 201 NumPy-dependent skips. Eleven historical checkpoint
formats continue exactly; 63 pressure archives retain their previous
digest. Parent source style checks pass; the documentation check remains
blocked by missing Doxygen.
