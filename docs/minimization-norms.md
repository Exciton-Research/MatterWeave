# Selecting the minimization force norm

MinimizationSettings with norm='two', norm='max' or norm='inf' chooses the
force-tolerance
criterion for both cg and sd:

```python
from matterweave import MinimizationSettings, minimize

settings = MinimizationSettings(method='sd', norm='inf', ftol=1e-9)
result = minimize(state, potentials, settings)
print(result.force_norm, result.reason)
```

| norm | Convergence quantity |
| --- | --- |
| two, the default | Euclidean length of all force components together. |
| max | Largest Euclidean length of an individual three-vector. |
| inf | Largest absolute component across all three-vectors. |

For forces (3,4,0) and (1,2,2), these values are sqrt(34), 5 and 4.
The requested criterion controls initial convergence, subsequent force
convergence and result.force_norm. Native accepts equality with ftol,
following its established tolerance convention. The energy tolerance can
still stop relaxation independently when requested.

## Search directions and restricted gradients

Selecting norm changes the stopping test and reported quantity. Search
direction normalization, conjugate-gradient history, displacement bounds
and line-search slope retain their Euclidean metric. cg and sd therefore
follow the same search path across norm choices until a stopping test
changes. Masses do not weight these norms.

Static [force-subspace minimization](projected-minimization.md) reports the
chosen norm of its projected forces. RATTLE uses the corresponding tangent
gradient. For body orientations, torque/rotation_scale contributes separate
three-vector gradient blocks; max compares both translation and scaled
rotation blocks, while inf compares all their components. Existing limits
on conservative terms, projector placement and combined constraints remain.

Stable hypot and component reductions avoid requiring bare force squares
to fit. An initial selected criterion can be finite even if the global
Euclidean length cannot fit; it can still finish at the initial configuration
or return an initial-evaluation/iteration budget result. A further iterative
search requires a representable Euclidean search norm. Requested energy
and reported criterion must be finite. Invalid norm strings raise ValueError.
Supported strings are exactly two, max and inf.

## Inputs and continuation

In JSON, put norm inside minimize:

```json
{"minimize": {"method": "sd", "norm": "max", "ftol": 1e-9}, "steps": 0}
```

Inputs without norm retain two. The
[example input](../examples/minimization_norms.json) uses inf for unequal-
stiffness springs and a static group-translation projector:

```sh
PYTHONPATH=. python3 examples/minimization_norms.py
PYTHONPATH=. python3 -m matterweave --input examples/minimization_norms.json \
  --backend numpy --pressure --checkpoint norm.npz
```

A zero-step minimization stage in a protocol retains its norm and method
in normalized embedded input. Source JSON can be deleted before execution,
and restoring a later checkpoint reproduces the remaining trajectory
exactly. The normal checkpoint workflow after standalone minimization is
unchanged.

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [min_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_modify.rst)
- [norm reductions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min.cpp): fnorm_sqr, fnorm_max and fnorm_inf
- [cg stopping tests](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_cg.cpp)
- [sd stopping tests](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_sd.cpp)

Native follows global, per-vector and component norm definitions. Source
forms squared forces and compares to ftol squared using a strict less-than
comparison; native uses stable unsquared reductions and its existing
less-than-or-equal convention. Explicit audits retain source square
underflow/overflow and equality-boundary behavior. Native body torque
scaling and constrained-gradient definitions follow its existing minimizer.

The [archive](../benchmarks/results/minimization-norms/README.md) retains
1404 matched max/inf final minima across both methods, complete source
iteration data, twelve separate arithmetic/equality audits, thirty-nine
independent norm checks and one exact protocol continuation. The
[default-two archives](projected-minimization.md) remain available.
Source/native intermediate iteration equality, accelerated variants,
RESPA, magnetic norms and box relaxation were not executed.
