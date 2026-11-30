# Hessian-free truncated Newton validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [algorithm and source differences](../../../docs/hftn.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.hftn \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/hftn
```

[results.json](results.json) records 200 matched relaxed endpoints: 192
quadratic controls span point/sphere centers, mixed masses, all/half/empty
groups, four static projector families, two projector variants, two
stiffnesses and orthogonal/skew cells. Eight nonlinear Lennard-Jones
controls span compressed/stretched pairs and point/sphere shapes.
All initial/final source traces remain available, but only the compared
final configurations are counted. Iteration paths and evaluation counts
are deliberately recorded separately.

Both engines satisfy the requested force tolerance 1e-7. Maximum observed
source force norm is 2.459e-10. Source/native coordinate, force and energy
differences are at most 2.985e-11, 9.034e-10 and 9.326e-15. The quadratic
endpoints are checked separately against their closed projected minima:
maximum source/native coordinate residuals are 3.006e-11 / 4.042e-13.
Closed LJ distance residuals are at most 3.043e-12 / 1.418e-11.

Fifty independent checks include 32 dense positive-definite minima with
100-digit residual/energy arithmetic, spanning stiffness 1e-200 through
1e200 and large constant energy offsets; 16 unequal-stiffness projected
minima; a closed rotor; and a distance-constrained dimer. The dense minima
have coordinate residual at most 4.350e-10 with force tolerance scaled
by stiffness. Unit tests also check a double-well negative-curvature step,
all native force norms, strict budgets and invalid probe/trial recovery.

Three separate actual source audits retain the numerical differences:

- A one-owner spring with stiffness 1e-10 and ftol=1e-12 stops in source
  at x=1 with energy tolerance despite etol=0 and force 1e-10. The inner
  iteration limit has become zero. Native reaches x=2.374e-15 and force
  2.374e-25 with force-tolerance convergence.
- With maxeval=1, source also returns energy tolerance on a zero step;
  native returns evaluation limit after its initial evaluation.
- Ten springs with stiffness 1e-20 have a force-scaled source trust radius
  below coordinate resolution and stop with trust region too small at
  x=1. Native uses geometric trust bounds and reaches x=8.716e-15, with
  force norm 2.757e-34 below ftol=1e-25.

Forty-eight exact follow-up continuations span all native shapes and
ensembles, body orientation, constrained dynamics, relaxed adiabatic
charges and a deleted-input minimization/dynamics protocol. These preserve
completed relaxation and physical MD phase, rather than checkpointing an
unfinished Newton solve. No parent LAMMPS source was modified. Earlier
prototype probes and their raw source decks remain in build.
