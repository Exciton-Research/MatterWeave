# Whole-group radial spring validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.group_spring \
  --lmp /path/to/lmp --out benchmarks/results/group-spring
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/group-spring.md).

[results.json](results.json) retains 1416 matched controls and 4596 source
frames, eleven separate audits, forty-three independent checks and twenty-
four exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 1.619e-15 across energies, ideal first-group force
vectors and signed norms, owner positions and owner forces. Raw decks,
data, screens, dumps, serialized models and evaluations are retained.

Static controls compare two snapshots; NVE controls compare nine frames.
The matrix covers tethering, disjoint and overlapping coupling, every
nonempty Cartesian axis selection, signed/zero stiffness, two rest
lengths, four finite representations, two dimensions and orthogonal/
tilted/unwrapped cells. Source fix_modify energy yes includes its scalar
energy. Point-center trajectories do not claim matching finite-body
rotational propagation.

Thirty-six random 100-digit energy/radius/ideal-force/owner-force checks
have largest absolute error 4.320e-16. Closed tether mass-center oscillators
at time .08 have errors 1.067e-8, 2.667e-9 and 6.666e-10 at dt .01, .005
and .0025. Closed coupled-center reduced-mass oscillators have errors
1.778e-9, 4.443e-10 and 1.111e-10 at the same steps. Both show second-order
convergence. Minimization reaches distance .6000000000442045 against
rest length .6, energy 3.909e-22 and force norm 9.685e-12 in 215 iterations.

Audits separately preserve the source 1e-10 radius floor at actual radii
zero and 1e-12; fictitious energy/forces for empty tether/coupled groups;
lost mass-center displacement 1/512 near world origin 2**45; radius/square
range loss at lengths 1e-200/1e200; overflow of K*delta before mass division;
raw force-norm square overflow/underflow at forces 1e200/1e-200; and total-
mass overflow. Native uses the unfloored conservative spring and disables
springs with an empty required group. These changes are documented rather
than folded into matched statistics. At K=1.7e308 and displacement 1.1,
the ideal total force cannot fit while two mass-distributed native owner
forces and energy fit. The native response records that limitation;
evaluate still succeeds. Nonfinite source JSON entries are strings and
raw screens/dumps remain unchanged.

Twenty-four tether/couple point/sphere/body NVE/NVT/NPT/Langevin
continuations preserve settings, positions, velocities, forces, spin/
orientation, energies and pressure exactly. Unit tests also check Cartesian
and all nine affine energy derivatives, overlapping/identical groups,
internal mass-center-preserving motion, finite representations, ID order,
empty/coincident groups, bounded input and staged JSON continuation after
deleting the original file. Native optional affine work and source default
excluded external virial are documented separately.
