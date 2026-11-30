# Spectral neighbor analysis potentials

`SNAP` evaluates linear and quadratic spectral neighbor analysis models,
including element-resolved chemical bispectra. It supplies atomic energies,
total forces and all cell virial components without NumPy. The same model
works in minimization, periodic dynamics, staged runs and saved checkpoints.

```python
from matterweave import SNAP, evaluate

potential = SNAP.from_files("model.snapcoeff", "model.snapparam",
                            type_elements=((1, "Si"),))
result = evaluate(state, (potential,), virial=True)
print(result.energy, result.forces)
print(potential.atomic_energies(state))
print(potential.bispectrum(state))
```

The [example input](../examples/snap.json) contains a small illustrative
two-element model, rather than a fitted material potential:

```sh
python3 -m matterweave --input examples/snap.json --backend numpy --pressure
```

## Definition and coefficient order

Each neighbor contributes its element weight times an outer cosine switch
to SU(2) expansion coefficients. The radial angle is
`theta = rfac0*pi*(r-rmin0)/(cutoff-rmin0)` and the pair cutoff is
`rcutfac*(radius_i+radius_j)`. Clebsch-Gordan contractions produce the real
bispectrum. Native evaluates the complete contraction and its analytic
Cartesian derivatives, including all three chemical element slots.

Angular indices follow source order: increasing doubled j1, then j2<=j1,
then allowed j with j>=j1, the triangle constraint and matching parity.
Chemical models put ordered element triples outside these angular indices.
Element channel order is the first appearance of each mapped name in
increasing particle type order.

Each named coefficient vector contains an intercept, K linear coefficients,
then, when quadraticflag=1, K*(K+1)/2 quadratic coefficients in row-major
upper triangle order. The energy convention is

```text
E_i = beta0 + sum_k beta_k*B_k
      + sum_k alpha_kk*B_k^2/2 + sum_(k<l) alpha_kl*B_k*B_l
```

`bispectrum(state)` returns K components for every primary particle.
`atomic_energies(state)` returns its corresponding energy, including its
intercept. Forces include the dependence of neighboring atomic energies on
each coordinate. No finite difference force calculation is used.

## Parameters, mappings and files

The constructor takes `elements=((name,radius,weight),...)` and
`coefficients=((name,vector),...)`. Radii are positive; signed finite
weights are allowed. Defaults are twojmax=6, rcutfac=1, rfac0=0.99363,
rmin0=0, switchflag=1, bzeroflag=1, and all remaining flags zero.

- `chemflag=1` retains all mapped element triples instead of combining
  element densities. Chemical metadata must contain exactly the mapped
  element names.
- `bnormflag=1` divides each bispectrum by j+1, where j is doubled.
- `bzeroflag=1` subtracts the isolated-center contribution.
- `wselfallflag=1` places the center self contribution in every chemical
  channel. Otherwise it appears only in the center's channel.
- `switchflag=0` disables the outer switch inside the strict cutoff.
- `switchinnerflag=1` multiplies by a rising cosine switch. Supply
  `inner_parameters=((name,center,half_width),...)`. Pair centers and
  half-widths are arithmetic element averages; active half-widths must be
  positive. The switch rises from zero at center-half_width to one at
  center+half_width.

`type_elements` defaults to consecutive types in metadata order. Multiple
types may map to one element; `NULL` types contribute neither neighbors nor
atomic energies. Unmapped particle types fail clearly. State masses are
explicit and are not inferred from these files; charges do not enter SNAP.

`from_files` reads standard coefficient and parameter files with comments.
The parameter file requires rcutfac and twojmax and supports all flags above,
rfac0, rmin0, sinner and dinner. Inner lists follow mapped channel order.
Positive chunksize and parallelthresh are accepted source execution hints;
native serial evaluation does not use them. Unknown or duplicate settings
fail. Numeric coefficients remain unchanged; no unit conversion is applied.

Both JSON potential forms accept style `snap`, `file` and `parameter_file`.
Paths resolve relative to the input file. Embedded JSON uses the constructor
fields directly. Checkpoints store coefficients and settings, so their
original model files are not required for continuation. Published models
can require additional interactions: Ta06A SNAP alone excludes the ZBL
overlay shown in its source example.

## Periodicity, stability and limits

Small periodic cells use complete neighbor images, including self copies.
Larger cells use nearest images when sufficient. `images=True` or
PeriodicImages explicitly requests complete images. Molecular special-pair
weights do not apply to this many-body model; image-specific exclusions are
rejected. Native includes each primary center energy once, with image
forces returned to their owner and full image cell work retained.

Native uses the smooth sine/cosine radial map, stable squared-sine cutoff
forms and a contraction that subtracts self contributions before summing.
These retain weak cutoff tails and regular overlap limits. At overlap the
default rmin0=0 map is smooth; nonzero rmin0 with nonzero rfac0 has an
undefined direction and raises an error. A zero radial factor gives a
constant map. Entirely constant atomic energies avoid unused geometry.

twojmax is an integer from 0 through 32; rfac0 lies in [0,1]. Pair cutoffs
must be finite and exceed rmin0. Default limits are max_images=100000,
max_sites=1000000 and max_terms=10000000. The last limit bounds full
contraction work across active centers and chemical channels. This pure
Python implementation favors small validation systems; increasing angular
resolution, element count and quadratic width increases cost rapidly.
Adaptive descriptor radii and training design matrices from separate
source compute commands are outside this pair-potential interface.

## Source differences and validation

Conventions were checked against the pinned
[pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_snap.rst),
[descriptor manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_sna_atom.rst),
[pair implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ML-SNAP/pair_snap.cpp)
and [spectral implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ML-SNAP/sna.cpp).

The benchmark keeps explicit audits of these source differences:

- Source optimized chemical force contractions multiply one coefficient
  by two or three for repeated angular indices. With arbitrary unequal
  coefficients on redundant chemical permutations, this need not equal
  the derivative of its reported energy. Native differentiates the full
  energy. Matched chemical source controls use equivalent coefficients
  averaged over the redundant permutations, preserving energy and native
  forces. A separate j=0 audit predicts the original source force directly
  and demonstrates its dependence on the coefficient representation. This
  multiplicity pattern also appears in the INTEL and KOKKOS variants.
- Below positive rmin0, the source inverse-tangent radial construction
  flips the sign of the unit quaternion when sin(theta)<0. Native follows
  the continuous manual sine/cosine map. A two-site j=1 closed law checks
  both conventions.
- Source drops neighbor distances with squared radius <=1e-20. Native
  includes the smooth near-core and overlap contributions.
- Near the outer cutoff, source `1+cos(theta)` can cancel to zero. Native
  retains the positive squared-sine tail and its consistent force.
- With rfac0=0 and nonzero angular order, source radial arithmetic becomes
  nonfinite. Native evaluates the constant-map analytic limit.

The [reproducible benchmark](../benchmarks/snap.py) stores raw model files,
inputs, dumps and thermo rows alongside its
[results](../benchmarks/results/snap/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.snap --lmp /path/to/lmp \
  --out benchmarks/results/snap
```

Controls cover all seven binary model flags, chemical and quadratic
trajectories, NVE/NVT/NPT, skew primitive cells and published silicon and
tantalum files. Independent checks use 100-digit uniform-density products,
closed two-site angular polynomials, SU(2) unitarity and coupling
orthogonality. Cartesian and all nine affine derivatives, rotations,
extreme unit changes, primitive/supercell identity, NVE timestep refinement
and exact continuation of point, sphere and body trajectories are checked.
