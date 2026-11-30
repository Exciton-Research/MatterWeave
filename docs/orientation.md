# Bond-orientational order and crystal connections

`bond_orientational_order` calculates the Steinhardt Q_l, W_l and
normalized W_l invariants of a native snapshot, with optional normalized
complex harmonic components. `orientational_coordination` counts cutoff
neighbors with connected harmonic orientations using the ten Wolde
criterion. Both work without NumPy and share the geometry, topology and
image conventions of [snapshot structure analysis](structure.md).

```python
from matterweave import bond_orientational_order, orientational_coordination

order = bond_orientational_order(state, 2.8, degrees=(4, 6),
                                neighbors=None, wl=True, wl_hat=True,
                                components=6)
connections = orientational_coordination(state, 2.8, degree=6,
                                         neighbors=None, threshold=.5)
print(order.ql, order.wl_hat, connections)
```

The [executable example](../examples/orientation.py) analyzes a perfect
FCC crystal by default. It writes standard invariants, source-format
rows and connection counts as JSON. Supply `--input` for an existing
native run input; the example analyzes coordinates without running it.

```sh
python3 examples/orientation.py --out orientation.json
python3 examples/orientation.py --input examples/nm.json --cutoff 2.8 \
  --neighbors all --degrees 4 6 --out orientation-cluster.json
```

## Harmonics and rotational invariants

For each center, select the N nearest neighbors inside cutoff, or all
neighbors when neighbors=None. Harmonics use the Condon-Shortley phase
and source bond direction r_i-r_j. Average their components:

```text
q_lm = average_j Y_lm(direction_ij),  m=-l,...,+l
Q_l = sqrt(4*pi/(2*l+1)) * sqrt(sum_m |q_lm|^2)
W_l = sum_(m1+m2+m3=0) ( l  l  l  ) * q_lm1*q_lm2*q_lm3
                         m1 m2 m3
W_l_hat = W_l / (sum_m |q_lm|^2)^(3/2)
```

The parentheses are Wigner 3j symbols. Native calculates their Racah
sums using exact rational arithmetic before taking the final square
root. This avoids cancellation between rounded factorial terms. The
standard odd-degree scalar W_l is identically zero: permutations of
three identical harmonic vectors cancel. Native returns exact zero for
these odd invariants.

Associated-Legendre recurrences and azimuthal complex phases evaluate
the harmonics. Polar sine comes from hypot(x,y)/hypot(x,y,z), preserving
small transverse components even when the cosine rounds to one. There
is no absolute bond-length threshold. This preserves invariant values
under uniform changes of length units.

The result `BondOrientationalOrder` contains particle `ids`, `degrees`,
`ql`, optional `wl` and `wl_hat`, `component_degree`, optional normalized
complex `components`, and `neighbor_counts`. Each particle has one row;
each invariant has one column per requested degree. Complex components
are ordered m=-l through +l. `rows` concatenates Q, optional W, optional
normalized W, and real/imaginary pairs of the selected normalized vector.

## Choices, groups and undefined neighborhoods

Defaults are degrees (4,6,8,10,12), neighbors=12, wl=False, wl_hat=False
and components=None. Degrees are distinct nonnegative integers through
64; neighbors is positive or None. Degree zero is supported. A requested
component degree must belong to degrees.

`ids` selects centers that have order calculated. Other rows are zero.
All nonexcluded neighbors contribute, irrespective of their membership
in ids. Empty or insufficient neighborhoods have zero output. Reported
neighbor_counts gives the selected count for valid neighborhoods and the
available count for insufficient ones. A coincident selected neighbor
has no direction and raises ValueError; excluding that pair or leaving
its center outside the analysis group avoids unused geometry.

`normalization_threshold` defaults to the source dimensionless Q_l
threshold 1e-6. Below it, normalized components and normalized W are
zero. Raw Q and W retain their values. Setting zero permits normalization
of any nonzero harmonic vector, including numerical residuals in nearly
isotropic environments. No division by an exactly zero norm occurs.

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
the structure functions. Complete image stars include self copies;
explicit image topology controls molecular exclusions. Fractional
interaction weights retain whole neighbors. `max_terms` defaults to
1000000 and bounds sum_l (2*l+1)^2. Degenerate nearest-neighbor shells and
normalized vectors near zero have the usual selection/roundoff limits;
choose complete shells and a suitable normalization threshold.

## Orientational connections

The connection count compares normalized harmonic vectors of degree l:

```text
connected(i,j) iff Re(sum_m qhat_i,m * conjugate(qhat_j,m)) > threshold
```

`orientational_coordination` defaults to degree=6, neighbors=12 and
threshold=.5. Threshold lies strictly between -1 and 1. Connections use
all neighbors strictly inside cutoff, including neighbors beyond the N
selected to construct each site's harmonic vector. Returned integer
counts follow primary particle order. `ids` selects counted centers;
`order_ids` independently selects centers that have harmonic order.
Both default to all particles. Vectors outside order_ids are zero. With
a negative threshold, zero dot products can pass, following the stated
strict inequality and source convention.

This function computes the selected harmonic components directly. Its
result does not depend on whether other invariants are requested or how
columns are arranged for output. Crystal connection counts are rotationally
invariant and reproducible after exact checkpoint continuation.

## Source reporting and audited differences

References are the manuals for
[bond order](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_orientorder_atom.rst) and
[connected coordination](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_coord_atom.rst), and the
[bond-order source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_orientorder_atom.cpp) and
[coordination source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_coord_atom.cpp). Base, OPENMP and
KOKKOS paths were inspected. No parent source was changed.

The source reports its raw W_l column divided by sqrt(2*l+1), while its
manual's W_l equation and its normalized W_l use the standard contraction
above. `order.wl` and `order.rows` follow the standard equation.
`order.source_rows` explicitly applies the extra factor to the raw-W
columns. Other columns are unchanged. For perfect FCC, standard W_4 is
-.0006722136424160106; source-format W_4 is -.0002240712141386702. Both
have normalized W_4=-.15931737313308114. Source controls compare the
explicit source-format rows.

Three separate audits record further differences:

* The source uses an even-degree permutation shortcut for raw and
  normalized W at odd degrees. Those columns can become nonzero.
  Native's complete symmetric contraction is zero. The audit independently
  reconstructs the source's reduced sum and preserves its raw values.
* Connected coordination reads harmonic components starting immediately
  after Q columns. Extra W or normalized-W columns shift the actual
  components, so the source compares the wrong vectors. An FCC control
  with threshold .7 gives source count zero instead of twelve. Matched
  controls use a separate source component-only compute; native always
  uses the selected normalized vector.
* The source aborts a site's calculation when any selected bond length
  is at most 10*machine_epsilon, an absolute length test. Scaling an
  ordinary geometry by 1e-18 therefore zeros its source order. Native
  retains the same finite dimensionless invariants and components.
  Actual coincident directions still fail clearly.

OPENMP calls the base harmonic routine, and KOKKOS duplicates the same
thresholds and invariant shortcut. The inspected coordination variants
use the same component offset. Audits preserve the raw outputs and
predicted differences separately from the matched controls.

## Independent and continued validation

The [archive](../benchmarks/results/orientation/README.md) retains matched
cluster, crystal and primitive-image controls, independent checks and
separate source audits. A 100-digit Legendre addition theorem evaluates
Q_l without complex harmonics. Real Gauss/azimuth integration of a
Legendre field cubed evaluates W_l through the Gaunt identity without
general Wigner coefficients. Single-bond closed forms and exact FCC
Q_4, W_4 and normalized W_4 give additional independent controls.

Tests check rotations, particle permutations, scales from 1e-200 to
1e200, weak-order thresholds, invalid inputs, exclusions and complete
periodic environments. Point, sphere and asphere NVE/NVT/NPT/Langevin
controls recompute invariants and connections identically after restart.

The 128 matched controls contain 256 source frames. Maximum harmonic/
invariant error is 2.45e-14, with exact connection counts. The 143
independent checks have maximum Q error 2.23e-16, W quadrature error
1.22e-16 and unit-covariance error 7.78e-16. Twelve continued ensembles
retain identical per-frame invariants and connections.
