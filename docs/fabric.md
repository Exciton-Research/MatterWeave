# Contact and force fabric tensors

`fabric_tensors` computes dimensionless contact, branch, normal-force and
tangential-force fabric from explicit physical contact samples.
`contact_fabric` selects contacts from a State and optionally samples forces
through a callback. Both work without NumPy.

```python
from matterweave import fabric_tensors, contact_fabric

result = fabric_tensors(
    ((1., 0., 0.), (0., 2., 0.), (0., 0., 3.)),
    attributes=('contact', 'branch', 'force/normal', 'force/tangential'),
    normal_forces=(1., 2., 3.), tangential_forces=(.1, .2, .3))
print(result.count, result.tensors, result.vector)

geometry = contact_fabric(state, cutoff=2.5)
```

The [example](../examples/fabric.py) accepts a native JSON state, or uses
three orthogonal contact samples with unequal lengths and forces:

```sh
python3 examples/fabric.py --out fabric.json
python3 examples/fabric.py --input spheres.json --images
```

## Tensor definitions

For each of Nc physical contacts, let r be its nonzero branch length and
n its unit direction. Angular brackets below mean the average over these
contacts. All tensors use component order xx, yy, zz, xy, xz, yz.

    phi = <n n>
    C = (15/2) (phi - trace(phi) I/3)
    d = 1 + C : n n
    D = <r n n / d>
    N = <fn n n / d>
    T = <ft n n / d>
    B = (15/2) (D - trace(D) I/3) / trace(D)
    Fn = (15/2) (N - trace(N) I/3) / trace(N)
    Ft = 5 (T - trace(T) I/3) / trace(N)

`contact`, `branch`, `force/normal` and `force/tangential` request C, B,
Fn and Ft, respectively. The contraction includes each off-diagonal term
twice. Tangential normalization uses the normal-force trace, not the
tangential trace. Normal inputs are signed forces along the branch;
tangential inputs are nonnegative magnitudes. All returned tensors are
symmetric and traceless up to rounding. Reversing a branch preserves them.

Attributes default to contact and branch. Requested order and duplicates
are preserved in `FabricTensors.attributes` and `.tensors`; `.vector`
flattens those rows. `.contact_tensor` always retains C, and
`.denominators` retains the contact d values when weighted tensors are
requested. Empty contact sets return zero tensors without requiring force
samples. Nonempty force fabric requires a normal sample per contact;
tangential fabric additionally requires a tangential sample per contact.

Negative directional denominators are allowed by these equations. An
exactly zero denominator or weighted normalization trace raises ValueError.
Contact-only output does not evaluate unused weighted denominators. The
implementation factors lengths, forces and denominators into powers of
two before accumulating weighted moments. Thus intermediate squared
lengths and reciprocal denominators do not need to be representable.
Checks include independent changes of length and force units from 1e-200
through 1e200, and isotropic cancellation with force scales 1e-300/1e300.

## Contact selection and force samples

`contact_fabric` defaults to the strict sphere-overlap rule r < Ri+Rj.
Scalar `cutoff` or symmetric `type_cutoffs` replace that rule and also work
for point states. These alternatives are mutually exclusive. Typed cutoffs
cover every selected type pair; zero disables a pair. They are explicit
observation distances, independent of force-field mixing rules.

Both endpoints must belong to `ids`. `type_pairs` is a union of symmetric
type selections, for example `((1,2), ('1,3','2*4'))`. Each physical contact
is counted once even if several selections match. None retains all types;
an empty collection retains no contacts. Integer types, explicit type
collections, wildcard ranges and comma-separated ranges are supported.

Forces are provided by `force_provider(contact)`, returning signed fn or
`(fn,ft)`. A `FabricContact` supplies owner IDs, indices, types, distance,
unit normal, displacement and the integer translation of its second owner.
Its displacement obeys:

    displacement = position_i - position_j - cell.cartesian(shift)

`contact.components(force_on_first)` projects a Cartesian force onto that
normal and returns its signed normal component and tangential magnitude.
Callbacks are invoked only when a force tensor is requested, once per
selected physical contact. Geometry-only calculations never invoke them.
Force samples are retained in `FabricAnalysis.normal_forces` and
`.tangential_forces`, alongside `.contacts` and `.fabric`; `.count` and
`.vector` expose the resulting measurement directly.

The callback chooses the instantaneous force sample. It can read saved
contact forces or evaluate a specified force model. Analysis does not
advance contact history or infer pair forces from a total many-body force.
For periodic self contacts the two indices are equal, while the physical
displacement and translation identify distinct copies. Source force fabric
uses pair.single with both molecular weights set to one; apply any desired
native force weighting explicitly in the callback.

Images, molecular exclusions and search settings follow
[snapshot analysis](structure.md). Complete images retain distinct copies
and self contacts. Nc is the global number of physical contact pairs, so a
one-site cubic packing has Nc=3 rather than coordination six. Default
nearest-image searches require the strict observation cutoff to satisfy
the half-cell rule. Bounds are max_images=100000 and max_pairs,
max_contacts, max_terms=1000000. The term limit counts type-selection tests.

## Source conventions and validation

Conventions were checked against the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_fabric.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/compute_fabric.cpp),
including [classic granular force samples](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/pair_gran_hooke_history.cpp).
The manual's displayed phi omits the average factor, and its displayed
weighted formulas include extra powers of r. The definitions above follow
the implemented code: phi is averaged, branch weights are proportional to
r, and force weights to fn or ft. Independent literal moment calculations
and matched unequal-length contacts verify these conventions.

Two undefined cases are retained as separate source audits. Zero normal
forces with nonzero contacts produce source NaNs; native raises for zero
normal-force trace. Three axial x contacts and one each along y and z give
C=(2,-1,-1,0,0,0), so the y/z denominators vanish exactly. Source rounding
perturbs them to small positive values and returns a spurious finite branch
tensor; native reports the singular denominator. Neither case is included
in the matched finite-control error statistic. There are no fabric suffix
variants listed by this source version. Newton on/off periodic global
contact tallies are checked independently of per-particle rattler counts.

The [benchmark](../benchmarks/fabric.py) retains matched source decks,
sphere data, raw output, sampled native forces and
[results](../benchmarks/results/fabric/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.fabric --lmp /path/to/lmp \
  --out benchmarks/results/fabric
```

Controls cover central N-M and LJ forces, damped frictional Hooke contacts
in sliding and uncapped regimes, both contact rules, polydispersity, typed
cutoffs, groups, type unions, skew/unwrapped states and self images.
Independent checks use 100-digit literal equations, isotropic and uniaxial
closed solutions, and unit changes. Twelve point/sphere/body trajectories
under four ensembles reproduce geometry and sampled fabric exactly after
checkpoint continuation. Their radial normal forces and explicitly chosen
constant tangential observation samples test analysis persistence without
claiming those trajectories have tangential contact interactions.
