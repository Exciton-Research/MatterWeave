# Reactive hydrocarbon primitive cells

`REBOImages` / `rebo_images` evaluates complete periodic environments for
the second-generation C/H [REBO model](rebo.md). Its chemical cutoff may
span several periodic cells. Neighbor images retain separate identities
in angular, conjugation and dihedral sums. Energy, forces and cell work
belong to the physical primary cell.

```python
from matterweave import REBO, REBOImages

potential = REBOImages(REBO.from_file("CH.rebo"))
```

```json
{"style":"rebo_images", "model":{
  "style":"rebo", "file":"CH.rebo",
  "type_elements":[[1,"C"],[2,"H"]]}}
```

The [one-carbon example](../examples/rebo-images.json) has six neighboring
images with fractional coordination, zero atomic translation force and
nonzero cell work. It loads the parent checkout's `potentials/CH.rebo`.
The model does not assign masses or infer chemical labels.

## Complete coordination and counting

Each internal vertex is a distinct `(physical owner, lattice translation)`.
The graph includes three chemical hops from each primary atom. This is
needed because a bond's conjugation depends on the coordination of the
neighbors of both endpoints: `I-J-L-N` reaches three bonds from `I`.
A one-shell image star would truncate this dependency. Chemical edges use
the actual C-C, C-H or H-H cutoff from the parent coefficients.

The existing analytic REBO kernel evaluates an open temporary image graph.
A bond between two primary vertices counts once. A bond with one primary
endpoint and one translated endpoint counts one half; the other primary
endpoint supplies the other half through its corresponding image bond.
Halo-only bonds supply coordination context and contribute no independent
energy. Image vertices never become extra physical integration states.

Analytic forces on every image accumulate onto its physical owner. An
interaction between images of the same owner has exactly zero translation
force and retains its full lattice work. The virial uses translated bond
vectors, including angular/conjugation/dihedral derivatives. Thus a
one-atom primitive cell can have finite pressure and zero force.

Open, orthogonal, restricted triclinic and partly periodic cells are
supported. Open axes have no image translations. Active primary positions
are wrapped before enumeration; unwrapped coordinates and particle
permutations retain the same physical result. NULL/None mappings are
omitted before graph construction, including overlapping ignored atoms.
Included overlaps remain errors. Molecular fixed-topology exclusions are
not applied to the reactive chemical graph.

`max_images=100000` bounds candidate translations per physical pair;
`max_sites=100000` bounds primary and temporary image vertices together.
Both must be positive integers. The limits guard explicit graph work and
can be increased deliberately. If no direction is periodic, or every
periodic face height is at least six chemical cutoffs, evaluation forwards
to the ordinary REBO model. This retains its original arithmetic when
one minimum image covers the complete environment.

Only an ordinary `REBO` parent is accepted. AIREBO, AIREBO-M and AIREBO-BC
use [`AIREBOImages`](airebo-images.md), which retains their additional
screened radial and explicit torsion terms. REBO subclasses are rejected.

## Runs, units and continuation

The nested `model` accepts a potential file relative to its JSON run file
or embedded coefficients. Loaded coefficients, chemical mappings and
graph limits are serialized into specifications and checkpoints. Restart
and staged runs can continue after deleting their original input files.

Scalar evaluation uses the standard library. NumPy dynamics support NVE,
NVT, NPT and Langevin baths, including sphere spins and oriented rigid
bodies. The chemical energy depends on centers; rotational state remains
part of exact continuation. Restricted triclinic primitive cells use the
triclinic pressure controller.

The supplied CH fit uses eV and Angstrom. With time in ps, native masses
are in eV ps^2/Angstrom^2. The benchmark uses source conversion
`1.0364269e-4` per amu, `kB=8.617343e-5` eV/K and
`1.6021765e6` bar per native pressure unit. Native bath temperatures are
energies. These values follow the pinned source unit table explicitly.

## Validation and references

The [benchmark](../benchmarks/rebo_images.py) compares primitive source
cells and explicit 4/6-repeat source supercells for diamond, flat/buckled
graphene, hydrogenated sheets, mixed C/H chains, fractional self-carbon,
self-hydrogen chains and overlapping NULL mappings. It also checks
NVE/NVT/NPT dynamics, native rotational baths, exact continuation,
independent isolated-dimer formulas and integrated affine cell work.
There are 42 source controls, 258 frames and 30 exact continuations.
Maximum owner-force and energy differences are `4.39e-13` and `1.37e-12`;
the largest native pressure difference is `1.04e-11`. Six independent
dimer formulas agree within `7.11e-15`; adaptive integration across a
spline knot agrees within `1.00e-15`. NVE refinement ratios are
`4.0000302` and `4.0000077`.
[Measured results and portable decks](../benchmarks/results/rebo-images/README.md).
Tests additionally check every Cartesian and nine affine derivatives,
native supercell projection, integer image translations, winding,
permutation, limits and deleted-file protocols.

Consulted the [REBO/AIREBO manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_airebo.rst),
[`PairREBO`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_rebo.cpp)
and [`PairAIREBO`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_airebo.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`. Its `init_one`
requires three chemical radii for ghost coordination; `REBO_neigh` and
the bond-order routines construct the corresponding dependencies. The
native fit retains stable local Hermite patches as described in the
parent documentation. No LAMMPS source is changed.
