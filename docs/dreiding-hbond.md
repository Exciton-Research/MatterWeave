# Directed Dreiding hydrogen bonds

`DreidingHydrogenBonds` / `dreiding_hydrogen_bonds` implements directed
donor-acceptor-hydrogen interactions with the Dreiding 12/10 LJ or Morse
radial law, radial switching, cosine powers and optional equilibrium-angle
offsets. The [LJ](../examples/dreiding-hbond.json) and
[Morse](../examples/dreiding-hbond-morse.json) examples use explicit
illustrative type assignments and permanently bonded hydrogen eligibility.

```python
from math import pi
from matterweave import DreidingHydrogenBonds

term = DreidingHydrogenBonds(
    bonds=((0, 1),),
    coefficients=((1, 2, 3, .4, 2.5, 4, 2.8, 4.5, pi/2),),
    method="lj",
)
```

Here particle IDs 0/1 are permanently bonded. Type 1 is a donor, type 2
an acceptor, and type 3 a hydrogen. Each eligible donor-acceptor pair is
evaluated once per eligible hydrogen bonded to that donor. Multiple
hydrogen types and multiple hydrogens on one donor are supported.
Reversing the donor/acceptor type assignment defines a different directed
interaction. Unspecified triples are inactive; there is no type mixing.

## Coefficients and energy

LJ rows are `[Dtype,Atype,Htype,epsilon,sigma,power,inner,outer,angle_cut]`.
Morse rows replace `epsilon,sigma` with `depth,alpha,length`. Either form
accepts a final `equilibrium_angle`, defaulting to pi. Native angles are
**radians**, including JSON inputs. Source commands use degrees and an
`i`/`j` donor flag; native rows name the directed donor type first.

For donor-acceptor distance r, the radial kernels are

```text
V_LJ(r)    = epsilon*(5*(sigma/r)^12-6*(sigma/r)^10)
V_Morse(r) = depth*(x^2-2*x), x=exp(-alpha*(r-length))
```

The angular factor is `cos(phi)^power`, with
`phi=theta+pi-equilibrium_angle`. Theta is the acceptor-hydrogen-donor
angle, centered on the hydrogen. The strict source angular window is
`angle_cut < phi < 2*pi-angle_cut`. Below inner cutoff, energy is radial
kernel times angular factor. Between inner and outer cutoffs it also
multiplies

```text
t = (outer^2-r^2)/(outer^2-inner^2)
S = t^2*(3-2*t)
```

At and beyond outer cutoff, energy and force are zero. The factorized
switch retains small values near the endpoint. `inner==outer` selects a
sharp radial cutoff, matching the executable source branch; there is no
switch interval in that case. Other angle cutoffs can introduce a hard
angular energy boundary. The usual 90-degree cutoff with even powers
2/4 has zero angular energy/force at its boundary.

Strength/depth must be finite and nonnegative; lengths and Morse alpha
must be positive. Power is a positive integer, inner cutoff is
nonnegative and no larger than the positive outer cutoff. Angle cutoff
is in `[0,pi)`; equilibrium angle is in `[pi/2,pi]`. Zero strength disables
the assignment. Included angular arms must be nonzero. A genuinely
undefined collinear gradient with a nonzero angle offset is rejected.
Ordinary unshifted linear hydrogen bonds have a defined zero angular force.

## Topology, periodic work and source differences

`bonds` contains permanent molecular bond **particle IDs**, with each
undirected edge listed once. It supplies hydrogen eligibility; covalent
stretching/bending energies can be composed as separate potentials.
`special_bonds` optionally weights the entire hydrogen-bond energy and
force by the donor-acceptor LJ molecular factor. The graph can include
additional covalent bonds needed for those shortest-path weights.

Open, orthogonal and restricted triclinic cells are supported, including
partly periodic directions. The largest configured donor-acceptor cutoff
must fit within half every periodic face height. Search supports `auto`,
`all` and `cell`. Donor-H, acceptor-H and donor-acceptor vectors each use
their own minimum image, following the source energy geometry.

Let u=D-H, v=A-H and w=D-A be these actual vectors. Native cell work is
the sum of angular contributions `u*F_D_angle + v*F_A_angle` and radial
contribution `w*F_D_radial`. If periodic winding makes `w != u-v`, the
source three-body tally instead uses `u-v` for radial work. The benchmark
retains its raw pressure and the independent tensor correction
`(w-u+v)*F_D_radial/volume`. Raw pressure differences reach `.00373258`;
corrected pressures match within `6.94e-18`. Native nine-affine energy
derivatives independently verify the complete work.

The source also floors both geometric and shifted sines at `.001` when
forming angular forces. For angle-offset variants this can give nonzero
force at an angular energy minimum. At 140/165-degree minima with depth
`.4`, source hydrogen forces reach `.00256593` while source energy
derivatives are approximately zero. Native derivatives match the actual
energy without that force floor; exact non-differentiable collinear
offset states are rejected. Four unchanged source force audits retain
energies, forces and central energy differences. These audits are
separate from the 80 matched source controls. No LAMMPS source is changed.

## Imported systems and continuation

Imported JSON systems can select `topology="system"` or
`topology={"types":[...]}` to obtain permanent bonds from data-file bond
rows. Supply the directed hydrogen-bond coefficients explicitly; ordinary
bond-stretch coefficients describe a different interaction. Run-file
particle references use imported zero-based IDs. Both dictionary/list
potential forms work.

Topology, typed coefficients, offsets, search and molecular weights embed
in checkpoints. Original data/run files may be deleted before staged
protocol continuation. Scalar evaluation requires only the standard
library. NumPy runs support NVE/NVT/NPT and Langevin baths, with point,
sphere and oriented-body states and exact rotational continuation.

## Validation and references

The [benchmark](../benchmarks/dreiding_hbond.py) retains 80 matched source
controls, 528 source frames and 76 exact continuations, plus four force
audits with eight perturbed source decks. LJ/Morse with and without angle
offsets cover molecular weights, multiple hydrogen assignments, donor-role
reversal, odd powers, smooth/sharp radial cutoffs, cutoff crossings, wound
periodic triangles and NVE/NVT/NPT trajectories.

Maximum force and energy differences in the matched controls are
`3.79e-14` and `2.28e-15`. Eight independent equilibrium identities agree
within `4.99e-15`. NVE refinement ratios range from `3.9999320` to
`4.0000246`. All 28 source trajectories and 48 native point/sphere/body
bath controls continue exactly. Tests add every Cartesian/nine affine
derivative, permutations, winding, role/type validation, singular offset
limits and imported-topology protocols after deleting source files.
[Measured results, source audits and portable decks](../benchmarks/results/dreiding-hbond/README.md).

Consulted the [Dreiding manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_hbond_dreiding.rst),
the [LJ](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_hbond_dreiding_lj.cpp)
and [Morse](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_hbond_dreiding_morse.cpp)
implementations, and their
[LJ offset](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/pair_hbond_dreiding_lj_angleoffset.cpp)
and [Morse offset](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/pair_hbond_dreiding_morse_angleoffset.cpp)
coefficient readers at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
