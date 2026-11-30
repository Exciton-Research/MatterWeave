# Native AIREBO hydrocarbons

`AIREBO`, `AIREBOMorse` and `AIREBOBC` extend the native
[REBO energy and bond order](rebo.md) with adaptive intermolecular forces
and explicit torsion. They read `CH.airebo`, `CH.airebo-m` and
`CH.airebo-bc`, respectively, and run independently of LAMMPS.

```python
from matterweave import AIREBO, AIREBOMorse, AIREBOBC

material = AIREBO.from_file("CH.airebo", cutoff_scale=3.,
                           lj=True, torsion=True,
                           type_elements=((1,"C"),(2,"H")))
```

```json
{"style":"airebo", "file":"CH.airebo", "cutoff_scale":3.0,
 "lj":true, "torsion":true, "type_elements":[[1,"C"],[2,"H"]]}
```

The other run-file styles are `airebo_morse` and `airebo_bc`. Maps, null
types, unit conventions and supported system import follow REBO. Each model
uses its own file format identifier and parameter fit. In particular,
turning both AIREBO additions off gives the AIREBO REBO component, whose
parameters and spline fit differ from the separate `REBO` model.

## Intermolecular screening

The intermolecular energy multiplies a radial pair function by a connectivity
screen and short-distance bond-order switch. The connectivity screen is
one minus the largest product of REBO cutoff weights along any path with
one, two or three bonds between the atoms. Its derivatives act on every
bond in the selected path. Fully connected pairs are excluded. At a tie
between distinct partially weighted paths the maximum is nondifferentiable;
the first maximum in neighbor order selects a branch, as in the reference
algorithm. Comparisons avoid such nondifferentiable ties.

Paths must reach the same periodic image as the interacting pair. A chain
that winds to another image of the same atom does not screen that pair.
A unit test covers this case in a small periodic cell. The code uses no
permanent molecular exclusions, so path screening changes as bonds form
and break.

At short distances, a cubic switch between `rcLJmin` and `rcLJmax` combines
with a bond-order switch between `bLJmin` and `bLJmax`. The virtual bond uses
`rcmin` in the hydrogen exponential length correction and the actual bond
direction in angular terms, following AIREBO. The native derivative includes
coordination, conjugation, virtual-bond angular and dihedral contributions.

The standard radial interaction is `4*epsilon*((sigma/r)^12-(sigma/r)^6)`.
AIREBO-M replaces it with `epsilonM*(x*x-2*x)`, where
`x=exp(-alphaM*(r-reqM))`. Both use a cubic radial cutoff starting at
`cutoff_min*sigma` and ending at `cutoff_scale*sigma`. The default
`cutoff_scale` is 3 and the default start is `max(0,cutoff_scale-0.84)`.
The endpoint and start always control both search and switching in the
native model. The benchmark supplies both explicitly to LAMMPS; versions
that retain the default 2.16-to-3 switch when only the neighbor cutoff is
changed can otherwise give a different truncation. This native choice
preserves a smooth endpoint for nondefault cutoffs.

Pure radial pairs with no active connectivity derivative use closed-form
energy, force and virial calculations. Coupled pairs use the native scalar
chain-rule calculation shared with REBO. This keeps distant pairs out of
the many-body derivative graph without omitting their forces or stress.

## Torsion and bond-centric coordination

Explicit torsion is summed over four-atom chains with a central C-C bond.
It uses the prescribed C-C-C-C, C-C-C-H and H-C-C-H amplitudes, three REBO
radial weights and both near-collinearity switches. The torsional polynomial
is evaluated from the normalized plane normals, including its Cartesian
and switching derivatives. This explicit torsion is distinct from the
REBO dihedral bond-order correction, which remains present when
`torsion=False`.

AIREBO-BC changes the C-C `P` correction to depend on the average carbon and
hydrogen coordination on both sides of the bond. The file's additional
half-integer knots are evaluated with local bicubic Hermite patches on
doubled coordinates. Both sides' coordination derivatives enter both
sigma-pi contributions, including the cross forces. C-H and H-centered
`P` rules retain their standard definitions. The extra knot table is
embedded in checkpoints; a restart requires no potential file.

## Execution, geometry and validation

Scalar/array NVE, NVT/NPT, minimization and exact checkpoint continuation
use the same native engine interfaces as REBO. The scalar models require
only the standard library; NumPy adds array dynamics and restart files.
Open boundaries and independently periodic orthorhombic/restricted-triclinic
cells are supported. The largest configured pair cutoff, including the
intermolecular range when enabled, must fit within half every periodic
face spacing. With all default C/H coefficients present that range is
10.2 Angstrom. Multiple images of an interacting pair are not summed.
[`AIREBOImages`](airebo-images.md) supplies complete image graphs for
smaller periodic cells, retaining screened LJ/Morse terms, explicit
torsion and bond-centric corrections.

These are single-process reference implementations. Far pair forces avoid
the derivative graph, but the number of close many-body interactions and
cutoff neighbors still determines memory and runtime. No distributed or
accelerated AIREBO kernel is supplied.

The [benchmark](../benchmarks/airebo_materials.py) uses all three real
coefficient files, every intermolecular/torsion flag combination, partial
path products, active bond-order switching, nondefault cutoffs and periodic
image checks. Material cases include a 360-atom bilayer, C/H NVT and a
64-atom nanoparticle under triclinic NPT. Independent outer-pair LJ and
Morse formulas, force/strain differences and restart checks complement
LAMMPS comparisons. [Results and reproduction command](../benchmarks/results/airebo-materials/README.md).

Unit tests additionally cover analytic radial forces and cutoff limits,
all Cartesian and six strain derivatives in switching regions, the
observable effect of both flags, bond-centric cross forces, invalid formats,
null mappings through the shared REBO model, scalar/array agreement and
protocol continuation after deleting each source potential file.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_airebo.rst)
and `src/MANYBODY/pair_airebo.cpp`, `pair_airebo.h`, `pair_airebo_morse.cpp`
and the bond-centric reference paths were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. The reference executable was built
from that revision with CMake, serial MANYBODY/MOLECULE, and reports
13 Nov 2026. Method references are Stuart, Tutein and Harrison,
J. Chem. Phys. 112, 6472 (2000); O'Connor, Andzelm and Robbins,
J. Chem. Phys. 142, 024903 (2015); and Hur and Stuart,
J. Chem. Phys. 137, 054102 (2012), as cited in the manual.
