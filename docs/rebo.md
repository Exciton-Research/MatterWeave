# Native reactive hydrocarbons: REBO

`REBO` (`rebo`) implements the second-generation Brenner potential for
carbon and hydrogen. Bonds form and break from the instantaneous geometry;
no fixed bond list is required. It includes the angular, coordination,
radical/conjugation and four-body dihedral corrections to bond order.
Energies, Cartesian forces and six global configurational virials run
inside MatterWeave using only the Python standard library.

```python
from matterweave import REBO

material = REBO.from_file("CH.rebo", type_elements=((1,"C"),(2,"H")))
```

```json
{"style":"rebo", "file":"CH.rebo", "type_elements":[[1,"C"],[2,"H"]]}
```

File paths are relative to the JSON run file. The default mapping is
1 -> C, 2 -> H. For pure hydrogen use `type_elements=((1,"H"),)`; multiple
types can map to the same element. Null or `"NULL"` excludes an atom type
from all REBO densities and forces. Other elements are rejected. Supply
coordinates, masses and velocities through the regular Python/JSON system
interfaces, including the [LAMMPS data reader](system-import.md).

## Energy and force conventions

Each unordered included pair contributes

```text
fc(r) * [ A*(1+Q/r)*exp(-alpha*r)
          - bond_order * sum_n(B_n*exp(-beta_n*r)) ]
```

The pair cutoff is the cosine switch between the element-pair `rcmin` and
`rcmax`. The bond order contains the average of the two directed sigma-pi
terms, the radical/conjugation spline, and the carbon-carbon dihedral
correction. Each directed term uses weighted carbon/hydrogen coordination,
angle/coordination-dependent `g`, the hydrogen-centered exponential length
correction and the `P` spline. Conjugation includes the coordination of
neighboring carbon atoms. Dihedral terms use their specified radial and
near-collinearity switches, with `rcmaxp` rather than `rcmax` where required.
Exactly collinear dihedrals contribute zero through these switches.

The engine differentiates the complete energy with a native scalar
chain-rule calculation. Distances, coordination sums, angle polynomials,
splines, conjugation and dihedrals all supply analytic partial derivatives;
forces do not use finite energy differences. Bond-vector derivatives supply
the virial and handle periodic image crossings. The derivative calculation
is rebuilt for each snapshot, so a disappearing bond leaves no stale
neighbor or force data.

The scalar coefficients, angular polynomial coefficients and spline domains
are read from `CH.rebo`. The model checks the file's `REBO2` identifier.
REBO and AIREBO fits differ in scalar parameters and coordination-spline
knots, so their files are not interchangeable.

As in LAMMPS, the file's coordination polynomial sections are consumed and
validated, then replaced by the prescribed knot-based fit. Changing those
polynomial sections alone therefore does not change the calculation. The
native model stores the prescribed REBO knot values and first derivatives
and evaluates equivalent local cubic Hermite patches. Mixed knot
derivatives are zero. Local coordinates avoid cancellation from the
reference implementation's absolute-coordinate polynomial expansion.
Coordination domains are clamped as specified by the file; the native
force differentiates that clamp. All file coefficients needed at runtime
are embedded in JSON specifications and checkpoints. Restart does not
require the original potential file.

## Supported execution and units

Open boundaries, orthorhombic cells and restricted triclinic cells with
independently periodic directions are supported. The pair cutoff must fit
within half each periodic face spacing. Each pair uses one minimum image;
multiple images of the same atom are not summed. Neighboring bond vectors
supply the geometry of angle and dihedral interactions across cell faces.
Included atom overlaps are rejected.

For primitive cells with repeated neighbor images, use
[`REBOImages`](rebo-images.md). It builds complete three-hop chemical
environments and projects image forces and cell work onto the primary cell.

The model works with scalar/array NVE, minimization, NVT and the existing
native pressure controllers. Use NumPy for array dynamics, chain baths and
checkpoint files. This is a single-process reference kernel; its derivative
graph stores work proportional to the active many-body interactions.
Performance should be measured on the intended coordination and system
size. Distributed REBO kernels are not supplied.

The supplied parameter file uses eV and Angstrom. For native dynamics using
ps, convert masses to eV ps^2/Angstrom^2; the benchmark uses the reference
LAMMPS conversion 1.0364269e-4 per amu. The model does not assign physical
masses or infer chemistry from arbitrary element names.

## Validation and source references

The [reproducible benchmark](../benchmarks/rebo_materials.py) compares real
`CH.rebo` coefficients with LAMMPS on molecules, active nonplanar dihedral
corrections, fractional coordination, the carbon angular coordination
switch, a bond-breaking trajectory, graphene, triclinic diamond and NVT/NPT.
It also checks the independent isolated-dimer radial formula and exact
checkpoint continuation. [Recorded results](../benchmarks/results/rebo-materials/README.md).

Unit tests check analytic C-C, C-H and H-H energies/forces inside and across
the cutoff, Cartesian and six strain derivatives, bond-breaking continuity,
periodic images, rotation, permutation, null mappings, a spline polynomial
oracle, invalid files, minimization, scalar/array agreement and restart.
The configurations establish implementation agreement, rather than the
physical accuracy of the parameter set for an arbitrary chemical system.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_airebo.rst)
and `src/MANYBODY/pair_rebo.cpp`, `pair_airebo.cpp` and `pair_airebo.h` were
consulted at LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`.
Runtime comparisons use LAMMPS 22 Jul 2025 Update 4. The REBO model follows
Brenner et al., J. Phys.: Condens. Matter 14, 783 (2002), as described in
that manual and parameter file. LAMMPS is an external development reference
and is not a runtime dependency.
