# Soft-core and reciprocal implicit TIP4P charges

`TIP4PCharges` projects charge-only kernels onto explicit oxygen/hydrogen
atoms using the existing linear TIP4P/OPC geometry. It accepts
`SoftCoreCoulomb`, `SoftCoreEwaldReal`, `GapsysCoulomb`, `ReciprocalEwald`
and `ReciprocalPPPM`, as well as its existing electrostatic kernels.
Complete `RadialMixture` tables are accepted when every child is an
approved charge-only kernel. LJ terms belong in separate atom-center models.

```python
from matterweave import TIP4PCharges, SoftCoreEwaldReal, ReciprocalEwald

waters = ((0, 1, 2), (3, 4, 5))
real = TIP4PCharges(waters, SoftCoreEwaldReal(
    activation=.3, exponent=2., softness=.5, screening=.4, cutoff=4.5))
reciprocal = TIP4PCharges(waters, ReciprocalEwald(
    cutoff=4.5, alpha=.4, kmax=8))
potentials = [real, reciprocal]
```

Apply molecular exclusions to the real charge component as appropriate.
The example omits those exclusions so the geometry and composition are
visible. Production water examples below explicitly exclude intramolecular
bare Coulomb interactions. A zero molecular weight can retain a screened
real-space correction; it must be evaluated at the implicit charge sites.
Separate reciprocal kernels do not accept molecular corrections.

For an oxygen and two hydrogens, the M position is

```text
alpha = distance/(bond_length*cos(angle/2))
xM = xO + alpha/2*((xH1-xO) + (xH2-xO))
FO = (1-alpha)*FM
FH1 += alpha/2*FM
FH2 += alpha/2*FM
```

Hydrogen displacements use their nearest images relative to oxygen.
Flexible bond lengths do not renormalize the geometry parameter. The kernel
is evaluated at M positions for oxygen charges, and at physical atom
positions for other charges. Forces pull back through the linear geometry;
charge-site cell work already equals the projected atomic affine work.
Physical charges, masses and topology remain on the original atoms.
No virtual particle is added to a trajectory or integrator.

Soft-core activation and its endpoint meanings belong to the chosen charge
kernel. In particular, Beutler activation zero disables the corresponding
real-space component; it leaves separate reciprocal terms active. Gapsys
activation zero gives ordinary Coulomb. A charge path must be configured
explicitly if the desired endpoint annihilates complete physical charges.

For source `lj/cut/tip4p/long/soft`, use a separate
`SoftCoreLennardJones` or typed LJ table at atom centers, and the projected
`SoftCoreEwaldReal` at M sites. Match activation and exponent, choose separate
LJ and Coulomb softness, and set water-hydrogen LJ epsilon to zero. The source
style suppresses all H-involving LJ pairs. Native complete typed tables
make those zeros explicit. Use a projected `ReciprocalPPPM` for a full mesh
composition with matching screening and mesh settings.

`PeriodicImages` charge kernels and charge-only tables use the same site
geometry; physical image exclusions require `ImageSpecialBonds`.
Reciprocal models already sum their configured periodic images and are
used directly. Existing charge-kernel cutoffs, owner/pair limits and
solver/mesh bounds apply without changes.

Run-file style remains `tip4p_charges`, with a nested `electrostatics`
specification. Existing list/mapping forms, topology import and physical
checkpoint encoding carry the new compositions. Flexible water supports NVE/NVT/NPT and stochastic baths. Rigid RATTLE water
supports fixed-cell NVE, Nose-Hoover NVT and Langevin; rigid NPT remains
unsupported. Continuation retains full forces, charges,
constraint impulses, bath phase and protocol progress.

## Source references and validation

Both the manual and source were checked at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst),
[TIP4P manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_cut_tip4p.rst),
[pair_lj_cut_tip4p_long_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_cut_tip4p_long_soft.cpp),
and [pppm_tip4p.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pppm_tip4p.cpp).
The force projection, flexible geometry, true-distance screening, explicit
pair activation and atom-centered LJ convention follow those definitions.
Native accepts explicit persistent water IDs and complete typed tables;
source requires its oxygen-followed-by-two-hydrogens ID convention.

Source uses a polynomial complementary-error-function approximation;
native uses stable true screened kernels. Benchmarks retain the observed
small energy/force differences. Source and native files/executables are
unchanged. Mesh comparison uses the source-compatible `ik` differentiation
mode; native analytic differentiation remains available separately.

Examples cover [real-space soft water](../examples/softcore_tip4p.json),
[complete reciprocal composition](../examples/softcore_tip4p_full.json),
and [body-state storage](../examples/softcore_tip4p_body.json).
With NumPy installed, run [the example script](../examples/softcore_tip4p.py)
with `--input` and a new `--out` trajectory path.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_tip4p \
  --lmp build/reference-fep/lmp --out /tmp/softcore-tip4p-results
```

The [saved benchmark](../benchmarks/results/softcore-tip4p/README.md)
retains actual uniform/typed source trajectories in orthogonal and tilted
cells, activation endpoints, both exponent choices, softened/unsoftened
cores, LJ energy shifts and full reciprocal meshes. Independent linear
site projections, coordinate/cell energy derivatives, primitive images,
rigid/flexible physical continuation and deleted-input protocols are checked
separately.
