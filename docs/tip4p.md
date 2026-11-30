# Implicit TIP4P and OPC charge sites

`TIP4PCharges` / `tip4p_charges` places oxygen charges at massless M sites,
evaluates a charge interaction there, and distributes the resulting forces
to the three physical atoms. No extra particles, masses or integration
coordinates are introduced. Lennard-Jones and bonded interactions continue
to act at the physical atoms. The [complete example](../examples/tip4p.json)
uses rigid water geometry, ions, a uniform field and exact continuation.
Its reduced-unit coefficients are a validation fixture, not a water fit.

```python
from math import pi
from matterweave import TIP4PCharges, Coulomb, ElectricField

water_charge = TIP4PCharges(
    waters=((0,1,2), (3,4,5)),  # oxygen, hydrogen, hydrogen IDs
    electrostatics=Coulomb(cutoff=4.5),
    distance=.15, bond_length=.9572, angle=104.52*pi/180,
)
water_field = TIP4PCharges(
    water_charge.waters, ElectricField((.02,-.01,.03)),
    distance=.15, bond_length=.9572, angle=104.52*pi/180,
)
```

Each physical atom retains its charge: oxygen carries the entire M-site
charge and the hydrogens carry their own charges. Other charged particles
remain at their physical coordinates. Water triples contain persistent
particle IDs and cannot share atoms. They need not have consecutive IDs or
particular type labels. `site_positions(state)` returns charge positions in
the state's particle order. No parameters or charges are inferred.

## Geometry and conservative projection

Let `a = distance/(bond_length*cos(angle/2))`. With the closest periodic
O-H displacements `d1` and `d2`, the source's linear geometry is

```text
M = O + a/2*(d1+d2)
F_O += (1-a)*F_M
F_H1 += a/2*F_M
F_H2 += a/2*F_M
```

The hydrogen forces include their direct charge forces as well. Equilibrium
`bond_length` and `angle` determine the fixed factor `a`; the actual
flexible bisector is not normalized. Thus an unconstrained distorted water
need not have actual O-M distance equal to `distance`. Native angles are
radians. `distance` is nonnegative, `bond_length` is positive and
`0 < angle < pi`. Zero distance gives ordinary point-charge evaluation.
Use cells in which the intended O-H bonds have unambiguous closest images.

The geometry transforms linearly under simultaneous coordinate and cell
strain. The charge-site kernel's complete virial therefore already gives
the physical atomic cell work. Cartesian gradients, all nine affine
derivatives, molecular image changes, atom order and persistent ID changes
are covered by independent tests.

For standard TIP4P geometry use `.15, .9572, 104.52*pi/180`; for OPC use
`.1594, .8724, 103.60*pi/180`. These specify geometry only. Charges, LJ
parameters, units, exclusions and any rigid constraints must match the
chosen published model separately. All quantities use native consistent
units; Coulomb conversion is one. For a conventional Coulomb constant `C`,
scale physical charges by `sqrt(C)` and divide a field expressed in
energy per physical charge per length by `sqrt(C)` to preserve electric work.

## Electrostatics and composition

The nested `electrostatics` accepts `Coulomb`, `CoulombShiftedForce`,
`Ewald`, `PPPM` or `ElectricField`. `PeriodicImages` may wrap any of these
charge pair kernels except `ElectricField`. Apply molecular exclusions to
the nested kernel; charge-site oxygen rows retain their oxygen IDs.
Finite image sums use `image_special_bonds` with explicit image labels.
The [primitive-cell control](../benchmarks/results/tip4p/README.md) compares
one water and its complete images against 64 explicit source waters.

Add LJ at physical oxygen/ion positions separately, with the corresponding
LJ exclusions. Do not also add ordinary physical-site electrostatics for
the same charges. For a field, add a second `TIP4PCharges` wrapping
`ElectricField`, using the same geometry. This ensures the oxygen's field
force acts at M and supplies the correct molecular torque.

Native Ewald is a supported extension: the pinned source's TIP4P pair
styles require `pppm/tip4p` rather than ordinary Ewald. Native PPPM retains
its existing [mesh conventions](mesh-electrostatics.md), including a
conservative analytic force without LAMMPS's approximate self-force
subtraction. Both analytic and ik source comparisons retain raw differences.
The benchmark separately accounts for the known real-space `erfc`
approximation and independently calculates the source self-force correction.
No source code is modified.

Fixed-cell rigid waters use `Rattle` distances for both O-H bonds and
`H-H = 2*bond_length*sin(angle/2)`. NVE, NVT and Langevin constraints work
with point, spherical and ellipsoidal particle centers. Flexible waters
also support NPT. [Constraint pressure](finite-constraints.md) uses
continuous holonomic forces; source RATTLE reports a finite-step impulse
virial. Source rigid force dumps include constraint impulses, so those
are not compared directly to native conservative force frames.

## Uniform electric fields

`ElectricField` / `electric_field` applies `F_i=q_i*field` and reports
`E=-sum(q_i*field dot unwrapped_position_i)`. Optional `particles` selects
persistent IDs; when nested in TIP4P, selecting an oxygen still distributes
its field force over all three physical atoms. The field is constant in
the laboratory frame. Intrinsic dipole moments use `DipoleField` separately.
Spatial/time expressions and source fix regions are not implemented here.

`virial_mode="none"` is the default, matching `fix efield`'s default
`fix_modify virial no`. `"position"` includes the full origin-dependent
moment `W_ab=sum(x_a*F_b)`, with independent lower off-diagonal components.
This is the affine derivative of the reported energy and can be
nonsymmetric. The pinned source field fixes tally the transposed upper
off-diagonal convention instead. The source field controls use the shared
default of excluding this external virial. Translating a charged system
changes its uniform-field energy by the expected net-charge electric work.

## Input and continuation

In run files, embed a nested `electrostatics` specification and explicit
`waters`, `distance`, `bond_length`, `angle`. For imported molecular data,
`topology="system"` reads `Angles` as H-O-H and converts each center to the
oxygen entry. `topology={"types":[1]}` selects water angle types in mixed
systems. Equilibrium geometry stays explicit. Top-level `special_bonds`
is passed to the nested charge kernel and ignored for electric fields.
Finite image exclusions must be supplied within the image kernel.

Topology, geometry, nested interactions, bath phase and constraint state
are embedded in checkpoints and staged protocols. Input files can be
removed after loading. Standard-library scalar runs support direct charge
kernels; FFT and checkpoint/array dynamics require NumPy.

## References and validation

The [benchmark](../benchmarks/tip4p.py) retains 25 unchanged source controls,
313 source frames and 66 exact continuations. It covers cut/mesh charges,
ions, physical-site LJ, uniform fields, flexible NVE/NVT/NPT, tilted-cell
mesh forces, rigid waters and primitive image sums. Independent electric
work, force and torque checks agree within `2e-15`. Conservative NVE
energy errors decrease approximately fourfold when halving the timestep.
[Measured differences and portable decks](../benchmarks/results/tip4p/README.md).

Consulted manuals at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[TIP4P pair styles](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_cut_tip4p.rst),
[TIP4P/OPC geometry](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Howto_tip4p.rst),
and [electric fields](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_efield.rst).
Source references are
[`PairTIP4PCut`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_tip4p_cut.cpp),
[`PairTIP4PLong`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pair_tip4p_long.cpp),
[`PPPMTIP4P`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pppm_tip4p.cpp),
[`PPPM` self forces](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pppm.cpp),
and [`FixEfieldTIP4P`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_efield_tip4p.cpp).

[Soft-core and reciprocal TIP4P charges](softcore-tip4p.md) extend
implicit charge-site projection to Beutler/Gapsys kernels, screened real
components, separate reciprocal sums and complete charge-only typed tables.
