# Native interaction coverage

All models on this page run inside MatterWeave. The Python reference engine
uses the standard library; FFT PPPM requires NumPy. NumPy also adds the array
integrator, thermostat chains and restart files. LAMMPS is used only for
external development validation.

Users can supply their own coordinates, masses, charges, particle types,
topology and coefficients through [JSON run files](run-files.md) or Python.
The engine does not infer a force field from coordinates. It now reads
[LAMMPS data files](system-import.md), with explicit supported
coefficient conversion. LAMMPS scripts, PDB and general force-field assignment
files are not yet supported.

| Family | Native classes / run-file styles |
| --- | --- |
| Pair interactions | `LennardJones`, `LennardJonesMixture`, `TabulatedPair`; `Morse` / `morse`, `Buckingham` / `buckingham`, `Yukawa` / `yukawa`, `SoftPair` / `soft` |
| Charges | `Coulomb` / `coulomb`, with `method` equal to `cut`, `debye`, or `dsf`; `Ewald` / `ewald`; FFT `PPPM` / `pppm` |
| Polar rigid particles | `DipoleCut` / `dipole_cut`: bare charge-charge, charge-dipole and dipole-dipole forces/torques; `DipoleField` / `dipole_field`: uniform external fields; [body moments](dipoles.md); `DipoleEwald` / `dipole_ewald`: periodic long-range forces, torques, background and full cell-work tensor; [conventions](dipole-ewald.md); `DipoleShiftedForce` / `dipole_sf`: smooth electrostatic cutoffs, pair scales and typed cutoffs; [quadratic-shift LJ composition](dipole-shifted.md); [all-image primitive cells](longrange-images.md) |
| Variable charges | `ChargeEquilibration` / `qeq`: native point or shielded charge equilibration; [QEq conventions](charge-equilibration.md); `ACKS2` / `acks2`: finite-range kinetic response and neutral dissociation; [ACKS2 conventions](acks2.md); `QTPIE` / `qtpie`, `RelativeQEq` / `qeq_relative`: Gaussian overlaps, relative uniform fields and complete energy derivatives; [conservative force conventions](overlap-charges.md) |
| Slater densities and ionic materials | `StreitzMintmire` / `streitz`: Wolf/DSF electrostatics, Slater/core integrals and variational charges, composable with EAM; `SlaterQEq` / `slater_qeq`: charge-fix kernels and conservative derivatives; [cutoff and reference conventions](streitz.md) |
| CTIP ionic materials | `CTIP` / `ctip`: shielded second-derivative shifted Coulomb energy, soft charge-bound penalties and variational response, composable with fitted EAM/FS; [solver and reference conventions](ctip.md) |
| Bonds | `HarmonicBonds` / `bonds`, `TypedBonds` / `typed_bonds`, `FENEBonds` / `fene_bonds`, `MorseBonds` / `morse_bonds` |
| Angles | `HarmonicAngles` / `angles`, `TypedAngles` / `typed_angles`, `CosineAngles` / `cosine_angles` |
| Torsions | `FourierDihedrals` / `dihedrals`, `TypedDihedrals` / `typed_dihedrals`, `OPLSDihedrals` / `opls_dihedrals`, `HarmonicImpropers` / `harmonic_impropers` |
| CHARMM molecular terms | `CharmmLennardJones` / `charmm_lj`, `UreyBradleyAngles` / `urey_bradley_angles`, `CharmmDihedrals` / `charmm_dihedrals`, `TypedImpropers` / `typed_impropers`; [conventions and peptide validation](charmm.md) |
| Class II molecular terms | `Class2LennardJones` / `class2_lj`, `Class2Bonds` / `class2_bonds`, `Class2Angles` / `class2_angles`, `Class2Dihedrals` / `class2_dihedrals`, `Class2Impropers` / `class2_impropers`: 9-6 LJ and all base class2 bonded cross terms; [conventions and validation](class2.md) |
| Metals | `EAM` / `eam`: DYNAMO funcfl, setfl alloy and Finnis-Sinclair files; `ADP` / `adp`: extended setfl angular-dependent alloys, [conventions](angular-metals.md) |
| Conventional MEAM | `MEAM` / `meam`: conventional element libraries and alloy parameters, screened angular density, second-neighbor reference functions, ZBL blending and analytic forces; [conventions](meam.md) |
| Multi-state MEAM | `MSMEAM` / `meam_ms`: 25-column libraries, primary and secondary angular-density channels, screened analytic forces and embedded restart; [conventions](ms-meam.md) |
| Spline MEAM | `SplineMEAM` / `meam_spline`: single/multicomponent spline-based angular density, native analytic forces and embedded file coefficients; [conventions](spline-meam.md) |
| Covalent materials | `StillingerWeber` / `stillinger_weber`, `Tersoff` / `tersoff`, plus `StillingerWeberMixture` / `stillinger_weber_mixture` and `TersoffMixture` / `tersoff_mixture` |
| Reactive hydrocarbons | `REBO` / `rebo`: second-generation C/H bond order, geometry-driven bond formation/breaking, angular/conjugation/dihedral corrections and analytic forces; [conventions](rebo.md) |
| Adaptive reactive hydrocarbons | `AIREBO` / `airebo`, `AIREBOMorse` / `airebo_morse`, `AIREBOBC` / `airebo_bc`: screened intermolecular terms, explicit torsion, Morse and bond-centric fits; [conventions](airebo.md) |
| Reactive variable-charge systems | `ReaxFF` / `reaxff`: conventional/low-gradient force fields, corrected bond orders, coordination, angles, torsion/conjugation, hydrogen bonds, shielded nonbonded interactions and variational QEq, ACKS2, QTPIE or relative-potential QEq charges; [conventions and charge/force differences](reaxff.md) |
| Geometry and constraints | Restricted triclinic cells, independently periodic lattice directions; `Rattle` fixed-distance constraints; `PeriodicImages` / `periodic_images`: all finite-cutoff images and self-image cell work for supported central pairs, including primitive cells; [scope and counting](periodic-images.md) |
| Rotating spheres and contacts | `State.radii`, `angular_velocities`; `GranularContact` / `granular`: Hooke/Hertz, damping, friction and persistent shear memory; full-body NVT, NPT in all four pressure modes and Langevin `omega` baths; [conventions and validation](sphere-contacts.md); `GranularSDS` / `granular_sds`, `GranularSDSPlane` / `granular_sds_plane`: modular sliding/Mindlin, SDS rolling and SDS/Marshall twisting with persistent memory; [resistance laws](granular-resistance.md); `MaterialContact` / `material_contact`, `MaterialPlane` / `material_plane`: material Hertz/DMT adhesion and Tsuji/restitution damping; [material conventions](material-contacts.md); `JKRContact` / `jkr_contact`, `JKRPlane` / `jkr_plane`: retained tensile bridges and history-dependent pull-off; [JKR equations](jkr-contacts.md) |
| Ellipsoids and liquid crystals | `State.semiaxes`, `quaternions`, `angular_momenta`; `GayBerne` / `gayberne`: analytic forces/torques, reversible rotation, NVE/NVT/NPT in all four pressure modes, rotational Langevin baths and exact restart; [scope and reference differences](ellipsoids.md) |
| Confinement and loading | `GranularPlane` / `granular_plane`: frictional walls with history and tangential motion; `UniformField` / `uniform_field`: selected gravity/force loading; [contact/loading conventions](walls-fields.md); `PlanarWall` / `planar_wall`: LJ 9-3/12-6/10-4-3, harmonic, Morse and integrated colloid confinement; [wall/coordinate-work conventions](planar-walls.md); `TabulatedWall` / `tabulated_wall`: user energy/force tables, conservative Hermite and reference linear/spline interpolation; [table conventions](tabulated-walls.md); `ExpressionWall` / `expression_wall`, `OutsideHarmonicWall` / `outside_harmonic_wall`: custom formulas and exterior harmonic restraints; [syntax and conventions](expression-walls.md); `RegionWall` / `region_wall`: sphere/plane/block/cylinder/cone/prism/ellipsoid contacts with analytic or user radial laws; [fixed geometry and work](region-walls.md), [more primitives](region-shapes.md); `OpenRegion`: removable faces and two-sided containers, reference or additive energy; [open geometry](open-regions.md); `MovingRegion`: rigid orientation, translation/rotation expressions and explicit driving work; [motion clock](moving-regions.md); `ReflectingWalls` / `reflecting_walls`: hard center reflection, single-pass or repeated-crossing fold; [integration conventions](reflection.md); `ThermalWalls` / `thermal_walls`: diffuse/Maxwell/CLL scattering, conveyors and exact random continuation; [thermal laws](thermal-walls.md) |
| Pressure control | `IsotropicNPT`; `AnisotropicNPT` / `npt.mode="aniso"`; `TriclinicNPT` / `npt.mode="tri"`; `AxisNPT` / `npt.mode="axes"`: selected/coupled normal lengths, partly periodic cells, chains, ramps and exact restart; [independent axes](anisotropic-pressure.md), [selected/coupled axes](axis-pressure.md), [shear](triclinic-pressure.md) |
| Nonhydrostatic loading | `StressNPT` / `npt.mode="stress"`: unequal normal and nonzero shear components, reference-cell work and resets; [scope](stress-control.md) |

Hard reflecting boundaries act as a discrete post-drift operator and have zero
continuous energy, force and virial.

Each conservative model supplies analytic Cartesian forces and all six global
virial components. Models can be added together, including multiple models
of the same style. The new models also work with the serial minimizer, except
that constrained minimization is rejected. New many-body, electrostatic and
triclinic calculations use reference kernels; their performance should not be
inferred from the optimized orthorhombic LJ benchmarks. MPI currently supports
orthorhombic LJ fluids and mixtures, rather than this entire table.

Charge equilibration is a complete electrostatic model. It may be composed
with charge-independent interactions; an additional charge-dependent model
is rejected because it would change the charge minimum.

## Molecular parameters and exclusions

`Morse(depth, alpha, length)` uses
`D * (exp(-2*alpha*(r-r0)) - 2*exp(-alpha*(r-r0)))`.
`Buckingham(amplitude, rho, dispersion)` uses `A*exp(-r/rho)-C/r^6`.
`Yukawa(amplitude, kappa)` uses `A*exp(-kappa*r)/r`.
`SoftPair(amplitude)` uses `A*(1+cos(pi*r/cutoff))` within the cutoff.
These classes accept `cutoff`, `cutoff_mode` (`none`, `energy_shift`,
`force_shift`), `search`, and `special_bonds`. Their default cutoff mode is
`none`; existing LJ models keep `energy_shift` as their default.

`FENEBonds(bonds, stiffness, maximum, epsilon, sigma)` adds a WCA repulsive
core to `-K*R0^2/2 * log(1-r^2/R0^2)`. MatterWeave rejects `r >= R0`;
LAMMPS regularizes extreme extension before reporting a failed bond.
`MorseBonds` instead uses `D*(1-exp(-alpha*(r-r0)))^2`, including the constant
offset that places the equilibrium energy at zero.

`CosineAngles(angles, stiffness)` uses `K*(1+cos(theta))`.
`OPLSDihedrals(dihedrals, coefficients)` takes four coefficients and uses the
standard alternating-sign OPLS cosine series, with a factor of one half.
`HarmonicImpropers(impropers, stiffness, chi0)` uses
`K/2*(chi-chi0)^2`, where `chi` is the unsigned angle between successive bond
planes, in `[0, pi]`. Its stiffness is twice the LAMMPS harmonic improper
coefficient. All angles are in radians. Undefined angular gradients at
singular geometries raise an error rather than applying a sine clamp.

Typed harmonic bonds take topology rows `[i,j,type]` and coefficients
`[type,K,r0]`; typed harmonic angles take `[i,j,k,type]` and `[type,K,theta0]`.
Both energies include the factor of one half. Typed Fourier dihedrals take
`[i,j,k,l,type]` and `[type,[[amplitude,multiplicity,phase],...]]`.
Particle indices in run files are zero-based; direct serial objects use
particle IDs. Coefficient type labels are independent of particle types.

`SpecialBonds(bonds, lj, coul)` computes separate LJ and Coulomb weights for
shortest paths of one, two and three edges. Both weight triples default to
one when omitted in run files. `lj` also scales the other short-range pair
models; many-body models do not apply pair exclusions. A zero LJ epsilon is
allowed, including for selected mixture species.

## Electrostatics

State and Frame store one charge per particle. The electrostatic conversion
constant is one and `dielectric` divides energy, force and virial. No unit
conversion or charge assignment is automatic.

The [periodic-image wrapper](periodic-images.md) sums all images for the
supported finite-cutoff central pair models, including cut/Debye/DSF Coulomb.
Its self images contribute energy and cell work, with zero center force.
Native DSF uses exact erfc; the source's interior polynomial introduces the
small raw differences recorded in that wrapper's benchmark.

`Coulomb` implements truncated bare Coulomb, Debye-screened Coulomb and damped
shifted-force electrostatics. DSF includes the charge-square self energy. DSF
exclusions subtract the missing bare Coulomb term, following LAMMPS, rather
than multiplying the entire shifted function by a weight.

`Ewald(cutoff, alpha, kmax)` is a direct real/reciprocal sum with conducting
external boundaries and self energy. It supports fully periodic triclinic
cells. `alpha` sets the splitting and `kmax` sets the integer reciprocal cube
`[-kmax,kmax]^3`; these are explicit convergence parameters, not an accuracy
request. Increase both convergence ranges as needed for the chosen alpha.
Direct use has nearest-image real interactions, with cutoff limited to
half the shortest periodic face spacing. [PeriodicImages](longrange-images.md)
includes every real image for Ewald/PPPM and the dipolar families, retaining
primary-cell reciprocal/self/background terms and self-dipole torque.
[Molecular weights](image-exclusions.md) subtract one nearest bare pair for
wrapped Ewald/PPPM/DipoleEwald, retaining interactions with periodic copies.
Nonneutral cells require
`neutralizing_background=True`; its background energy and virial are included.
The native [PPPM solver](mesh-electrostatics.md) provides an FFT alternative.
Neither solver yet implements a slab correction.

Ewald special weights subtract the missing nearest-image bare interaction
even outside the real cutoff. LAMMPS applies that correction through its
real-space neighbor list, so excluded bonds extending beyond that cutoff
can differ. Charge-zero overlaps contribute zero electrostatic energy;
overlapping nonzero charges raise an error.

## Metal and covalent potential files

```json
"potentials": [
  {"style": "eam", "file": "CuNi.eam.alloy", "format": "setfl",
   "type_elements": [[1, "Cu"], [2, "Ni"]]}
]
```

Paths are relative to the JSON file. EAM `format` is `setfl` (default),
`funcfl`, or `fs`. A funcfl file additionally accepts `element`; the default
name is `X`. Python has `EAM.from_funcfl`, `EAM.from_setfl`, and `EAM.from_fs`.
The mapping defaults to types 1, 2, ... in file element order. Reference
masses are exposed as metadata; supply particle masses separately.

Element metadata requires atomic number and mass; descriptive lattice
fields are optional in setfl, Finnis-Sinclair, funcfl and extended ADP
files. Metadata lines are kept separate so omitted lattice descriptions
cannot consume the first numeric table entry.

Embedding, density and `r*phi` tables are embedded in checkpoints. Cubic
Hermite interpolation uses the LAMMPS five-point interior nodal slopes.
Beyond the last sample, MatterWeave extrapolates linearly so reported forces
remain energy derivatives. This differs from radial clamping in LAMMPS in
some out-of-grid cases. The declared radial cutoff may extend one grid
interval past the last sample. The reader supports single funcfl files and
explicit alloy/FS tables, without automatic mixing of separate funcfl files.

For single-element SW or Tersoff files use, for example,
`{"style":"stillinger_weber","file":"Si.sw","element":"Si"}`.
Mixture styles accept `file` and `type_elements`; every active element triplet
must have coefficients. Element names are exact file labels (some Tersoff
files use names such as `Si(D)`). SW requires symmetric pair coefficients and
neighbor-exchange symmetric angular coefficients. Its file `tol` parameter
is read and validated, but the native calculation uses the full analytic
cutoff. Tersoff supports the original form with `m=1` or `m=3`, including
the angular and environment-length derivatives.

File values retain their original units, normally eV and Angstrom. Dynamics
still use `time = length*sqrt(mass/energy)` and temperature in energy units.
LAMMPS `metal` timesteps in ps and temperatures in kelvin must be converted
before using them here. Imported coefficients are expanded before a protocol
is saved, so restarting does not depend on retaining the original files.

## Cells and constrained dynamics

`Cell([lx,ly,lz], tilts=[xy,xz,yz], periodic=[True,True,True])` has lattice
vectors `(lx,0,0)`, `(xy,ly,0)`, `(xz,yz,lz)` and origin zero. Coordinates
remain unwrapped Cartesian positions. The minimum-image calculation searches
for the closest allowed lattice translation, including highly skewed cells.
Tilted or partially periodic cells currently use all-pair neighbor searches.
NumPy accepts a Cell as `box`; isotropic NPT requires an orthorhombic fully
periodic box. Dumps preserve restricted triclinic bounds and boundary flags.

`Rattle(bonds=[(i,j,distance),...], tolerance=1e-12, max_iterations=200)`
constrains selected distances. Serial NVE and NumPy fixed-cell NVE/NVT are
supported. Initial positions and velocities are projected onto the
constraint surface. Dependent constraint sets are rejected. A rigid triangle
can be described by its three edge lengths. Langevin, custom integration,
NPT and minimization with constraints are currently rejected explicitly.

Temperature and Nose-Hoover chain masses use `3*N-M` degrees of freedom for
`M` independent distance constraints. Additional temperature exclusions use
`extra_dof`. Constraint forces are separate from conservative forces in a
NumPy Frame (`constraint_forces`). Pressure adds their continuous holonomic
virial; LAMMPS reports a constraint impulse virial, differing at finite
timestep. Dumps currently report conservative forces for constrained runs.
Checkpoint version 14 stores new interactions, charges and general cells;
version 15 adds constraints. Older formats remain readable.

For sufficiently many independent small molecular clusters in orthorhombic
cells, NumPy batches projections and continuous-force solves. Dependent
projections retain scalar order. Small systems, large coupled clusters and
tilted cells retain the reference solver. Topology caches are reconstructed
on restart. [Agreement and measured speed](../benchmarks/results/constraints-and-charmm/README.md)

## Validation and remaining coverage

The [reproducible benchmark](../benchmarks/native_physics.py) compares matched
molecular trajectories, energies, forces and pressure tensors against LAMMPS
22 Jul 2025 Update 4. Static metal/covalent checks use 256-atom Cu, Cu-Ni and
Fe-P configurations and 216-atom Si, GaN and SiC configurations. These checks
establish agreement for the specified configurations, not universal accuracy
of a parameter set. Results and potential-file hashes are in
[native-expansion](../benchmarks/results/native-expansion/).

Run it from the repository root with NumPy and a development LAMMPS executable:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/native_physics.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out native-results
python3 -m unittest discover -s tests -v
```

Analytic checks include Coulomb pairs, the CsCl Madelung energy, a synthetic
EAM embedding energy and rigid rotors. Central differences check energy
gradients and diagonal/shear virials. Execution tests cover serial/NumPy
agreement, mixed species, constrained NVT, and exact checkpoint continuation.

LAMMPS coverage is not complete. Major remaining families include
COMB reactive models, FFT dipolar solvers,
extended charge dynamics and long-range charge-equilibration coupling,
machine-learned
potentials, additional aspherical particle models, plastic contact models,
axis-specific targets/damping with partial pressure control, selective tilt pistons and dilation groups,
additional force-field cross terms and constraints, image-resolved exclusions,
many-body/reactive image graphs, further system formats,
and distributed/accelerated kernels for the new physics. This page tracks
implemented behavior; it is not a claim of compatibility with arbitrary
LAMMPS systems.

## Manual and source references

The conventions above were checked against both manuals and implementations
in LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`.

| Feature | Manual | Implementation |
| --- | --- | --- |
| Radial pair laws | [Morse](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_morse.rst), [Buckingham](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_buck.rst), [Yukawa](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_yukawa.rst), [soft](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_soft.rst) | `src/pair_morse.cpp`, `src/pair_buck.cpp`, `src/pair_yukawa.cpp`, `src/pair_soft.cpp` |
| Electrostatics | [Coulomb](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst), [Ewald](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst) | `src/pair_coul_dsf.cpp`, `src/KSPACE/pair_coul_long.cpp`, `src/KSPACE/ewald.cpp` |
| Molecular terms | [FENE](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_fene.rst), [Morse bond](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_morse.rst), [cosine angle](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine.rst), [OPLS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_opls.rst), [improper](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_harmonic.rst) | Corresponding `src/MOLECULE/bond_*.cpp`, `angle_cosine.cpp`, `dihedral_opls.cpp`, `improper_harmonic.cpp` |
| Metal tables | [EAM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_eam.rst) | `src/MANYBODY/pair_eam.cpp`, `pair_eam_alloy.cpp`, `pair_eam_fs.cpp` |
| Covalent models | [SW](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_sw.rst), [Tersoff](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_tersoff.rst) | `src/MANYBODY/pair_sw.cpp`, `pair_tersoff.cpp` |
| Constraints and cells | [SHAKE/RATTLE](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_shake.rst), [triclinic cells](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Howto_triclinic.rst) | `src/RIGID/fix_rattle.cpp`, `src/domain.cpp` |
