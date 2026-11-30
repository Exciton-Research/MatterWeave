# Public API and numerical conventions

[Generated constructor parameters](api-parameters.md) list model arguments and defaults.
The [support matrix](support-matrix.md) summarizes backend restrictions.

[Chunk reductions and spreading](chunk-values.md): real scalar/vector
statistics, label-based per-owner fields and explicit undefined defaults.

[Chunk correlations](chunk-correlations.md): fixed COM displacements,
velocity products, stable labeled references and explicit JSON restoration.

[Chunk mechanics](chunk-mechanics.md): mass centers, shape, finite inertia,
angular momentum, collective rotation and optional supplied force moments.

[Chunk kinetic analysis](chunk-kinetics.md): arbitrary label assignments,
per-chunk temperatures, COM/internal energies and global kinetic tensors.

[Region-selected temperature](region-kinetics.md): current region/group
intersections, kinetic diagnostics and spatial thermal rescaling.

[Rotation-removed temperature](rotation-kinetics.md): selected collective
drift/rotation removal, residual kinetic tensors and explicit DOF.

[Finite-particle kinetic analysis](finite-kinetics.md): selected intrinsic
spin temperatures, world tensors and separately retained source vectors.

[Velocity assignment](velocity-assignment.md): selected constants,
per-particle fields, preserved components, addition and clamped ramps.

[Configuration displacement](displacement.md) transforms unwrapped
positions and finite-body orientations with explicit group and unit controls.

[Seeded velocity initialization](velocity-initialization.md) creates
mass-scaled uniform/Gaussian fields with explicit stream conventions.

[Temperature rescaling](temperature-scaling.md) adjusts selected thermal
motion while retaining prescribed and COM velocity biases.

[Snapshot momentum correction](momentum.md) removes selected COM components
and orbital rotation while preserving particle spin and state metadata.

[Group force moments](force-moments.md) measure selected force, torque
decompositions and power from explicit samples or a native evaluation.

[Spatial kinetic profiles](profile-kinetics.md) measure binned flow means,
thermal tensors and per-bin temperatures with explicit degrees of freedom.

[Streaming velocity fields](velocity-bias.md) supply ramp and cell-rate
biases for temperature and kinetic tensor measurements.

[Selected kinetic analysis](kinetic-analysis.md) measures translational
temperatures and tensors with component, drift and streaming biases.

[Group dipole measurement](dipole-analysis.md) combines unwrapped charge
positions, permanent moments and charged-group center corrections.

[Contact and force fabric](fabric.md) measures dimensionless contact,
branch and force tensors from selected contacts or explicit samples.

[Contacts and rattlers](contact-analysis.md) count sphere contacts and
remove under-coordinated sites with explicit convergence diagnostics.

[Angular distributions](angular-distribution.md) measure typed neighbor
angles with inclusive shells, molecular exclusions and complete images.

[Collective group rotation](group-rotation.md) supplies minimum-norm angular
velocities, rotational energies and retained-mode diagnostics.

[Group inertia and angular momentum](mass-rotation.md) include the
parallel-axis and intrinsic finite-particle contributions.

[Displacements and correlations](correlations.md) compare explicit snapshots
by ID, including drift removal and saved running-average references.

[Mass centers and gyration](gyration.md) measure unwrapped weighted positions,
center velocities, Cartesian tensors and principal shape invariants.

[Pair entropy](pair-entropy.md) returns local radial entropy with explicit
density neighborhoods, Gaussian smoothing and optional neighbor averaging.

[Ackland analysis](ackland.md) returns crystal classes, angular histograms
and adaptive radial shells with both source algorithm variants.

[SNAP](snap.md) supplies spectral bispectra, atomic energies, analytic
forces and embedded model files for periodic runs and restart.

[Hexatic order](hexatic.md) calculates projected complex phases using
full 3D neighbor distances, selected centers and periodic images.

[Connectivity functions](connectivity.md) label cutoff clusters, active-bond
fragments and aggregates using exact minimum particle IDs.

[Common-neighbor analysis](common-neighbors.md) returns geometric crystal
classes, shell counts and physical-neighbor signatures.

[Bond-orientational functions](orientation.md) calculate Q_l, W_l,
normalized harmonics and connected coordination from snapshots.

[Snapshot structure functions](structure.md) analyze native states without
a potential: coordination_numbers, centrosymmetry and radial_distribution.

All names below are available directly from `matterweave`.

| API | Meaning |
| --- | --- |
| `State(ids, masses, positions, velocities, cell=None, step=0, types=None, charges=None, removed_dof=0)` | Immutable snapshot. Supply one unique integer ID, positive finite mass, Cartesian position, and Cartesian velocity per particle. Each vector has three finite components. Charges default to zero. |
| `Cell(lengths, tilts=(0,0,0), periodic=(True,True,True))` | Orthorhombic or restricted triclinic cell with positive side lengths and independently periodic lattice directions. Omit the cell for open boundaries. |
| `state.displacement(i, j)` | Position at storage index `i` minus position at index `j`, with the minimum image applied when a cell is present. `cell.minimum_image(delta)` applies the same operation to a displacement vector. |
| `state.kinetic_energy` | Translational kinetic energy plus rotational energy for spheres or ellipsoids. Both components are available separately. |
| `kinetic_temperature(frame, extra_dof=0)` | Translational temperature `2*K_trans/(3*N-removed_dof-extra_dof)` for a State or Frame, excluding spin. Constraints set `removed_dof` automatically. Returns zero for zero degrees of freedom. |
| `Potential` | Protocol for a term implementing `evaluate(state)`. Conservative custom terms and native velocity-dependent contacts can satisfy it. |
| `Ewald(..., slab_factor=None)`, `PPPM(..., slab_factor=None)` | Periodic charge solvers; a factor greater than one enables periodic-x/y, open-z vacuum-extended slabs with xy tilt and neutral/charged corrections. [Equations, pressure and scope](slab-electrostatics.md) |
| `DipolePPPM(cutoff, dipoles, alpha=.8, dielectric=1., mesh=(32,32,32), order=6, differentiation="analytic", ...)` | FFT permanent charge/dipole forces, torques, full cell work, image sums and neutral/charged slabs. [Controls, equations and validation](polar-mesh.md) |
| `Evaluation(energy, forces, virial=None, charges=None, torques=None, contact_history=None, virial_lower=None)` | Energy and forces, optional six-component virial, equilibrated charges, finite-particle torques and contact memory. `virial_lower` stores yx,zx,zy for noncentral conservative forces; omission assumes a symmetric virial. |
| `State(..., radii=None, angular_velocities=None, contact_history=())` | Optional finite-size solid spheres with spin, inertia and separate translational/rotational energies. [Sphere conventions](sphere-contacts.md) |
| `GranularContact(...)` | Hooke/Hertz normal contacts, mass-weighted damping, Coulomb friction and optional shear history. [Parameters](sphere-contacts.md) |
| `DipoleCut(cutoff, dipoles, dielectric=1., include_charge_charge=True, special_bonds=None)` | Bare electrostatic multipoles with body-fixed moment rows `(type,mux,muy,muz)`, analytic forces/torques and full virials. [Conventions](dipoles.md) |
| `DipoleField(field, dipoles, particles=None, virial_mode="none")` | Uniform electric-field force, torque and conservative energy for selected rotating bodies. [Conventions](dipoles.md) |
| `GranularPlane(...)`, `UniformField(...)` | Planar granular confinement and uniform acceleration/force loading with particle selection. [Parameters](walls-fields.md) |
| `ChargeEquilibration(coefficients, ...)` | Point or shielded variable charges with atomic self energy and matched pair forces. [Parameters and charge constraints](charge-equilibration.md) |
| `ADP.from_file(path, type_elements=())` | Extended setfl angular-dependent metal/alloy potentials, including explicit excluded types. [Conventions](angular-metals.md) |
| `SplineMEAM.from_file(path, element=None, type_elements=())` | Native single/multicomponent spline MEAM with angular density, actual-knot cubic splines and analytic forces. [Conventions](spline-meam.md) |
| `MEAM.from_files(library_file, parameter_file=None, elements=..., type_elements=())` | Native conventional MEAM with screened angular densities, alloy mixing, second-neighbor reference functions and ZBL blending. [Conventions](meam.md) |
| `MSMEAM.from_files(library_file, parameter_file=None, elements=..., type_elements=())` | Native multi-state MEAM with primary minus secondary angular invariants and 25-column libraries. [Conventions](ms-meam.md) |
| `REBO.from_file(path, type_elements=())` | Native second-generation C/H reactive bond order, angular/conjugation/dihedral terms and analytic forces. [Conventions](rebo.md) |
| `AIREBO.from_file(path, cutoff_scale=3, lj=True, torsion=True, cutoff_min=None, type_elements=())` | Adaptive REBO with screened intermolecular forces and explicit torsion; `AIREBOMorse` and `AIREBOBC` provide Morse and bond-centric variants. [Conventions](airebo.md) |
| `ReaxFF.from_file(path, type_elements=(), lgvdw=False, control_file=None, charge_method="qeq", **options)` | Full reactive energy, analytic forces/virials and variational QEq or ACKS2 charges from conventional or low-gradient force fields. [Conventions and solver options](reaxff.md) |
| `ACKS2(coefficients, bond_softness, cutoff=10, taper_start=0, coupling=14.4, tolerance=1e-11, max_iterations=1000, energy_scale=1)` | Complete shielded charge model with finite-range kinetic softness, neutral dissociation and auxiliary potentials. [Equations, file syntax and solver scope](acks2.md) |
| `QTPIE(coefficients, cutoff=10, coupling=14.4, total_charge=0, tolerance=1e-11, max_iterations=500, field=(0,0,0), field_scale=1, energy_scale=1)` | Gaussian-overlap charge model with complete effective-electronegativity energy derivatives; `RelativeQEq` implements the relative-potential field variant with the same arguments. [Conventions and ReaxFF integration](overlap-charges.md) |
| `StreitzMintmire.from_file(path, type_elements=(), cutoff=12, alpha=.3, summation="dsf", taper_width=0, **options)` | Complete Slater-density/core electrostatics with variational charges; compose with a fitted EAM/material potential. `SlaterQEq` exposes the reference charge-fix kernel separately. [Units, derivatives and reference differences](streitz.md) |
| `CTIP.from_file(path, type_elements=(), cutoff=12, alpha=.3, tolerance=1e-11, max_iterations=1000, max_cycles=50, **options)` | Shielded second-derivative shifted Coulomb energy and soft charge-bound penalties, with converged nonlinear charge response. [Equations, solver and EAM/FS composition](ctip.md) |
| `DipoleEwald(cutoff, dipoles, alpha=.8, kmax=7, dielectric=1, neutralizing_background=False, include_charge_charge=True, special_bonds=None, slab_factor=None)` | Periodic long-range charge/dipole energy, forces, body torques and full cell-work tensor; [convergence and scope](dipole-ewald.md), [neutral/charged slabs](charged-dipole-slabs.md). |
| `DipoleShiftedForce(cutoff, dipoles, dielectric=1, include_charge_charge=True, special_bonds=None, coefficients=(), mix="geometric")` | Smooth electrostatic energy, forces and torques; optional typed cutoff/scale rows; [quadratic LJ composition](dipole-shifted.md). |
| `AnisotropicNPT(temperature, pressure, tdamp, pdamp, ...)` | Independent x/y/z box lengths under a common pressure, with chains and ramps. [Equations and scope](anisotropic-pressure.md) |
| `AxisNPT(..., axes=("x","y","z"), couple="none", axis_controls=())` | Selected/coupled orthorhombic lengths and individual targets/damping. [Work conventions](axis-pressure.md), [individual controls](axis-controls.md) |
| `TriclinicNPT(..., shear_axes=("xy","xz","yz"))`, `StressNPT(...)` | Selected shear generators with all normal pistons. [Affine motion and pressure work](selective-shear.md) |
| `IsotropicNPT(..., dilate_particles=None)` and all NPT subclasses | Select which centers follow affine cell remaps. [Selection and ensemble scope](dilation-groups.md) |
| `LongRangeQEq(coefficients, electrostatics=Ewald(), ...)` | Variational atomic charges against complete Ewald/analytic PPPM energy, including image/slab corrections. [Conventions](longrange-qeq.md) |
| `PDBWriter(path, ...)`, `write_pdb(path, frames, ...)` | Bounded PDB coordinate ensembles with explicit elements, residues, formal charges and bonds. [Fields and limits](pdb-export.md) |
| `read_xyz(path, mass_by_element=..., ...)`, `read_pdb(path, mass_by_element=..., ...)` | Explicit coordinate import with model/frame selection, supplied masses and optional PDB topology/cell. [Formats and limits](coordinate-formats.md) |
| `read_extxyz(path, frame=0, ...)`, `iter_extxyz(path, ...)` | Declared extended XYZ columns, written or supplied masses, cell/basis conversion, periodicity and typed reference metadata. [Conventions](extxyz-import.md) |
| `CosineSquaredAngles(angles, coefficients)`, `CosineDeltaAngles(...)`, `FourierAngles(...)` | Typed molecular bending with native radians, source coefficient import and analytic forces/work. [Equations](molecular-angles.md) |
| `ExpandedFENEBonds(bonds, coefficients)` | Typed shifted nonlinear polymer springs, repulsive WCA, molecular exclusions and source data coefficients. [Equations](expanded-fene.md) |
| `Colloid(coefficients, ...)` | Integrated sphere/sphere, sphere/solvent and solvent/solvent forces with typed diameters, cutoffs, molecular/image weights and source PairIJ import. [Equations](colloid.md) |
| `YukawaColloid(coefficients, kappa=..., ...)` | Surface-separation screening with mechanical radii, stable shifts, polydispersity and DLVO composition. [Equations](surface-screening.md) |
| `BornMayerHuggins(...)`, `RadialMixture(pairs, ...)` | Born ionic radial forces and explicit typed tables of Morse/Buckingham/Born/Yukawa/soft children with individual cutoffs and source coefficient import. [Equations](radial-mixtures.md) |
| `MinimizationSettings(..., amax=.1, rotation_scale=1.)` | Cartesian and quaternion relaxation with bounded rotation steps. [Orientation work](orientation-minimization.md) |
| `minimize(..., constraints=Rattle(...))` | Projected fixed-distance center relaxation with independent body rotations. [Conventions](constrained-minimization.md), [finite particles](finite-constraints.md) |
| `RESquared(coefficients, well_depths, special_bonds=None)` | Integrated finite ellipsoid Hamaker interaction with analytic forces, torques, full work and image sums. [Equations and scope](resquared.md) |
| `NeuralNetworkPotential(symmetry_functions, networks, ...)` | Typed atomic neural energies with analytic forces/work, normalization, offsets and native JSON weights. `symmetry_values` and `atomic_energies` expose the decomposition. [Model format](neural-networks.md); [trained n2p2 reader](n2p2-import.md) |
| `TersoffZBL.from_file(path, element=...)`, `TersoffZBLMixture.from_file(path, type_elements=())` | Covalent bond order blended with screened nuclear repulsion, analytic forces/work and embedded triplet coefficients. [Units and scope](tersoff-zbl.md) |
| `TersoffModified.from_file(path, element=..., constant_term=False)`, `TersoffModifiedMixture.from_file(path, type_elements=(), constant_term=False)` | MOD/MOD-C cutoff, angular response, independent bond exponents and optional c0; [files and equations](tersoff-modified.md) |
| `ShiftedTersoff(pair, shift)` | Shift all covalent radial functions while retaining actual bond angles and conservative work; [geometry and scope](shifted-tersoff.md) |
| `InducedDipoles(polarizabilities, electrostatics, field=(0,0,0), tolerance=1e-11)` | Stable mutual point polarization with full self-energy and relaxed forces/torques/work, including [shifted-force](shifted-induced.md) and Ewald/FFT kernels. `solve`, `space_dipoles` and `induced_dipoles` expose the solution. [Equations and scope](induced-dipoles.md) |
| `PolarizableQEq(coefficients, polarization, total_charge=0, particles=None, tolerance=1e-10)` | Joint constrained charge and induced-dipole minimum with complete cross response, atomic/self energies and exact continuation. [Equations and scope](polarizable-qeq.md) |
| `TholeCorrection(cutoff, pairs, coefficients, damping=2.6, dielectric=1)` | Explicit core/Drude induced-charge screening overlay; compose with Coulomb and zero-rest-length springs. `DrudeSpecialBonds` supplies inherited molecular exclusions. [Equations and scope](drude-thole.md) |
| `DrudeLangevin(temperature, damp, seed, pairs=..., drude_temperature=.001, drude_damp=.02, drude_seed=2)` | Independent hot center/cold internal force baths and exact continuation. `drude_kinetics` or `bath.kinetics` splits kinetic energy and temperature. [Equations and scope](drude-baths.md) |
| `read_lammps_dump(path, frame=0, mass_by_type=(), orientation_frame="restricted")`, `iter_lammps_dump(...)` | Custom-dump input with cell/origin/image conversion, finite-particle columns and [general cells](general-dump.md). [Formats](dump-import.md) |
| `read_lammps_data(path, ...)` | Native data styles, typed molecular topology, mixed point/body state and [general triclinic data](general-data.md). [Import conventions](system-import.md) |
| `PlanarWall(face="zlo", position=0, method="lj93", epsilon=1, sigma=1, cutoff=2.5, alpha=1, length=1, cutoff_mode="energy_shift", particles=None, virial_mode="wall", allow_periodic=False)` | Six analytic confinement laws, reaction forces, stable shifts and explicit wall/coordinate-work moments. [Equations and conventions](planar-walls.md) |
| `TabulatedWall(distances, energies, forces, interpolation="hermite", ...)` | User wall tables with conservative cubic energies/forces, LAMMPS linear/spline modes and embedded file input. [Parameters and conventions](tabulated-walls.md) |
| `ExpressionWall(expression, parameters=(), ...)`, `OutsideHarmonicWall(epsilon=1, cutoff=None, ...)` | User formulas with analytic derivatives and exterior-only harmonic restraints, with optional source-compatible finite bands. [Equations and differences](expression-walls.md) |
| `RegionWall(region, wall=PlanarWall(), particles=None, virial_mode="wall")` | Fixed sphere, plane, block, cylinder, cone, prism or ellipsoid confinement with analytic/table/formula laws and full coordinate work. [Region parameters](region-walls.md), [additional shapes](region-shapes.md) |
| `OpenRegion(region, open_faces, mode="reference")` | Open block/prism/cylinder/cone containers, two-sided remaining surfaces and optional additive energy. [Passage and contact conventions](open-regions.md) |
| `BinaryDumpWriter(path, ...)`, `write_lammps_binary_dump(path, frames, ...)` | Exclusive full-precision binary custom trajectories, both byte orders, direct cell vectors, metadata and current point/sphere/body fields. [Format and options](binary-export.md) |
| `read_lammps_binary_dump(path, frame=0, ...)`, `iter_lammps_binary_dump(path, ...)` | Bounded binary custom imports with original header/numeric rows, cell/image conversion, finite-particle fields and explicit legacy metadata. [Layouts and options](binary-dump.md) |
| `Recenter`, `RecenterResponse` | Ordered mass-center coordinate correction before new forces, with explicit reference/unit modes and finite-particle continuation. [Options](recenter.md) |
| `XYZWriter`, `write_xyz`, `iter_xyz` | Plain coordinate trajectories, source-compatible labels and streaming strict-symbol input. [Options and limits](xyz-export.md) |
| `ExtendedXYZWriter`, `write_extxyz` | Full-precision declared-column trajectories with native physical snapshot fields. [Options and conventions](extxyz-export.md) |
| `MinimizationSettings(method="hftn", ...)` | Hessian-free truncated Newton trust-region relaxation with geometric bounds and retained physical phase. [Algorithm and differences](hftn.md) |
| `FIRESettings(...)`, `MinimizationSettings(method="fire", fire=...)` | Adaptive FIRE/ABC-FIRE with four integrators, bounded geometry and preserved MD phase. [Options and algorithm](fire.md) |
| `MinimizationSettings(method="quickmin", dt=.005, ...)` | Explicit-Euler damped minimization with mass preconditioning, bounded displacement/rotation, static/distance subspaces and preserved real MD phase. [Algorithm and options](quickmin.md) |
| `read_gro`, `iter_gro`, `GROWriter`, `write_gro` | GRO centers/velocities with explicit masses, names, unit scales, cell conversion and bounded records. [Format and workflow](gro.md) |
| `FlowTemperatureControl(control, flow, ...)` | Deterministic or CSVR/CSLD control of thermal motion relative to a current-cell flow field. [Conventions](flow-temperature-control.md) |
| `flow_velocity_bias(state, flow)` | Current-cell streaming field with primary/unwrapped coordinates and explicit origin control. [Conventions](flow-thermal.md) |
| `flow_kinetics(state, flow, ...)` | Translational thermal temperature and tensor after flow and optional COM removal. |
| `flow_temperature_rescaling(state, flow, target, ...)` | Bias-preserving snapshot temperature change with before/after diagnostics; rescale_flow_temperature returns its State. |
| `CellFlow(axial_rates=..., shear_rates=...)` | Exact constant lower-triangular velocity-gradient evolution, coupled shear and saved current geometry. [Conventions](cell-flow.md) |
| `CellSchedule.from_state(state, times, axial=..., tilt=..., volume_axes=...)` | Piecewise linear cell and shear targets with held final geometry and an embedded absolute-step clock. [Conventions](cell-schedule.md) |
| `CellPolynomial.from_state(state, axial=..., tilt=..., volume_axes=...)` | Polynomial cell and shear targets with bounded embedded coefficients and saved absolute-step clock. [Conventions](cell-polynomial.md) |
| `CellOscillation.from_state(state, axial=..., tilt=..., volume_axes=...)` | Frozen-reference periodic cell and shear targets with saved absolute-step phase. [Conventions](cell-oscillation.md) |
| `CellDeformation(..., volume_axes=('y','z'), reference_lengths=...)` | Frozen-volume axial deformation with one/two free lengths and retained reference aspect ratio. [Conventions](volume-deformation.md) |
| `CellDeformation.from_state(state, ...)`, `.to_cell(state, cell, duration, ...)` | Captured engineering strain references and constant rates to a specified endpoint cell. [Conventions](engineering-deformation.md) |
| `CellDeformation(axial_rates=..., tilt_rates=..., ...)`, `CellDeformationResponse` | Per-step length/tilt velocity or true rates, selected coordinate remapping and complete cached continuation. [Conventions](cell-deformation.md) |
| `BerendsenPressure(pressure, damping_time, ...)`, `BerendsenPressureResponse` | End-step orthogonal cell relaxation with coupled/selected axes, ramps, partial dilation and complete cached continuation. [Conventions](berendsen-pressure.md) |
| `read_yaml(path, ...)`, `iter_yaml(path, ...)`, `YAMLData` | Bounded source/native YAML trajectories with cell/image recovery, physical fields and immutable reference observations. [Conventions](yaml-import.md) |
| `YAMLWriter(path, ...)`, `write_yaml(path, frames, ...)` | Full-precision source-schema YAML document streams with native physical fields and optional thermo observations. [Conventions](yaml-export.md) |
| `read_cfg(path, ...)`, `CFGData` | Bounded extended CFG input with explicit periodicity, cell/display recovery, physical auxiliary fields and immutable reference properties. [Conventions](cfg-import.md) |
| `CFGWriter(path, ...)`, `write_cfg(path, frames, ...)` | Separate AtomEye snapshots with explicit type labels, scaled cell geometry, auxiliary owner fields and unwrapped display expansion. [Conventions](cfg-export.md) |
| `EwaldReal(cutoff, ...)`, `DipoleEwaldReal(cutoff, dipoles, ...)` | Screened real-space charge/multipole contributions, source molecular weights and stable cancellation limits. [Real-space conventions](ewald-real.md) and [primitive-cell images](ewald-real-images.md) |
| `ReciprocalDipoleEwald(cutoff, dipoles, ...)`, `ReciprocalDipolePPPM(...)` | Partial charge/dipole Fourier/mesh contributions with body torques, self terms and all nine work components. [Reciprocal multipoles](reciprocal-dipoles.md) |
| `ReciprocalEwald(...)`, `ReciprocalPPPM(...)` | Fourier/mesh, self, background and optional slab contributions without real-space Coulomb pairs. [Partial energy conventions](reciprocal-only.md) |
| `ZeroPair(cutoff, ...)`, `ZeroPairNeighbor` | Identically zero pair forces, type-cutoff mixing, half/full neighbors and retained exclusion weights. [Cutoffs and observation](zero-pair.md) |
| `ZeroBonds`, `ZeroAngles`, `ZeroDihedrals`, `ZeroImpropers` | Typed topology, optional bond/angle references and identically zero bonded energy, forces and virial. [Zero bonded styles](zero-bonded.md) |
| `TFMCIntegrator(delta, temperature, seed, ...)`, `tfmc_attempts(frame)` | Force-biased Monte Carlo with mass scaling, geometric corrections and complete proposal state. [Sampling conventions](tfmc.md) |
| `PronyLangevinIntegrator(temperature, terms, seed, ...)`, `prony_auxiliary(frame)`, `prony_force(frame)` | Source GLD memory forces, initialization, noise projection and complete auxiliary/RNG phase. [Prony coefficients, noise and restart](prony-langevin.md) |
| `ForceFreeIntegrator(particles=...)`, `DisplacementLimitedIntegrator(max_displacement, ...)`, `displacement_limit_events(frame)` | Prescribed drift or capped point Verlet with preserved physical forces and portable reset counts. [Updates, limits and continuation](verlet-controls.md) |
| `IsokineticIntegrator(max_atoms=...)`, `isokinetic_target(frame)` | Global Gaussian isokinetic point integration with a captured positive kinetic shell. [Force flow, limits and continuation](isokinetic.md) |
| `GJFIntegrator(temperature, damping_time, seed, ...)`, `gjf_timestep(damping_time,c2)`, `gjf_onsite(frame)` | Eight GJ methods and saved on-site/half-step velocity phase. [Coefficients, timestep and diagnostics](gjf.md) |
| `BAOABIntegrator(temperature, damping_time, seed, ...)`, `baoab_heat(frame)` | BAOAB point integration, mass-weighted noise projection and complete bath phase. [Split, target clock and heat](baoab.md) |
| `GeneralizedLangevinIntegrator(drift, temperature, seed, ...)`, `gle_auxiliary(frame)`, `gle_heat(frame)`, `read_gle_matrix(path)` | Matrix OU/Verlet/OU point motion with auxiliary momenta, fixed covariance and saved bath phase. [Matrices, cadence and initialization](generalized-langevin.md) |
| `FastForwardLangevinIntegrator(temperature, damping_time, seed, ...)`, `fast_forward_heat(frame)` | OU/Verlet/OU point motion, four flips and saved random/heat phase. [Ordering, target clock and limits](fast-forward-langevin.md) |
| `CSLDTemperature(temperature, damping_time, seed, ...)` | Normalized Gaussian velocity mixing, zero-field heating and retained thermal biases. [Finite-step law and source audits](csld.md) |
| `CanonicalVelocityRescale(temperature, damping_time, seed, ...)` | End-of-step CSVR kinetic transition, selected thermal biases and exact absolute-step random continuation. [Law and diagnostics](canonical-rescale.md) |
| `BrownianSphereIntegrator(temperature, friction, rotational_friction, seed, ...)` | Geometric/projection spherical directors with laboratory noise and complete phase restoration. [Schemes and limits](brownian-sphere.md) |
| `BrownianBodyIntegrator(temperature, friction, rotational_friction, seed, ...)` | Body-frame mobility, normalized quaternion Euler diffusion and complete mixed-body continuation. [Geometry and phase](brownian-body.md) |
| `BrownianIntegrator(temperature, friction, seed, ...)` | Fixed-cell point Brownian drift, uniform/Gaussian noise and automatically restored random phase. [Law and limits](brownian.md) |
| `SelfAlignment(magnitude, mode='quat', ...)` | Intrinsic orientation/velocity alignment torques, signed spin power and complete continuation. [Modes and phase](self-alignment.md) |
| `SelfPropulsion(magnitude, mode='velocity', ...)` | Active velocity, explicit-vector or quaternion-directed forces, signed power and complete force moments. [Modes and phase](self-propulsion.md) |
| `BerendsenTemperature(temperature, damping_time, ...)` | Completed-step weak temperature coupling, retained group/COM/component biases, active timesteps and per-action heat diagnostics. [Equations and options](berendsen.md) |
| `HeatDrive(rate, every=1, particle=False, particles=None, region=None, ...)` | Scheduled signed HEX rates, optional particle expressions, current event timesteps, actual heat/momentum diagnostics and exact continuation. [Definitions and controls](heat-drive.md) |
| `TemperatureRescale(temperature, every=1, window=0, fraction=1, remove_com=False, ...)` | Scheduled translational temperature scaling, component/group/region selection, explicit ramp clocks and per-action thermal energy diagnostics. [Definitions and controls](temperature-rescale.md) |
| `MomentumControl(every=1, linear=(1,1,1), angular=False, rescale=False, particles=None, region=None)` | Scheduled mass-center/orbital velocity correction after the complete step, optional translational energy restoration and exact impulse-phase continuation. [Definitions and controls](momentum-control.md) |
| `OneWayGate(region, direction="x", every=1, particles=None, max_atoms=1000000)` | Scheduled direction reversal in current region volumes after the complete step, with preserved kinetic energy and exact impulse-phase continuation. [Definitions and controls](one-way.md) |
| `FlowMomentumConstraint(directions=(True,True,True), particles=None, max_atoms=1000000)` | Ordered mass-weighted force balance for constant group flow momentum, with measured correction work and exact continuation. [Definitions and controls](flow-momentum.md) |
| `GroupTorqueDrive(torque, particles=None, eigen_tolerance=1e-12, virial_mode="none", parameters=())` | Collective center-force torque with rigid acceleration, singular-mode residuals and exact driven continuation. [Definitions and controls](group-torque.md) |
| `DensityModeBias(wavevector, stiffness, target, particles=None, coordinates="wrapped", virial_mode="none")` | Conservative collective Fourier-amplitude umbrella, captured reciprocal modes, full optional cell work and exact continuation. [Definitions and controls](density-bias.md) |
| `BreathingRegion(region, radius, parameters=(), start_step=0)` | Prescribed sphere/cylinder radius with analytic shape work, composed rigid motion and MDR contact velocity. [Radius and continuation](breathing-regions.md) |
| `MovingRegion(region, displacement=(0,0,0), origin=(0,0,0), axis=(0,0,1), angle=0, parameters=(), start_step=0)` | Rigidly oriented or driven primitive/open regions with analytic step derivatives and exact phase restart. [Clock, pose and driving work](moving-regions.md) |
| `ReflectingWalls(walls=(("zlo",0),), particles=None, mode="single")` | Hard specular center reflection after drift, optional multiple-crossing fold, ensembles and embedded restart. [Integration and energy conventions](reflection.md) |
| `ThermalWalls(walls=(("zlo",0),), particles=None, temperature=1, seed=1, method="diffusive", velocity=(0,0,0), accommodation=1)` | Diffuse/Maxwell/CLL center scattering, tangential conveyors, conditional velocity kernels and exact random continuation. [Equations and conventions](thermal-walls.md) |
| `GranularSDS(normal_stiffness=1e4, normal_damping=0, damping="mass_velocity", tangential="linear_history", rolling=None, twisting=None)` / `GranularSDSPlane(..., axis="z", position=0, side="lower", wall_velocity=(0,0,0), particles=None)` | Modular Hooke/Hertz, linear/Mindlin sliding and SDS rolling/SDS-or-Marshall twisting with persistent spring memory. [Parameters and equations](granular-resistance.md) |
| `MaterialContact(young_modulus=1e4, poisson_ratio=.3, surface_energy=0, ...)` / `MaterialPlane(..., axis="z", position=0, side="lower")` | Material-derived Hertz/Mindlin or cohesive DMT with adhesion-adjusted friction and the modular rotational laws. Modular models also accept Tsuji/restitution damping. [Material and restitution conventions](material-contacts.md) |
| `JKRContact(young_modulus=1e4, poisson_ratio=.3, surface_energy=.1, ...)` / `JKRPlane(..., axis="z", position=0, side="lower")` | History-retained tensile JKR bridges, bounded radius solve and source pull-off, with modular friction/rotation and exact bridge restart. [Branch equations and memory](jkr-contacts.md) |
| `PeriodicImages(pair=LennardJones(), max_images=100000, image_special_bonds=None)` | Lattice-image pairs and primary-cell long-range terms. [Counting](periodic-images.md), [nearest bare corrections](image-exclusions.md), [explicit image graphs](lifted-image-exclusions.md) |
| `ImageSpecialBonds(bonds, lj=(0,0,0), coul=(1,1,1))` | Shortest paths on translated bond edges, including winding/self images. [Labels and relabeling](lifted-image-exclusions.md) |
| `neighbor_pairs(state, cutoff, method="auto")` | Iterate over distinct pairs strictly within the cutoff. Each record contains two storage indices, their minimum-image displacement (open-space displacement for an open system), and squared distance. |
| `VerletList(cutoff, skin, method="auto")` | Keep the instance across frames and iterate over `pairs(state)` for current neighbors in the same format as `neighbor_pairs`. |
| `evaluate(state, potentials)` | Evaluate and sum a sequence of terms at fixed positions. An empty sequence yields zero energy and forces. |
| `velocity_verlet(state, potentials, dt, steps)` | Iterate over `(state, evaluation)` pairs. A positive finite timestep and a nonnegative integer step count yield the initial snapshot and then one snapshot per completed step. Charge equilibration updates each snapshot's charges, including the initial one. |

Additional native models, coefficient definitions, file import conventions,
constraints and geometry are documented in [native coverage](native-coverage.md).

## Custom integration

Use `CustomIntegrator(name, initial_integrate, final_integrate, initial_state=None)`
with the NumPy API to control position and velocity updates while reusing the
force engine and checkpoint workflow. Hooks receive an `IntegrationContext`.
[Hook contract and restart example](custom-integrator.md)

## Units and timestep

Choose a reference length, mass, and energy and express all inputs in that
system. The corresponding unit of time is length times the square root of
mass divided by energy. For example, choosing length sigma, mass m and energy
epsilon gives a time unit of `sigma * sqrt(m / epsilon)`. Distances in a cell,
bond lengths, and cutoffs all share the same length unit.

Velocity Verlet applies a half kick, advances positions, evaluates the new
forces, then completes the velocity update. The yielded kinetic and potential
energies refer to the same completed step. Test timestep sensitivity at a fixed
physical duration. The shortest or stiffest motions can set the required step
size. [Worked convergence example](first-simulation.md)

## Pressure and stress

For a three-dimensional periodic cell of volume `V`, the global mechanical
pressure tensor is `P_ab = (sum_i m_i v_ia v_ib + W_ab) / V`. The velocities
are the full velocities of the completed step, including bulk motion. The
configurational virial `W` sums displacement-force products for each
interaction. Pair and bond displacements use their minimum image. Each
angle or dihedral uses the coordinates of its connected group reconstructed
from minimum-image bond vectors. This gives the same virial when a particle
is stored in a different periodic image. Langevin drag and noise are
excluded from the virial.

```python
from matterweave import evaluate, pressure_tensor

result = evaluate(state, potentials, virial=True)
p = pressure_tensor(state, result)
print(p.scalar, p.xy, p.stress)
```

The six fields are `xx, yy, zz, xy, xz, yz` in energy per volume.
`p.scalar` is one third of the trace and is positive in compression.
`p.stress` gives the six global Cauchy stress components in the same order,
positive in tension. For serial dynamics, pass `virial=True` to
`velocity_verlet` and call `pressure_tensor(state, result)` on a yielded pair.
For NumPy or MPI dynamics and restart, pass `pressure=True` and read
`frame.pressure_tensor`. The MPI result is global on every rank.
The measurement is opt-in. [LAMMPS pressure convention](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_pressure.rst),
[reference implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_pressure.cpp)
and [matched measurements](lammps-comparison.md#pressure-tensor)

## Energy minimization

```python
from matterweave import MinimizationSettings, minimize

result = minimize(state, potentials, MinimizationSettings(ftol=1e-6))
print(result.reason, result.evaluation.energy, result.force_norm)
relaxed = result.state
```

The serial minimizer evaluates the conservative potentials at fixed box
dimensions and updates positions along a downhill search direction.
It preserves IDs, types, velocities, masses, and the dynamics step.
For a custom potential, forces should equal the negative energy gradient.
Independently interpolated table energies and forces can give a stalled
search when they disagree. The starting configuration must have defined,
finite energy and forces. Trial moves into invalid geometries are shortened.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `ftol` | 1e-6 | Stop when the Euclidean norm of all 3N force components is at most this value. |
| `etol` | 0 | Stop when the absolute change in accepted energy is at most this fraction of the average of the two energy magnitudes. |
| `dmax` | 0.1 | Maximum trial displacement along each Cartesian coordinate, in length units. |
| `maxiter` | 1000 | Maximum number of accepted moves. Zero evaluates the starting geometry. |
| `maxeval` | 10000 | Total evaluation budget including the initial configuration and rejected trials. Minimum 1. |

A zero tolerance disables its criterion. Exactly zero force ends the search
immediately. `result.converged` indicates that a tolerance was reached or
the force vanished. Inspect `result.reason` for a budget limit or stalled
line search. The returned evaluation always describes the returned coordinates.
An energy tolerance may be reached with a residual force above `ftol`.

The algorithm follows the LAMMPS Polak-Ribiere conjugate-gradient direction
with nonnegative beta and restarts on a non-downhill direction or after 3N
accepted moves. MatterWeave uses a halving backtracking search with a 0.4
sufficient-decrease coefficient. At floating-point resolution a tied energy
is accepted only when the predicted sufficient decrease is at most one
energy ulp and the force norm falls. The MD step counter starts from the
input state. Minimizer iterations are reported separately.
[LAMMPS minimize manual](https://docs.lammps.org/minimize.html),
[CG implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_cg.cpp),
and [line search](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_linesearch.cpp)

## Isotropic NPT dynamics

Pass `npt=IsotropicNPT(temperature=1.3, pressure=2., tdamp=.12, pdamp=.75)`
to `matterweave.array_md.periodic_md` or `periodic_lj` to integrate a
periodic system with target temperature and scalar pressure. The
single-node NumPy integrator scales all box lengths about the origin,
preserving their ratios. Each frame records its current lengths in
`frame.settings.box`. The shortest length must stay at least twice the
pair cutoff throughout the run. A custom force callback must supply the
six conservative virial components even when pressure output is disabled.
NumPy callbacks may instead return nine components in xx, yy, zz, xy, xz,
yz, yx, zx, zy order for nonsymmetric force work. Triclinic/stress cell
integration uses the supplied lower triangle; six-component callbacks
retain the symmetric-tensor contract.

The deterministic Nose-Hoover equations include the Martyna-Tobias-Klein
correction and one thermostat each for the particles and the isotropic
barostat. Temperature uses all `3*N` velocity components, including bulk
motion. Supply initial velocities for a force-free gas because the thermostat
rescales existing velocities. The corresponding LAMMPS settings are
`fix npt ... iso ... tchain 1 pchain 1 mtk yes fixedpoint 0 0 0` and
`compute_modify ... extra/dof 0` on the temperature compute used by the fix.
Supply `final_temperature` and/or `final_pressure` with `ramp_steps` to
linearly change targets from absolute step zero. Final temperature must be
positive and pressure may be signed. After the specified step, targets remain
at their final values. `ensemble.targets(step)` returns the temperature and
pressure targets as a pair. Checkpoints preserve the schedule.

The particle thermostat mass follows the current temperature target. The
piston and its thermostat keep masses based on the initial `temperature`,
including on restart. Within each step the first piston thermostat update
uses the previous step's target, following the LAMMPS integration ordering.
This convention preserves an uninterrupted MatterWeave trajectory when
restarted midway through a ramp. [LAMMPS fix npt manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
and [integration equations](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp)

## Langevin dynamics

Supply `thermostat=Langevin(temperature=1.25, damp=0.1, seed=35273)` to
`velocity_verlet`, `periodic_md`, or `periodic_lj`. The bath acts on
translational velocities. Choose a timestep that resolves both the damping
time and the fastest conservative motion. A zero-temperature bath gives
viscous drag. Potential energy counts the conservative interactions. The
bath exchanges heat with the particles, so their mechanical energy can change.

The thermostat adds `-m*v/damp` and an independent uniform random force per
Cartesian component, with variance `2*m*T/(damp*dt)` in reduced units before
any group correction. As in LAMMPS `fix langevin` with `fix nve`, the first
evaluation uses the initial velocity. Subsequent evaluations use the half-step
velocity before the final kick. Both single-node backends generate the same
draws for the same seed, absolute step, and particle order. MatterWeave and
LAMMPS use different random streams.
For ellipsoids, add `angmom=1.` to thermostat spin as well. A positive
factor multiplies rotational damping and its matching noise variance.
Noise is generated in principal axes and rotated into the laboratory
frame. The default `None` leaves spin untouched by the bath. This option
requires ellipsoid angular momenta and exclusive fixed-cell Langevin
control; it cannot be combined with NVT/NPT. The `zero` option affects
translational noise only.
[Rotational conventions, distributions and reference differences](ellipsoids.md)
For spheres represented by `radii`/`angular_velocities`, use `omega=True`
instead of `angmom`. It applies the spherical `10/3` damping multiplier
with matching random torque variance. Sphere NVT similarly thermostats
all `6*N` degrees of freedom through `nvt=NoseHoover(...)` in the array
API. Sphere NPT supports all four existing pressure settings, retaining
fixed radii and center-pressure work while thermostatting translation
and spin. All paths retain actual integration forces, torques and any
contact history on restart. [Sphere ensemble conventions](sphere-contacts.md)
[LAMMPS Langevin manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_langevin.rst),
[thermostat implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_langevin.cpp),
and [velocity Verlet implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve.cpp)

`particles=(...)` selects stable IDs in a serial State or row indices in
NumPy. Random draws follow the selected order, or storage order for the full
system. Use `zero=True` to remove the net random force on that group. To
ramp the target from step zero, supply `final_temperature` and `ramp_steps`.
The final temperature is held after the ramp. NumPy checkpoints retain the
bath configuration and the total integration force for exact continuation.

For independent thermostatted particles, equipartition gives `T = 2*K/(3*N)`.
To use the scalar convention of LAMMPS's default three-dimensional
`compute temp` on particles without constraints, supply
`kinetic_temperature(frame, extra_dof=3)`. This adjusts the denominator.
Both measurements include bulk motion in the kinetic energy.
[LAMMPS compute temp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp.rst)
and [scalar implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp.cpp)

### Matched LAMMPS checks

A zero-temperature bath with damping time 0.1 acted on 216 bonded particles.
Both engines integrated the same initial conditions for 100 steps of 0.002.
Across 11 sampled frames the largest position difference was 5.33e-15,
the largest force-component difference was 2.25e-13, and the largest
total-energy difference per particle was 7.90e-15.

For the finite-temperature check, both engines started 4,096 unit-mass
particles at rest with zero pair forces. After 500 steps of 0.002 at target
1.25 and damping time 0.05, the measured temperatures were 1.2331
(MatterWeave) and 1.2340 (LAMMPS). The standardized fourth central moments
of the velocity components were 2.912 and 2.923. The Maxwell-Boltzmann
reference values are 1.25 and 3. Reproduce both checks from the checkout
with `python3 -m benchmarks.langevin --lmp /absolute/path/to/lmp`.

## Built-in interactions

**LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, search="auto", skin=0.0).** With
`u(r) = 4 * epsilon * ((sigma/r)**12 - (sigma/r)**6)`, the pair energy below
the cutoff is `u(r) - u(cutoff)`. At and beyond the cutoff, both pair energy
and force are zero. The energy is continuous at the cutoff and the force
generally jumps there. Each distinct pair is counted once, with full weight for bonded
neighbors by default.

Set `cutoff_mode="force_shift"` on `LennardJones` or `LennardJonesMixture`
for continuous energy and force at the cutoff. The default `"energy_shift"`
preserves the existing convention. For raw LJ energy `u` and radial force
`F`, the new mode uses `U(r)=u(r)-u(rc)+(r-rc)*F(rc)` and
`F_shift(r)=F(r)-F(rc)` inside each pair's cutoff. Both vanish outside it.
This changes the interaction throughout its range and applies before any
special-bond weighting. It corresponds to LAMMPS
[`pair_style lj/smooth/linear`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_smooth_linear.rst)
and its [force and energy calculation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_smooth_linear.cpp).
No long-range tail correction is added.

`cutoff_mode="quadratic_shift"` uses
`U(r)=u(r)-u(rc)+(r*r-rc*rc)*F(rc)/(2*rc)` and
`F_quadratic(r)=F(r)-r*F(rc)/rc`. It is the quadratic LJ prescription
in `lj/sf/dipole/sf`; [equations and validation](dipole-shifted.md).

**TabulatedPair(radii, energies, forces, skin=0, search="auto").** Supply at
least two increasing positive radii and one energy and radial force
`F = -dU/dr` at each radius. Repulsion is positive. The engine interpolates
energy and `F/r` separately and linearly in squared distance. It multiplies
the interpolated `F/r` by the minimum-image displacement. The grid may be
nonuniform. A separation below the first radius raises an error. The last
radius is the exclusive cutoff, beyond which energy and force are zero.
Tabulated energies retain their supplied offset. Set both final values to
zero to make energy and force continuous at the cutoff.

Separate linear interpolants can give a force that differs from the negative
derivative of the interpolated energy between nodes. Check the grid resolution
against your force law. For comparison with LAMMPS `pair_style table linear`,
use uniformly spaced squared radii, an `RSQ` input section and matching file
and internal table sizes. MatterWeave uses the supplied radii directly.

For an exactly conservative interpolant, set `interpolation="hermite"`.
Each interval uses a cubic energy in radius, matching both endpoint energies
and endpoint derivatives `dU/dr=-F`; forces are its exact negative derivative.
Energy and radial force are continuous at internal samples. Set both final
values to zero for continuity at the cutoff. Coarse tables can overshoot
between samples; check resolution for the intended interaction. This optional
mode intentionally differs from LAMMPS `table linear`; `"linear"` remains
the default. [Analytic and LAMMPS checks](engine-validation.md)
[LAMMPS table manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_table.rst)
and [interpolation implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_table.cpp)

The matched test uses 216 particles in chains with springs and a shifted
Morse pair energy. Both engines read the same 513 energy and force samples
and advance the same initial state for 100 steps. Across 11 sampled frames
on each of one and two NumPy workers, the maximum force-component difference
was 2.66e-13 and the maximum total-energy difference per particle was 1.06e-14
in reduced units. Reproduce with
`python3 -m benchmarks.tabulated --lmp /absolute/path/to/lmp` from the
MatterWeave checkout using a LAMMPS executable with harmonic bond support.

**HarmonicBonds(bonds, stiffness, length).** Each bond is a pair of stable IDs
that must exist in the state. Each contributes `0.5 * stiffness * (r - length)**2`.
Supply each bond once. Repeated bonds, self-bonds, and negative or nonfinite
stiffness/rest length raise a `ValueError`. Zero-rest-length springs and
zero-stiffness topology bonds are supported, including their coincident limit;
see [Drude springs](drude-thole.md).

### Lennard-Jones mixtures

`LennardJonesMixture(coefficients, mix="geometric", skin=0, search="auto")`
accepts a sequence of `(i, j, epsilon, sigma, cutoff)` rows. Set `types=` on
`State`, `periodic_md`, or `periodic_lj` to supply the particle labels in
storage order. Labels are positive integers and can be nonconsecutive. The
default is an array of ones. Masses are independent of type. Both single-node
backends support mixtures. The MPI integrator supports single-species LJ.

Supply one like-pair row per type and at most one row for each unlike pair.
An explicit unlike row sets all three coefficients for both orderings. For
every omitted unlike pair, the selected rule gives the following values.
Here `a` and `b` denote the two like-pair values of the quantity being mixed.

| Rule | Cross epsilon | Cross sigma and cutoff |
| --- | --- | --- |
| `geometric` | `sqrt(e_i * e_j)` | `sqrt(a * b)` |
| `arithmetic` | `sqrt(e_i * e_j)` | `(a + b) / 2` |
| `sixthpower` | `2 * sqrt(e_i * e_j) * s_i^3 * s_j^3 / (s_i^6 + s_j^6)`, with `s` the like-pair sigma | `((a^6 + b^6) / 2)^(1/6)` |

MatterWeave requires nonnegative finite epsilon and positive finite sigma and cutoff in each
input row. The neighbor search covers the largest pair cutoff. Each pair
contributes only at separations strictly below its own cutoff, with energy
shifted by the potential there and no long-range tail correction. These
conventions correspond to `pair_style lj/cut` and `pair_modify shift yes tail no`.
[LAMMPS LJ manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj.rst),
[mixing rules](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_modify.rst),
[mixing implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair.cpp)
and [LJ pair initialization](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_lj_cut.cpp)

For the matched NVE check, 108 particles of each species (masses 1 and 2)
started from the same positions and velocities in both engines. Each run used
100 steps of 0.002, sampled every 10 steps including step zero. One case used
an explicit cross cutoff of 2.8, longer than either like cutoff (2.3 and 2.5).
The table gives the maximum absolute differences over both worker counts.

| Cross coefficients | Position component | Force component | Total energy per particle |
| --- | ---: | ---: | ---: |
| Geometric | 5.55e-15 | 4.93e-12 | 5.00e-15 |
| Arithmetic | 6.21e-15 | 2.32e-12 | 4.74e-15 |
| Sixthpower | 5.33e-15 | 1.49e-12 | 3.95e-15 |
| Explicit | 5.44e-15 | 1.13e-12 | 6.05e-15 |

Run `python3 -m benchmarks.mixture --lmp /absolute/path/to/lmp` from the
MatterWeave checkout to reproduce the comparisons. Isolated-pair tests also
check each rule against the analytic shifted energy and radial force.
[Single-core timing comparison and raw results](lammps-comparison.md#binary-lennard-jones-fluid)

### Special bond weights

`SpecialBonds(bonds, lj)` supplies three fractions in the inclusive interval
[0, 1]. They multiply both the pair energy (including its cutoff shift) and
the force, according to the shortest path of one, two, or three bonds.
More distant pairs and particles in different molecules retain unit weight.
A zero weight skips pair evaluation, including the inner-radius check for
tabulated interactions. Bond, angle, and torsion forces retain their own
coefficients. The topology is fixed for the run.

```python
from matterweave import HarmonicBonds, LennardJones, SpecialBonds

springs = HarmonicBonds([(0, 1), (1, 2), (2, 3)], stiffness=30, length=1.25)
weights = SpecialBonds(springs.bonds, lj=(0, 0, 0.5))
pair = LennardJones(cutoff=2.5, skin=0.3, special_bonds=weights)
```

Pass `[springs, pair]` to `velocity_verlet` or `evaluate`. For `periodic_md`
supply `bonds=springs, model=pair`. The serial engine uses stable particle
IDs and the NumPy engine uses particle rows. Select `special_bonds=weights`
on `LennardJonesMixture` or `TabulatedPair` in the same way. The MPI backend
supports homogeneous LJ fluids without molecular topology.

MatterWeave's default is full pair interactions for all neighbors. LAMMPS
defaults to three zero weights. An explicit triple makes both engines use
the same convention. The bond graph alone defines the neighbor classes,
corresponding to the LAMMPS defaults for the angle and dihedral options.
[LAMMPS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/special_bonds.rst),
[bond neighbor construction](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/special.cpp),
[LJ force and energy](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_lj_cut.cpp),
and [tabulated pair implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_table.cpp)

### Harmonic bond angles

`HarmonicAngles(angles, stiffness, theta0)` adds
`0.5 * stiffness * (theta - theta0)**2` per triplet. The middle particle is
the vertex. The two vectors point from the vertex to the outer particles,
so a straight chain has `theta = pi`. Supply the equilibrium angle in
radians from zero through pi and the positive stiffness in energy per
radian squared. Each triplet has three distinct IDs. Reversing the outer
IDs describes the same angle. Specify each angle once and list its bonds
separately if the arm lengths should also resist stretching.

```python
from math import radians
from matterweave import HarmonicAngles, HarmonicBonds, State, velocity_verlet

state = State(ids=(10, 20, 30), masses=(1., 1., 1.),
              positions=((1., 0., 0.), (0., 0., 0.), (0., 1., 0.)),
              velocities=((0., 0., 0.),) * 3)
bonds = HarmonicBonds(((10, 20), (20, 30)), stiffness=30., length=1.)
bend = HarmonicAngles(((10, 20, 30),), stiffness=8., theta0=radians(110))
for frame, result in velocity_verlet(state, [bonds, bend], dt=0.002, steps=100):
    if frame.step % 10 == 0:
        print(frame.step, result.energy, bend.evaluate(frame).energy)
```

Here the angle starts at 90 degrees and the initial bending energy is about
0.4874. The reference engine uses stable particle IDs and supports open or
periodic boundaries. The NumPy integrator accepts `angles=` with zero-based
particle rows. In a periodic cell, each arm uses its own minimum image.
A zero-length arm raises `ValueError`. An exactly collinear geometry has
zero bending force at its equilibrium angle. Away from equilibrium it raises
`ValueError` because the bending plane is undefined. Give a chain with a
bent equilibrium angle a noncollinear starting geometry.

### Proper dihedrals

`FourierDihedrals(dihedrals, terms)` acts on ordered quartets `(i, j, k, l)`.
The twist `phi` is the right-handed rotation about the axis from j to k,
from the projected j-to-i arm to the projected k-to-l arm. Both arms are
projected onto the plane perpendicular to the axis. When they point the same
way, phi is zero (cis). Reversing all four IDs gives the same torsion.
Consecutive bond vectors use the minimum image in a periodic box.

Each term `(K, n, phase)` contributes `K * (1 + cos(n*phi - phase))` per
quartet, with signed amplitude K in energy units, nonnegative integer
multiplicity n and phase in radians. A zero multiplicity gives a constant
energy. A nonconstant torsion raises `ValueError` when a bond has zero length
or three consecutive particles are exactly collinear.

```python
from math import radians
from matterweave import FourierDihedrals

twist = FourierDihedrals(((0, 1, 2, 3),), ((1.2, 3, radians(30)),))
```

This term has minima at 70, 190 and 310 degrees. Supply the object in the
potential list to `velocity_verlet` using particle IDs, or as
`dihedrals=twist` to `periodic_lj` using zero-based row indices. Bonds,
angles and pair forces are specified separately and add to the total energy.
[LAMMPS conventions, numerical checks and timing](torsion-benchmark.md)

## Geometry and model limits

Stored positions remain unwrapped as particles cross boundaries. Pair distances
use the nearest periodic image on each axis. For Lennard-Jones interactions,
choose a cutoff at most half the shortest box length. For minimum-image bonds,
keep bond displacements away from the half-box ambiguity. The pair and bond models
raise a `ValueError` when interacting particles coincide.

The fluid example starts on a simple cubic lattice. The chain example combines
seven springs and all-pairs Lennard-Jones interactions in open space. They are
initial-value experiments with seeded velocities and no thermostat. The automatic neighbor search
uses direct enumeration for fewer than 32 particles or periodic boxes with at most
three bins along every axis. Other systems use spatial bins during a search. Select `search="all"` for the direct reference or `search="cell"` to
force binning. Both produce pairs in particle-index order. [Run the examples](../README.md)

## Reusing neighbors during dynamics

Pass `LennardJones(skin=0.3)` in the potential list to keep candidate pairs across
timesteps, as in the fluid example. Skin is a distance in the same units as
the cutoff. At a rebuild the engine stores pairs inside cutoff plus skin.
Each force evaluation uses current separations and the original physical cutoff.
The half-box restriction applies to the physical cutoff.

The list rebuilds when any unwrapped position moves more than half the skin
from its build position, the periodic box changes, or particle IDs or their
order change. A larger skin can save rebuilds while increasing the number of
candidate pairs checked each step. Choose the value by timing a representative
trajectory. The default `skin=0.0` performs a fresh search each evaluation.

## Nose-Hoover chains and fixed-volume NVT

Use `nvt=NoseHoover(temperature=1.3, tdamp=.12, tchain=3, tloop=1)` with
`matterweave.array_md.periodic_md` or `periodic_lj` for fixed-volume temperature
control. `NoseHoover` is exported from `matterweave` and requires the NumPy
backend when running dynamics. It does not require NumPy merely to construct
or inspect the settings. Supply `final_temperature` and `ramp_steps` for a
linear target schedule. `target(step)` returns the target at a nonnegative
absolute integration step. Temperature counts all `3*N` velocity components;
no center-of-mass subtraction or constrained degrees of freedom is applied.

`IsotropicNPT` now accepts `tchain`, `pchain`, `tloop`, and `ploop`. The first
two select the number of thermostats controlling particles and the piston;
the other two subdivide each chain half-step. All four must be positive
integers. Defaults remain 1 for existing NPT runs. NVT defaults to three
particle thermostats and one substep. The volume, pressure and MTK conventions
are the same as the original isotropic integrator.

The symmetric chain splitting follows `FixNH::nhc_temp_integrate()` and
`FixNH::nhc_press_integrate()` in [the LAMMPS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp).
Particle chain masses follow the temperature target. Piston and piston-chain
masses retain the initial reference temperature. The first piston-chain
half-step uses the previous target. Higher-link accelerations are retained
between half-steps and across checkpoints, including during ramps. Thermostat
coordinates do not affect the particle trajectories, but are now stored for
the extended-energy diagnostic and its restart continuity.

For constant-target NVT/NPT, `Frame.extended_energy` includes physical energy
and thermostat energy. NPT also includes `P*V` and the kinetic energy of the
three isotropic piston components. For a chain with coordinates `eta`, rates
`zeta`, masses `Q`, and first-link degree count `g`, thermostat energy is
`sum(Q*zeta**2/2) + T*(g*eta[0]+sum(eta[1:]))`. Particle chains use `g=3N`;
the isotropic piston thermostat uses `g=1`. This follows the extended-system
equations and the coordinate updates in the referenced `fix_nh` implementation.
The diagnostic returns `None` for target ramps and other integration methods.
It has finite timestep error; it is not a guarantee of equilibration.
The CLI option `--extended-energy` appends it for a single constant-target run.
Checkpoints predating coordinate storage start their diagnostic at a new
additive offset while preserving their particle and rate trajectories.

For matched LAMMPS runs use `compute_modify ... extra/dof 0`, the same chain
lengths and substeps, and for NPT `mtk yes fixedpoint 0 0 0`. Unlike LAMMPS,
this interface does not accept `pchain 0`, drag, bias removal, or anisotropic
pressure control. Chains improve sampling in the measured ideal-gas example;
they do not guarantee ergodicity, and a force-free system cannot redistribute
velocity directions through collisions. See [chain benchmarks](lammps-comparison.md#nose-hoover-chain-validation).

## Sequential protocols

`matterweave.protocol.run_protocol(run, steps=None, workers=1, pressure=False)`
returns array frames from a run read with `read_run` that contains `stages`.
Omitting `steps` finishes all configured stages. Each stage selects its own
integration method and timestep. Its thermostat/barostat state starts anew;
particle coordinates, velocities, masses, types and the current box continue
from the previous stage. Every ramp starts at that stage's local step zero.
The frame's `step` is the global completed dynamics step. Minimizer iterations
do not advance it.

Each stage emits its initial frame, so adjacent stages share a global boundary
step. This makes a change of settings or a minimization observable. The
`protocol_state` JSON string identifies the stage, local step and original
protocol. `save_checkpoint` preserves that progress, and `restart` continues
within the current stage before entering later ones. `restart_protocol` also
accepts `steps=None` to finish the remaining protocol. A checkpoint of a
completed minimization does not rerun that minimization.

A minimization stage must converge before the next stage runs. Budget exhaustion
or a stalled minimizer reports an error. The optional `on_minimize(name, result)`
callback receives successful minimization results. At a boundary, the iterator
enters subsequent stages at their step zero even if its dynamics budget is
exhausted. Requesting more dynamics steps than remain reports an error.
The current protocol interface supports periodic single-node run-file models;
custom Python callbacks, open boundaries and MPI protocols are not supported.

[Constant-force group pulling](group-pull.md) adds mass-center tether and
equal-and-opposite coupled forces, optional fixed directions and complete
conservative cell work, with run-file and checkpoint support.

[Soft-core Lennard-Jones interactions](softcore-lj.md) provide Beutler
activation, analytic activation derivatives, finite overlap limits, typed
pairs, complete periodic images and exact continuation.

[Soft-core Coulomb interactions](softcore-coulomb.md) add Beutler charged
kernels, analytic activation derivatives, separate Coulomb weights, finite
charge/core limits, typed images and complete continuation.

[Soft-core class-2 Lennard-Jones interactions](softcore-class2.md) add Beutler
9-6 activation, conservative forces and activation derivatives, stable
stationary-point limits, typed images and complete continuation.

[Charge-dependent Gapsys Coulomb smoothing](gapsys-coulomb.md) adds quadratic
charged cores, smooth radial transitions, analytic activation derivatives,
explicit cutoffs, typed images and complete continuation.

[Gapsys Lennard-Jones smoothing](gapsys-lj.md) adds quadratic
12-6 and class-2 9-6 cores, analytic activation derivatives, explicit
cutoffs, typed images and complete continuation. Run-file styles are
`gapsys_lj` and `gapsys_class2`.

[Soft-core Morse interactions](softcore-morse.md) add two-branch
activation, finite zero-force cores, analytic activation derivatives, typed
images and complete continuation. Run-file style is `softcore_morse`.

[Energy perturbations and free-energy averaging](free-energy.md) add
immutable fixed-coordinate pair/charge comparisons, logarithmic Boltzmann
factors and stable weighted exponential averages.

[Free-energy analysis helpers](free-energy-estimators.md) add count-corrected
Bennett estimation, staged exponential averages, explicit-grid thermodynamic
integration and finite-difference integration.

[Multistate energies and MBAR estimation](multistate.md) add immutable
absolute or centered reduced-potential vectors, explicit physical charge
grids and a bounded native self-consistent free-energy solver.

[Test-area perturbations](test-area.md) add immutable volume-preserving
lattice-face changes, fresh geometric energy evaluation, logarithmic
observations and explicit interfacial-tension normalization.

[MBAR vector files](mbar-files.md) add bounded source-compatible score
streams, full-precision exclusive output and solver-ready pooling that retains
unequal sample counts.

[Screened soft-core Coulomb real-space interactions](softcore-ewald-real.md)
add Beutler Ewald kernels, molecular corrections, activation derivatives,
explicit reciprocal composition, typed images and complete continuation.

[CHARMM energy-switched soft-core LJ](softcore-charmm.md) adds a
smooth Beutler pair term, activation derivatives, explicit typed and image
models, and complete continuation. Existing CHARMM dihedral 1-4 terms remain
independent of pair activation.

[Soft-core and reciprocal TIP4P charges](softcore-tip4p.md) extend
implicit charge-site projection to Beutler/Gapsys kernels, screened real
components, separate reciprocal sums and complete charge-only typed tables.

[Absolute-step activation schedules](activation-schedule.md) add saved
piecewise linear paths, held and delayed updates, explicit typed/image/TIP4P
composition, and exact physical continuation across protocol stages.

The [free-energy workflow guide](free-energy-workflows.md) connects
the pair laws, activation paths, perturbation measurements, estimators and
multistate files, with an exactly enumerable end-to-end example.
