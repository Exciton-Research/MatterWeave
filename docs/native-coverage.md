# Native interaction coverage

The [fixed precision and refined-salt follow-up](materials-followup-results.md)
adds fresh fluid, polymer and silicon sampling, actual refined salt thermal
continuations and independent long source-grid controls. Numerical agreement,
practical sampling intervals and experimental model accuracy remain distinct.

See the [backend support matrix](support-matrix.md) and
[generated constructor parameters](api-parameters.md) when selecting models.
The [studied physical systems](studied-systems.md) identify retained material
trajectories, tested conditions and the associated scientific evidence.

All models on this page run inside MatterWeave. The Python reference engine
uses the standard library; FFT PPPM requires NumPy. NumPy also adds the array
integrator, thermostat chains and restart files. LAMMPS is used only for
external development validation.

Users can supply their own coordinates, masses, charges, particle types,
topology and coefficients through [JSON run files](run-files.md) or Python.
The engine does not infer a force field from coordinates. It now reads
[LAMMPS data files](system-import.md), with explicit supported
coefficient conversion. Native [PDB/XYZ readers](coordinate-formats.md) add
explicit mappings, model/frame selection, written connectivity and embedded
continuation. LAMMPS scripts and general force-field assignment are not yet supported.

| Family | Native classes / run-file styles |
| --- | --- |
| Variable-radius walls | `BreathingRegion` with spherical/cylindrical radius expressions, conservative work, current MDR curvature, composed rigid motion and exact continuation; [scope and source conventions](breathing-regions.md) |
| Boolean MDR boundaries | `MDRContact` with nested inside unions/intersections, exposed primitive faces, independent child motion and stable histories; [scope and controls](mdr-boolean.md) |
| Rotating MDR boundaries | `MDRContact` with rotating `MovingRegion` walls: contact-point velocity, normalized axes, raw-angle differences, primary-cell slip and exact pose/history continuation; [conventions and controls](mdr-rotation.md) |
| Multi-face MDR confinement | `MDRContact` with inside block/prism/capped-cylinder regions: stable per-face histories, shared nonlocal state, prescribed translations and explicit source audits; [geometry and controls](mdr-facets.md) |
| Finite-temperature charge baths | `ChargeDynamics(bath_temperature=T, bath_seed=seed, damping_time=tau)`: mass-metric Gaussian noise, independent half-step streams, thermal power diagnostics and exact continuation; [equations and controls](charge-bath.md) |
| Fixed-atom DCD records | `DCDWriter(fixed_ids=...)`, `write_dcd`, `read_dcd` and `iter_dcd`: full initial/free-row subsequent records, both byte orders, complete reconstruction and validated fixed coordinates; [layout and controls](dcd-fixed.md) |
| Curved and translating MDR walls | `MDRContact(region_walls=..., wall_dt=...)`: arbitrary planes, spherical/open-cylinder surfaces, finite-difference wall velocities, modular resistance and exact memory continuation; [geometry and controls](mdr-regions.md) |
| Independent charge cooling | `ChargeDynamics(damping_time=tau)`: constrained exponential damping, charge temperature/removed power, independent nuclear ensembles and exact continuation; [equations and controls](charge-damping.md) |
| Quadratic minimization search | `MinimizationSettings(line_search="quadratic")`: bounded secant trials, local energy consistency, exact directional ratios and embedded settings; [definitions and controls](quadratic-linesearch.md) |
| Selected minimization force norms | `MinimizationSettings(norm="two"/"max"/"inf")`: stable stopping criteria, unchanged Euclidean search metric, constrained/body gradients and embedded settings; [definitions and controls](minimization-norms.md) |
| Steepest-descent minimization | `MinimizationSettings(method="sd")`: fresh-gradient search, conservative body/distance/static subspaces, closed step checks and protocol continuation; [definitions and controls](steepest-descent.md) |
| Static force-subspace minimization | `minimize` with one final constant `ForceOverride`, `AverageForce` or `ForceProjection`: conservative restricted gradients, anchored coordinates and reaction-aware line search; [definitions and controls](projected-minimization.md) |
| Line/plane force projection | `ForceProjection`, `ForceProjectionResponse`, `project_forces` / `force_projection`: fixed direction ratios, group forces/work, ordered kernels and exact mode/shape continuation; [definitions and controls](force-projection.md) |
| Group force averaging | `AverageForce`, `AverageForceResponse` / `average_force`: arithmetic means, preserved axes, equal step/cell offsets, regions, original totals/work and exact continuation; [definitions and controls](average-force.md) |
| Per-particle force replacement | `ForceOverride`, `ForceOverrideResponse` / `force_override`: selected center-force components, ordered kernels, regions, original totals/work and exact shape-aware continuation; [definitions and controls](force-override.md) |
| Per-particle torque replacement | `TorqueOverride`, `TorqueOverrideResponse` / `torque_override`: selected component replacement, moving regions, original totals/work and exact native continuation; [definitions and controls](torque-override.md) |
| Cundall damping | `CundallDamping`, `CundallResponse`, `cundall_damping`: explicit/ordered force and torque corrections, bounded scaling, mechanical power and contact-aware continuation; [definitions](cundall-damping.md), [dynamics](cundall-dynamics.md) |
| Nonlinear sphere drag | `NonlinearSphereDrag`: uniform fluid slip, Schiller-Naumann correlation, robust Reynolds powers, relative work and exact sphere restart; [definitions and controls](nonlinear-sphere-drag.md) |
| Translational viscous drag | `ViscousDrag`: signed center friction, type scaling, full optional force moment, power diagnostics and cached point/finite-shape continuation; [definitions and controls](viscous-drag.md) |
| Sphere rotational drag | `SphereRotationalDrag`: signed viscous spin torque, type/particle scaling, dimensional products, removed power and exact dissipative restart; [definitions and controls](sphere-rotational-drag.md) |
| Torque expression fields | `IntrinsicTorque` expressions: step/position/material inputs, mixed components, named parameters, active-region evaluation and exact restart; [definitions and controls](torque-fields.md) |
| Binary custom export | `BinaryDumpWriter` / `write_lammps_binary_dump` and CLI `--dump-format binary`: full doubles, exact cell vectors, current finite-particle fields, optional forces/metadata and streamed variable frames; [format and controls](binary-export.md) |
| Binary custom dumps | `read_lammps_binary_dump` / `iter_lammps_binary_dump`: revisioned/legacy layouts, both byte orders, processor chunks, source metadata, complete cells/finite-particle fields and embedded continuation; [formats and controls](binary-dump.md) |
| Coordinate recentering | `Recenter` / `recenter`: post-drift mass-center translations, separate shift groups, current cell bounds and complete checkpoint phase; [conventions](recenter.md) |
| Plain XYZ output/streaming input | `XYZWriter`, `write_xyz`, `iter_xyz` and CLI `--dump-format xyz`: source labels, full-precision center coordinates and explicit chemical-symbol imports; [format](xyz-export.md) |
| Extended XYZ export | `ExtendedXYZWriter`, `write_extxyz` and CLI `--dump-format extxyz`: declared full-precision properties, native body/spin/charge velocities and validated fresh imported dynamics; [format and source comparisons](extxyz-export.md) |
| Hessian-free Newton relaxation | `MinimizationSettings(method="hftn")`: trust-region truncated CG, curvature probes, constrained geometry and physical-state continuation; [algorithm](hftn.md) |
| Adaptive FIRE relaxation | `MinimizationSettings(method="fire", fire=FIRESettings(...))`: four integrators, ABC correction, adaptive steps and complete physical-phase continuation; [controls and conventions](fire.md) |
| QuickMin damped relaxation | `MinimizationSettings(method="quickmin", dt=...)`: projected artificial velocities, finite mass kicks, bounded center/body steps, constrained geometry and physical-phase continuation; [algorithm and controls](quickmin.md) |
| Berendsen temperature coupling | `BerendsenTemperature`: current-step damping times, scalar/ramped/expression targets, thermal bias, finite dimensional increments and absolute protocol continuation; [equations and controls](berendsen.md) |
| Scheduled heat exchange | `HeatDrive`: scalar/particle rate expressions, current material fields, active event timesteps, momentum-preserving HEX impulses and absolute protocol clocks; [definitions and controls](heat-drive.md) |
| Scheduled temperature rescaling | `TemperatureRescale`: absolute-step thermal impulses, window/fraction controls, target ramps/expressions, preserved COM bias and cached-phase continuation; [definitions and scope](temperature-rescale.md) |
| Scheduled momentum removal | `MomentumControl`: absolute-step linear/orbital correction, optional rescaling, current region selection and exact cached-phase continuation; [timing and source conventions](momentum-control.md) |
| Scheduled one-way gates | `OneWayGate`: completed-step velocity reversal, absolute intervals, current region volumes, preserved kinetic energy and cached impulse-phase continuation; [definitions and source conventions](one-way.md) |
| Constant-flow momentum control | `FlowMomentumConstraint`: ordered common-acceleration force correction, selected flow directions, finite dimensional mass/force ratios, measured work and exact continuation; [definitions and controls](flow-momentum.md) |
| Collective torque drive | `GroupTorqueDrive`: unwrapped orbital inertia, Euler/centripetal center forces, explicit singular projection, step-dependent torque and cached point/sphere/body continuation; [definitions and controls](group-torque.md) |
| Intrinsic torque drive | `IntrinsicTorque`: constant per-owner space torques, force schedules, moving regions, finite-particle guards, JSON/protocol support and exact restart; [definitions and controls](intrinsic-torque.md) |
| Cosine acceleration drive | `CosineAcceleration`: mass-dependent periodic body force, dynamics-only work, optional position moment, JSON/protocol support and exact restart; [definitions and controls](cosine-acceleration.md) |
| Cosine-flow analysis | `CosineFlowKinetics`, `cosine_flow_kinetics`, `cosine_viscosity`: source Fourier amplitude, thermal bias moments, current-cell geometry and dimensional viscosity scaling; [definitions and controls](cosine-flow.md) |
| Particle heat fields | `ParticleHeatExchange`, `particle_heat_exchange`, `particle_heat_rate_exchange`: explicit atom-style fields, common group-energy denominator, mass-mean correction and measured heat; [definitions and controls](particle-heat.md) |
| Muller-Plathe momentum exchange | `MomentumSwap`, `momentum_swap`: positive/negative slab reservoirs, component reflection, finite/unbounded targets and exact continuation; [definitions and controls](momentum-swap.md) |
| Muller-Plathe thermal exchange | `ThermalSwap`, `thermal_swap`: ranked orthogonal-cell reservoirs, unequal masses, deterministic ties, current-cell geometry and exact continuation; [definitions and controls](thermal-swap.md) |
| Scalar heat exchange | `HeatExchange`, `heat_exchange`, `heat_rate_exchange`, `apply_heat`: selected thermal impulses, complete cooling, explicit rates, preserved center motion and finite-range audits; [definitions and controls](heat-exchange.md) |
| Time correlations and transport | `time_correlations`, `correlation_integral`, `green_kubo_conductivity`: finite-series origin averages, seven source pair orders, centering, cumulative trapezoids, explicit extensive/density scaling and bounded work; [definitions and controls](time-correlations.md) |
| Heat current and flux | `HeatFlux`, `heat_flux`: explicit per-particle energy/stress contraction, automatic translational KE, symmetric/nonsymmetric tensors, stress-unit conversion and optional volume normalization; [definitions and controls](heat-flux.md) |
| Core/shell pair-center kinetics | `core_shell_kinetics`, `core_shell_temperature_rescaling`, `rescale_core_shell_temperature`: explicit disjoint pairs, mixed nonpolar ions, selected complete groups, both tensor conventions and preserved internal motion; [definitions and controls](core-shell-kinetics.md) |
| Constant-magnitude attraction | `AttractionField` / `attraction_field`: point/line/plane steering, dead zones, nearest full-point or orthogonal projected images, unwrapped projections in tilted cells, conservative energy and optional cell work; [definitions and controls](attraction-field.md) |
| Whole-group radial springs | `GroupSpring` / `group_spring`: mass-center tether/couple modes, directional exclusions, equilibrium lengths, ideal force responses, optional full cell work and embedded continuation; [definitions and controls](group-spring.md) |
| Individual position springs | `ParticleSprings` / `particle_springs`: fixed per-ID origins, all seven direction selections, optional full cell work, minimization and embedded continuation; [definitions and controls](particle-springs.md) |
| Collective density-mode umbrellas | `DensityModeBias`: normalized complex density, signed amplitude restraint, fixed Cartesian wavevectors, reciprocal capture, explicit pressure work and exact continuation; [definitions and controls](density-bias.md) |
| Radius-of-gyration springs | `GyrationSpring` / `gyration_spring`: unwrapped group radius, signed stiffness, captured targets, optional symmetric cell work and embedded continuation; [definitions and controls](gyration-spring.md) |
| Chunk mass-center springs | `ChunkSprings` / `chunk_springs`: fixed captured groups, mass-weighted forces, signed stiffness, optional full cell work and embedded continuation; [definitions and controls](chunk-springs.md) |
| Configuration displacement | `translate_particles`, `displace_particles`, `displace_ramp`, `displace_random`, `rotate_particles`: selected unwrapped moves and finite-body orientation composition; [definitions and controls](displacement.md) |
| Seeded velocity initialization | `velocity_initialization`, `initialize_velocities`: uniform/Gaussian draws, source stream modes, momentum projections and thermal normalization; [definitions and controls](velocity-initialization.md) |
| Temperature rescaling | `temperature_rescaling`, `rescale_temperature`: selected thermal scaling, prescribed/COM biases, partial components and kinetic diagnostics; [definitions and controls](temperature-scaling.md) |
| Snapshot momentum correction | `momentum_correction`, `remove_momentum`: selected linear/orbital projections, optional kinetic rescaling and preserved finite-body spin; [definitions and controls](momentum.md) |
| Group force moments | `group_force`, `group_torque`, `force_moments`: selected net force, unwrapped orbital/intrinsic torque and instantaneous power; [definitions and controls](force-moments.md) |
| Spatial kinetic profiles | `profile_kinetics`: mass-weighted local streaming removal, tilted spatial bins and global/per-bin temperatures; [definitions and controls](profile-kinetics.md) |
| Streaming velocity fields | `ramp_velocity_bias`, `deformation_velocity_bias`: clamped profiles, lattice units, current tilted-cell rates and wrapped/unwrapped fields; [definitions and controls](velocity-bias.md) |
| Selected kinetic analysis | `kinetic_analysis`: partial components, COM/streaming biases, kinetic tensors and explicit DOF; [definitions and controls](kinetic-analysis.md) |
| Group dipole measurement | `dipole_moment`: mass/geometric charge corrections, lab/body permanent moments and implicit TIP4P sites; [definitions and controls](dipole-analysis.md) |
| Contact and force fabric | `fabric_tensors`, `contact_fabric`: directional moments, selected physical contacts and sampled normal/tangential forces; [definitions and controls](fabric.md) |
| Contacts and rattlers | `contact_numbers`, `rattler_analysis`: sphere overlaps, typed graphs, synchronous removal and periodic copies; [definitions and controls](contact-analysis.md) |
| Angular distributions | `angular_distribution`: typed shells, degree/radian/cosine PDFs and cumulative angle populations; [definitions and controls](angular-distribution.md) |
| Collective group rotation | `group_rotation`, `group_angular_velocity`, `group_rotation_energy`: scaled singular-mode solves and finite-spin options; [definitions and controls](group-rotation.md) |
| Group rotational moments | `inertia_tensor`, `angular_momentum`: unwrapped orbital and intrinsic sphere/body moments; [definitions and controls](mass-rotation.md) |
| Displacement statistics | `displacements`, `mean_squared_displacement`, `non_gaussian_displacement`, `velocity_autocorrelation`, `DisplacementTracker`; [definitions and controls](correlations.md) |
| Mass centers and group shapes | `center_of_mass`, `center_of_mass_velocity`, `gyration`: unwrapped weighted moments and principal invariants; [definitions and controls](gyration.md) |
| Radial entropy fingerprints | `pair_entropy`: Gaussian source grids, global/local density, neighbor averages and complete images; [definitions and controls](pair-entropy.md) |
| Angular crystal classes | `ackland_analysis`: both source variants, adaptive shells, angular histograms and complete images; [definitions and controls](ackland.md) |
| Planar orientational structure | `hexatic_order`: projected complex phases, full 3D neighbor selection, planar lattices and complete images; [definitions and controls](hexatic.md) |
| Connectivity structure | `cluster_ids`, `fragment_ids`, `aggregate_ids`: transitive spatial/bond components, selected groups, image exclusions and exact integer labels; [definitions and controls](connectivity.md) |
| Common-neighbor structure | `common_neighbor_analysis`: FCC/HCP/BCC/icosahedral classes, full graph signatures and primitive image shells; [definitions and controls](common-neighbors.md) |
| Bond-orientational structure | `bond_orientational_order`, `orientational_coordination`: Steinhardt invariants, normalized harmonic components and connected crystal counts; [definitions and source conventions](orientation.md) |
| Snapshot structure | `coordination_numbers`, `centrosymmetry`, `radial_distribution`: grouped/type-resolved counts, local axes, partial RDF normalization and complete images; [conventions and controls](structure.md) |
| N-M softened cores | `NMPair`, `SplitNMPair`: minimum-based powers, equal-power limits, continuous LJ tails, explicit imports and complete image work; [equations and source differences](nm-pairs.md) |
| Spectral neighbor models | `SNAP` / `snap`: linear, quadratic and chemical bispectra, full energy derivatives, model files and periodic images; [conventions and controls](snap.md) |
| Embedded-ion forces | `EIM` / `EmbeddedIon`: inferred ionic charges, full coupling-force chains, source spline/analytic modes, element files and exact continuation; [equations and controls](eim.md) |
| EDIP environments | `EDIP`: analytic directed site energies, complete coordination-force chains, mixed-element files, image stars and exact continuation; [equations and controls](edip.md) |
| Vashishta many-body forces | `Vashishta`: force-shifted screened radial terms, angular image stars, element-triplet files, aliases/NULL mappings and exact continuation; [equations and controls](vashishta.md) |
| Live-diameter LJ | `SphereLennardJones`, `SphereLennardJonesMixture`: current radii set LJ diameters and cutoffs, typed source mixing/imports and complete images; [equations and controls](sphere-lj.md) |
| Bond-valence corrections | `BondValence`, `BondValenceVector`: scalar/vector site penalties, noncentral forces, source imports and exact continuation; [equations and controls](bond-valence.md) |
| Explicit three-water correction | `E3B`: two-body and all three-body terms, complete molecular images, source presets, component energies and exact continuation; [equations and controls](e3b.md) |
| Standalone Coulomb exclusions | `CoulombExclusions`: complete bare molecular corrections, composition with full charge solvers, translated image work and exact continuation; [equations and controls](coulomb-exclusions.md) |
| GROMACS additive switches | `GromacsLennardJones`, `GromacsCoulomb`: conservative per-power switching, typed source mixing/imports, stable tails and exact continuation; [equations and controls](gromacs.md) |
| Relative-resolution LJ | `RelResLennardJones`, `RelResPairs`: conservative fine/coarse force bridges, source site mixing/imports, complete images and exact continuation; [equations and controls](relres.md) |
| Slater Ewald charges | `SlaterEwald`: fused finite real kernel, direct reciprocal/self/background sums, complete images, molecular image weights and exact continuation; [equations and controls](slater-ewald.md) |
| Finite Slater charges | `SlaterCoulomb`: analytic finite core, typed cutoff mixing/imports, complete images and exact continuation; [equations and controls](slater-coulomb.md) |
| MOMB pair forces | `MOMB`: Morse plus damped Grimme dispersion, typed source imports, stable logistic products, complete images and exact continuation; [equations and controls](momb.md) |
| MDF pair tapers | `MDFPairs`: quintic energy switching for typed LJ, A/B and Buckingham laws, source imports/mixing, complete images and exact continuation; [equations and controls](mdf-pairs.md) |
| Ionic and reference-fluid pairs | `BornGaussian`, `Pedone`, `UhlenbeckFord`, `HarmonicRepulsion`: conservative laws, typed source imports/mixing, complete images and exact continuation; [equations and controls](fluid-radial.md) |
| Implicit dielectric corrections | `DielectricCorrection`: distance-dependent charge screening, Coulomb composition, typed imports, complete images and exact continuation; [equations and controls](dielectric-correction.md) |
| Additional radial laws | `Beck`, `Pirani`, `WangFrenkel`: softened dispersion, variable exponents, finite normalized wells, typed imports and complete images; [equations and controls](special-radial.md) |
| YAFF switched pairs | `YAFFPairs` / `yaff_pairs`: cubic-switched LJ/MM3, mixed Gaussian radii, direct Ewald, complete real images and full cell work; [equations and controls](yaff-pairs.md) |
| MM3 bonds | `MM3Bonds` / `mm3_bonds`: signed quartic bond stretching, Angstrom conversion, full cell work, typed imports and exact continuation; [equations and controls](mm3-bonds.md) |
| MOF-FF interactions | `DampedBuckingham`, `MOFFFPairs`, `CosineBuckinghamAngles`: damped dispersion, Gaussian DSF/Ewald charges, explicit endpoint cores, conservative cell work and typed imports; [equations and controls](mofff.md) |
| UF3 models | `UF3` / `uf3`: ordered radial and center-based tensor splines, alloy files, full periodic images and cell work; [equations and controls](uf3.md) |
| Bend-weighted torsion tables | `BendWeightedDihedrals` / `bend_weighted_dihedrals`: source `table/cut` quadratic envelopes, typed imports, conservative three-angle forces and complete cell work; [equations and controls](bend-weighted-dihedrals.md) |
| Cyclic torsion tables | `TabulatedDihedrals` / `tabulated_dihedrals`: source periodic sections, linear/spline and `NOF` modes, conservative force integrals, explicit mean projection and embedded continuation; [conventions and controls](dihedral-tables.md) |
| Spherical torsion/bend coupling | `SphericalDihedrals` / `spherical_dihedrals`: signed real-frequency three-angle expansions, ordered endpoint roles, source imports, analytic smooth limits and full cell work; [equations and controls](spherical-dihedrals.md) |
| Initial-length bond restraints | `InitialLengthBonds` / `initial_length_bonds`: per-bond captured references, source stiffness/topology import, automatic initial-state capture and fixed-reference continuation through changing cells; [conventions and controls](initial-bonds.md) |
| Cosine improper geometry | `CosineSquaredImpropers` / `cosine_squared_impropers`, `RingImpropers` / `ring_impropers`: source pair-vector and three-angle cosine laws, signed coefficients, permutation-aware topology, source imports and complete cell work; [equations and controls](cosine-impropers.md) |
| Polynomial stretching | `GromosBonds` / `gromos_bonds`, `QuarticExponentialBonds` / `quartic_exp_bonds`: signed quartic-length and anharmonic/exponential laws, source imports, stable equilibrium/exponential limits and full cell work; [equations and controls](polynomial-bonds.md) |
| Molecular dipole restraints | `DipoleAngles` / `dipole_angles`: ordered dipole/reference/dummy roles, body torques and balanced force couples, full nonsymmetric cell work, source imports and embedded continuation; [equations and controls](dipole-angles.md) |
| Molecular force tables | `TabulatedBonds` / `tabulated_bonds`, `TabulatedAngles` / `tabulated_angles`: source table sections, nonuniform spline resampling, linear/cubic force interpolation, conservative energy integrals, typed imports and embedded continuation; [conventions and controls](bonded-tables.md) |
| SPICA coarse-grained interactions | `SPICAPairs` / `spica_pairs`, `SPICAAngles` / `spica_angles`: four named Mie forms, typed harmonic bending and explicit endpoint cores, source imports, full cell work and exact continuation; [conventions and controls](spica.md) |
| DCD coordinate trajectories | `DCDWriter`, `write_dcd`, `read_dcd`, `iter_dcd`, `read_dcd_header` / `system.format="dcd"` and CLI `--dump-format dcd`: fixed-cadence float32 coordinates, optional tilted cells, explicit metadata/templates and both byte orders; [conventions and source controls](dcd.md) |
| Pair interactions | `LennardJones`, `LennardJonesMixture`, `TabulatedPair`; `Morse` / `morse`, `Buckingham` / `buckingham`, `Yukawa` / `yukawa`, `SoftPair` / `soft` |
| Smoothed LJ radial force | `SmoothLennardJones` / `smooth_lj`, `SmoothLennardJonesMixture` / `smooth_lj_mixture`: source cubic-force continuation, raw/continuous energy, stable endpoint integrals, typed mixing and source imports; [equations and controls](smooth-lj.md) |
| Linear-force-shift imports | Source `lj/smooth/linear` and `morse/smooth/linear` select existing force-shifted LJ/Morse kernels, with per-pair/global cutoffs and conflict rejection; [source controls and import conventions](linear-force-shift.md) |
| Gaussian angular free energies | `GaussianAngles` / `gaussian_angles`: typed positive Gaussian mixtures, analytic forces/cell work, stable logarithmic weights, explicit Boltzmann factors and source angular coefficient import; [equations and controls](gaussian-angles.md) |
| Meltable chain bending | `MeltableWormlikeAngles` / `meltable_wormlike_angles`: two-state canonical bending, stable populations/reference energies, analytic forces/cell work and `mwlc` coefficient import; [equations and controls](meltable-angles.md) |
| Polynomial and real Fourier bending | `QuarticAngles` / `quartic_angles`, `MM3Angles` / `mm3_angles`, `SimpleFourierAngles` / `simple_fourier_angles`: typed anharmonic/real-frequency laws, source coefficient imports, analytic forces/cell work and audited conservative MM3 energy; [equations and controls](bending-polynomials.md) |
| Ordered stretch/bend cross terms | `CrossAngles` / `cross_angles`: signed bond-bond and bond-angle coupling, ordered endpoint parameters, analytic forces/cell work, collinear radial limits and source `cross` imports; [equations and controls](cross-angles.md) |
| Typed radial mixtures and ionic pairs | `BornMayerHuggins` / `born`; `RadialMixture` / `radial_mixture`: explicit typed Morse/Buckingham/Born/Yukawa/soft tables, hybrid assignments, per-pair cutoffs, source PairIJ import and molecular/image weights; [equations and controls](radial-mixtures.md) |
| Generalized inverse-power pairs | `Mie` / `mie`, `MieMixture` / `mie_mixture`: normalized real powers, stable close-exponent evaluation, source mixing and coefficient import, conservative shifts and complete molecular/image work; [equations and controls](mie.md) |
| Charges | `Coulomb` / `coulomb`, with `method` equal to `cut`, `debye`, `dsf` or `wolf`; [Wolf force/self-energy conventions](wolf.md); `Ewald` / `ewald`; FFT `PPPM` / `pppm` |
| Implicit water charges and electric loading | `TIP4PCharges` / `tip4p_charges`: linear TIP4P/OPC M sites, conservative force projection, cut/Ewald/FFT/image kernels, ions, molecular exclusions and rigid/flexible continuation; `ElectricField` / `electric_field`: uniform charge forces, electric work and optional complete position virial; [geometry and field conventions](tip4p.md) |
| FFT polar electrostatics and slabs | `DipolePPPM` / `dipole_pppm`: mixed charge/dipole FFT energy, forces, body torques and full periodic cell work; analytic/ik mesh forces, primitive-cell image sums and molecular exclusions; `slab_factor` on both dipolar solvers adds neutral/charged open-z slabs, xy tilt, conservative work and exact restart. [Conventions and validation](polar-mesh.md) |
| Polar rigid particles | `DipoleCut` / `dipole_cut`: bare charge-charge, charge-dipole and dipole-dipole forces/torques; `DipoleField` / `dipole_field`: uniform external fields; [body moments](dipoles.md); `DipoleEwald` / `dipole_ewald`: periodic long-range forces, torques, background and full cell-work tensor; [conventions](dipole-ewald.md); `DipoleShiftedForce` / `dipole_sf`: smooth electrostatic cutoffs, pair scales and typed cutoffs; [quadratic-shift LJ composition](dipole-shifted.md); [all-image primitive cells](longrange-images.md) |
| Variable charges | `LongRangeQEq` / `qeq_long_range`: complete periodic Ewald/analytic mesh functional; [long-range charge response](longrange-qeq.md); `ChargeEquilibration` / `qeq`: native point or shielded charge equilibration; [QEq conventions](charge-equilibration.md); `ACKS2` / `acks2`: finite-range kinetic response and neutral dissociation; [ACKS2 conventions](acks2.md); `QTPIE` / `qtpie`, `RelativeQEq` / `qeq_relative`: Gaussian overlaps, relative uniform fields and complete energy derivatives; [conservative force conventions](overlap-charges.md) |
| Mutual induced dipoles | `InducedDipoles` / `induced_dipoles`: finite-cutoff isotropic/anisotropic point polarization, permanent multipoles, local self-energy, stable mutual solve, body torques and all-image work; [equations and scope](induced-dipoles.md) |
| Joint charge and dipole response | `PolarizableQEq` / `qeq_polarizable`: complete constrained finite-cutoff charge/induction functional, stable cross response, fixed groups and relaxed forces/torques/work; [equations and validation](polarizable-qeq.md) |
| Extended charge phase | `ChargeDynamics` / `charge_dynamics`: constrained fictitious-mass QEq/COMB/ReaxFF/joint charge-dipole Hamiltonians, including complete long-range, overlap, Slater/Streitz and CTIP energies; separate charge kinetic energy and exact point/finite-body NVE/NVT/NPT/Langevin phase continuation; [units and equations](charge-dynamics.md), [charge-energy families](dynamic-charge-families.md) |
| Periodic charge solves | `ScheduledCharges` / `scheduled_charges`: explicit equilibrium solve intervals, complete held-charge energies, selected/fixed sites, global protocol phase and exact ensemble continuation; [schedule and energy changes](charge-schedule.md) |
| Long-range polarization | Both response models support complete Ewald/analytic FFT functionals, neutral/charged slabs, image corrections and full work; [response and reference conventions](longrange-induced.md) |
| Shifted-force polarization | Both response models retain typed charge/mixed/dipole switches, molecular weights and image response, with smooth cutoff crossings; [equations and controls](shifted-induced.md) |
| Explicit Drude screening | `TholeCorrection` / `thole`: induced charge fractions, inherited core exclusions, typed damping/cutoffs/scales and zero-rest-length harmonic springs; [equations and scope](drude-thole.md) |
| Drude thermalization | `DrudeLangevin` / `langevin_drude`: independent center/internal Gaussian force baths, groups, zero-force removal, ramps and exact restart; `drude_kinetics` measures reduced temperatures; [equations and controls](drude-baths.md) |
| Mixed point/asphere solvents | Zero-axis point storage, mixed data import, corrected mechanical counts, RE2 integrated solvent and Gay-Berne source point convention, including images and exact NVT/NPT continuation; [equations and scope](mixed-aspheres.md) |
| General triclinic dump input | `abc origin` cells, canonical Cartesian/vector rotation, explicit quaternion frames and source basis metadata; [conventions and controls](general-dump.md) |
| General triclinic data input | `avec/bvec/cvec/abc origin` headers for all native data styles, source defaults, image translations, vector/body rotation and typed topology; [conventions and controls](general-data.md) |
| Extended XYZ input | `read_extxyz`, `iter_extxyz` / `system.format="extxyz"`: declared typed columns, masses, velocities, general cell rotation, periodicity and reference metadata; [conventions and controls](extxyz-import.md) |
| Atomic neural networks | `NeuralNetworkPotential` / `neural_network`: Gaussian and compact radial/narrow/wide angular symmetry functions, dense layer activations, analytic forces/work and embedded weights; [native format](neural-networks.md) and [trained n2p2 files](n2p2-import.md), including all eleven pinned short-range descriptor families and atomic-number-weighted species sums; [complete periodic image environments](neural-images.md) |
| Slater densities and ionic materials | `StreitzMintmire` / `streitz`: Wolf/DSF electrostatics, Slater/core integrals and variational charges, composable with EAM; `SlaterQEq` / `slater_qeq`: charge-fix kernels and conservative derivatives; [cutoff and reference conventions](streitz.md) |
| CTIP ionic materials | `CTIP` / `ctip`: shielded second-derivative shifted Coulomb energy, soft charge-bound penalties and variational response, composable with fitted EAM/FS; [solver and reference conventions](ctip.md) |
| COMB reactive materials | `COMB` / `comb`: second-generation element-triplet energies, full nonlinear charge response, analytic Slater kernels, oxide/coordination branches and explicit fixed-cutoff variants; [equations and source differences](comb.md) |
| COMB3 reactive materials | `COMB3` / `comb3`: complete polar-off third-generation energy, C/O/H angular/coordination/radical/torsion libraries, dispersion and stable Slater/core kernels, conservative charge/Cartesian/affine derivatives and embedded continuation; [equations and source differences](comb3.md) |
| Reactive mutual polarization | `ReactivePolarization` / `reactive_polarization`: complete COMB/ReaxFF plus dipolar functionals, joint stable charge/moment minima, relaxed forces/torques/work and embedded restart; [units and combined-energy controls](reactive-polarization.md) |
| Bonds | `HarmonicBonds` / `bonds`, `TypedBonds` / `typed_bonds`, `FENEBonds` / `fene_bonds`, `MorseBonds` / `morse_bonds`; `ExpandedFENEBonds` / `expanded_fene_bonds`: typed radial shifts, source data coefficients and molecular exclusions; [equations and controls](expanded-fene.md) |
| Angles | `HarmonicAngles` / `angles`, `TypedAngles` / `typed_angles`, `CosineAngles` / `cosine_angles`; `CosineSquaredAngles` / `cosine_squared_angles`, `CosineDeltaAngles` / `cosine_delta_angles`, `FourierAngles` / `fourier_angles`, including typed data coefficients; [equations and controls](molecular-angles.md) |
| Torsions | `FourierDihedrals` / `dihedrals`, `TypedDihedrals` / `typed_dihedrals`, `OPLSDihedrals` / `opls_dihedrals`, `HarmonicImpropers` / `harmonic_impropers` |
| Additional proper torsions | `MultiHarmonicDihedrals`, `NHarmonicDihedrals`, `QuadraticDihedrals`, `HelixDihedrals`, `CosineSquaredRestrictedDihedrals`, `CosineShiftExpDihedrals`: typed cosine polynomials, wrapped restraints, helical/restricted/exponential wells, full derivatives, source import and exact continuation; [equations and source conventions](proper-torsions.md) |
| Extended bending laws | `CosinePeriodicAngles`, `CosineShiftAngles`, `CosineShiftExpAngles`, `CosineSquaredRestrictedAngles`: periodic coordination, shifted/exponential wells and restricted bending, analytic collinear limits, complete derivatives and imported continuation; [equations and controls](bending-extensions.md) |
| Extended bond laws | `GeneralizedFENEBonds`, `NonlinearBonds`, `ShiftedHarmonicBonds`, `CutShiftedHarmonicBonds`, `GaussianBonds`: generalized repulsive cores, finite-deviation springs, retained cut bonds and stable effective distributions, source import and exact continuation; [equations and controls](bond-extensions.md) |
| Custom bonded energies | `ExpressionBonds`, `ExpressionAngles`, `ExpressionDihedrals`: typed mathematical formulas, analytic derivatives, source reference/offset conventions, quoted Lepton coefficient import and embedded continuation; [syntax and controls](bonded-expressions.md) |
| Custom pair energies | `ExpressionPair` / `expression_pair`: analytic distance formulas, explicit typed tables, source Lepton PairIJ import, conservative shifts, molecular/image weights and embedded continuation; [syntax and controls](pair-expressions.md) |
| Particle-dependent pair energies | `ChargeExpressionPair` / `charge_expression_pair`, `SphereExpressionPair` / `sphere_expression_pair`: current charges/radii, source-specific molecular weights, per-pair shifts, typed import and exact continuation; [units and controls](particle-expressions.md) |
| Screened nuclear expressions | `zbl(zi,zj,r)` in all three pair-expression variants: source collision constants, analytic distance chain derivatives, explicit physical unit scaling and imported continuation; [equations and controls](zbl-expressions.md) |
| Switched nuclear collision pairs | `ZBL` / `zbl`, `ZBLMixture` / `zbl_mixture`: continuous energy/force/curvature cutoff, stable outer limits, diagonal nuclear mixing and explicit cross overrides, source coefficient import and exact continuation; [equations and controls](zbl.md) |
| Gaussian pairs | `GaussianPair` / `gaussian_pair`, `GaussianBarrier` / `gaussian_barrier`, `GaussianMixture` / `gaussian_mixture`: signed tether/hydration energies, source mixing and coefficient import, geometric occupancy, conservative shifts and exact continuation; [equations and controls](gaussian-pairs.md) |
| Expanded LJ pairs | `ExpandedLennardJones` / `expanded_lj`, `ExpandedLennardJonesMixture` / `expanded_lj_mixture`: signed radial shifts, complete center cutoff geometry, source mixing/import, conservative cutoff energy and Coulomb-long composition; [equations and controls](expanded-lj.md) |
| Radius-driven expanded LJ | `SphereExpandedLennardJones` / `sphere_expanded_lj`, `SphereExpandedLennardJonesMixture` / `sphere_expanded_lj_mixture`: actual sphere sizes, current interaction bounds, source type mixing/import, conservative offsets, plastic-radius coupling and exact continuation; [equations and controls](sphere-expanded-lj.md) |
| Cubic LJ | `CubicLennardJones` / `cubic_lj`, `CubicLennardJonesMixture` / `cubic_lj_mixture`: C2 inflection splice, cubic tail, derived cutoff, stable endpoint, source type mixing/import and exact continuation; [equations and controls](cubic-lj.md) |
| Cosine adhesion / WCA | `CosineSquaredPair` / `cosine_squared_pair`, `CosineSquaredMixture` / `cosine_squared_mixture`: flat wells, cosine tails, optional/pure WCA, explicit types, stable endpoints, source import and exact continuation; [equations and controls](cosine-pair.md) |
| Dreiding hydrogen bonds | `DreidingHydrogenBonds` / `dreiding_hydrogen_bonds`: directed donor/acceptor/H assignments, 12/10 LJ or Morse, radial switching, angle offsets, imported permanent bonds, molecular weights and full cell work; [conventions and source audits](dreiding-hbond.md) |
| CHARMM switched charges | `CharmmCoulomb` / `charmm_coulomb`, `CharmmImplicitDihedrals` / `charmm_implicit_dihedrals`: explicit/implicit charge switches, conservative source-force energies, implicit 1-4 terms, image/exclusion sums, TIP4P projection and exact continuation; [equations and source audits](charmm-coulomb.md) |
| Additional improper laws | `CVFFImpropers` / `cvff_impropers`, `UmbrellaImpropers` / `umbrella_impropers`, `FourierImpropers` / `fourier_impropers`: typed plane/inversion energies, explicit center order and full conservative derivatives; [conventions and validation](molecular-impropers.md) |
| Distance improper laws | `DistanceImpropers` / `distance_impropers`, `SquaredDistanceImpropers` / `squared_distance_impropers`: atom-to-plane quadratic/quartic and squared-distance targets, typed import, explicit source ordering and conservative forces/work; [conventions and validation](distance-impropers.md) |
| CHARMM molecular terms | `CharmmLennardJones` / `charmm_lj`, `UreyBradleyAngles` / `urey_bradley_angles`, `CharmmDihedrals` / `charmm_dihedrals`, `TypedImpropers` / `typed_impropers`; [conventions and peptide validation](charmm.md) |
| Class II molecular terms | `Class2LennardJones` / `class2_lj`, `Class2Bonds` / `class2_bonds`, `Class2Angles` / `class2_angles`, `Class2Dihedrals` / `class2_dihedrals`, `Class2Impropers` / `class2_impropers`: 9-6 LJ and all base class2 bonded cross terms; [conventions and validation](class2.md) |
| Metals | `EAM` / `eam`: DYNAMO funcfl, setfl alloy and Finnis-Sinclair files; `ADP` / `adp`: extended setfl angular-dependent alloys, [conventions](angular-metals.md); explicit excluded types and [complete periodic image environments](metal-images.md) |
| Conventional MEAM | `MEAM` / `meam`: conventional element libraries and alloy parameters, screened angular density, second-neighbor reference functions, ZBL blending and analytic forces; [conventions](meam.md) |
| Multi-state MEAM | `MSMEAM` / `meam_ms`: 25-column libraries, primary and secondary angular-density channels, screened analytic forces and embedded restart; [conventions](ms-meam.md) |
| Spline MEAM | `SplineMEAM` / `meam_spline`: single/multicomponent spline-based angular density, native analytic forces and embedded file coefficients; [conventions](spline-meam.md) |
| MEAM primitive cells | `MEAMImages` / `meam_images`: conventional/MS/spline image graphs, complete translated screening ellipses, primary embedding densities, owner forces, full cell work and exact continuation; [counting and controls](meam-images.md) |
| Covalent materials | `StillingerWeber` / `stillinger_weber`, `Tersoff` / `tersoff`, plus `StillingerWeberMixture` / `stillinger_weber_mixture` and `TersoffMixture` / `tersoff_mixture` |
| Covalent primitive cells | `CovalentImages` / `covalent_images`: complete SW/Tersoff image stars, distinct image angles/bond environments, owner forces, full cell work, ignored types and shifted/ZBL/MOD variants; [counting and validation](covalent-images.md) |
| Nuclear collision blending | `TersoffZBL` / `tersoff_zbl`, `TersoffZBLMixture` / `tersoff_zbl_mixture`: screened nuclear repulsion, complete Fermi derivatives and covalent bond-order response; [units and validation](tersoff-zbl.md) |
| Modified covalent models | `TersoffModified` / `tersoff_modified`, `TersoffModifiedMixture` / `tersoff_modified_mixture`: smooth cutoff, modified angular function, separate bond exponents and MOD-C constant work; [files and conventions](tersoff-modified.md) |
| Covalent type selection and shifts | All SW/Tersoff mixtures support [ignored types](covalent-null.md); `ShiftedTersoff` / `shifted_tersoff` applies [radial bond-length shifts](shifted-tersoff.md) to ordinary, ZBL and MOD/MOD-C variants with full analytic forces/work |
| Reactive hydrocarbons | `REBO` / `rebo`: second-generation C/H bond order, geometry-driven bond formation/breaking, angular/conjugation/dihedral corrections and analytic forces; [conventions](rebo.md) |
| Reactive primitive cells | `REBOImages` / `rebo_images`: complete three-hop periodic REBO graphs, distinct image neighbors, owner force projection, self-image stress, NULL mappings and exact continuation; [counting and controls](rebo-images.md) |
| Adaptive reactive hydrocarbons | `AIREBO` / `airebo`, `AIREBOMorse` / `airebo_morse`, `AIREBOBC` / `airebo_bc`: screened intermolecular terms, explicit torsion, Morse and bond-centric fits; [conventions](airebo.md) |
| Adaptive primitive cells | `AIREBOImages` / `airebo_images`: complete periodic graphs for AIREBO/Morse/BC, image-specific connectivity screening, explicit torsions, owner projection, self-image stress and exact continuation; [counting and controls](airebo-images.md) |
| Reactive variable-charge systems | `ReaxFF` / `reaxff`: conventional/low-gradient force fields, corrected bond orders, coordination, angles, torsion/conjugation, hydrogen bonds, shielded nonbonded interactions and variational QEq, ACKS2, QTPIE or relative-potential QEq charges; [conventions and charge/force differences](reaxff.md) |
| Geometry and constraints | Restricted triclinic cells, independently periodic lattice directions; `Rattle` fixed-distance constraints; `PeriodicImages` / `periodic_images`: all finite-cutoff images and self-image cell work for supported central pairs, including primitive cells; [scope and counting](periodic-images.md) |
| Rotating spheres and contacts | `State.radii`, `angular_velocities`; `GranularContact` / `granular`: Hooke/Hertz, damping, friction and persistent shear memory; full-body NVT, NPT in all four pressure modes and Langevin `omega` baths; [conventions and validation](sphere-contacts.md); `GranularSDS` / `granular_sds`, `GranularSDSPlane` / `granular_sds_plane`: modular sliding/Mindlin, SDS rolling and SDS/Marshall twisting with persistent memory; [resistance laws](granular-resistance.md); `MaterialContact` / `material_contact`, `MaterialPlane` / `material_plane`: material Hertz/DMT adhesion and Tsuji/restitution damping; [material conventions](material-contacts.md); `JKRContact` / `jkr_contact`, `JKRPlane` / `jkr_plane`: retained tensile bridges and history-dependent pull-off; [JKR equations](jkr-contacts.md) |
| Integrated ellipsoids | `RESquared` / `resquared`: explicit Hamaker pair coefficients, analytic forces/torques, full cell work and primitive images; [finite-body scope](resquared.md) |
| Plastic contacts | `LinearPlasticContact` / `linear_plastic`, `NonlinearPlasticContact` / `nonlinear_plastic`, with corresponding `_plane` styles: EPA loading/unloading, adhesive branches, maximum-overlap memory and modular friction; [equations and controls](plastic-contacts.md) |
| Nonlocal plastic contacts | `MDRContact` / `mdr`: shared particle volume/area state, radius growth, secondary contacts, bulk confinement, obstruction screening, adhesion, both MDR damping laws and modular friction, with Cartesian and single-surface region walls and exact continuation; [MDR conventions](mdr.md) |
| CHARMM backbone corrections | `CMAP` / `cmap`: five-particle coupled dihedral maps, unchanged CHARMM22/36 coefficient files, bicubic derivatives, imported CMAP topology and exact continuation; [map and chain conventions](cmap.md) |
| Class II extensions | `Class2P6Angles`, `Class2XEAngles`, `Class2XEDihedrals`: sixth-order bending and all dissociation-aware cross terms, typed import, analytic forces/cell work and embedded continuation; [coefficient conventions](class2-extended.md) |
| CHARMM force switching | `CharmmForceSwitch`, `CoulombShiftedForce`, `CharmmForceSwitchDihedrals`: actual source switch forces with conservative energy integration, pair-only shifted charges, uncut weighted 1-4 terms, molecular/image exclusions and embedded continuation; [energy/source conventions](charmm-force-switch.md) |
| Integrated spheres and solvent | `Colloid` / `colloid`: all three exact volume-integrated LJ branches, explicit pair diameters, typed cutoffs, molecular/image weights and source PairIJ import; [equations and controls](colloid.md) |
| Surface screening and DLVO | `YukawaColloid` / `yukawa_colloid`: actual sphere radii, typed surface screening, stable energy/force shifts, polydispersity, molecular/image weights and composition with integrated colloids; [equations and controls](surface-screening.md) |
| Ellipsoids and liquid crystals | `State.semiaxes`, `quaternions`, `angular_momenta`; `GayBerne` / `gayberne`: analytic forces/torques, reversible rotation, NVE/NVT/NPT in all four pressure modes, rotational Langevin baths and exact restart; [scope and reference differences](ellipsoids.md) |
| Confinement and loading | `GranularPlane` / `granular_plane`: frictional walls with history and tangential motion; `UniformField` / `uniform_field`: selected gravity/force loading; [contact/loading conventions](walls-fields.md); `PlanarWall` / `planar_wall`: LJ 9-3/12-6/10-4-3, harmonic, Morse and integrated colloid confinement; [wall/coordinate-work conventions](planar-walls.md); `TabulatedWall` / `tabulated_wall`: user energy/force tables, conservative Hermite and reference linear/spline interpolation; [table conventions](tabulated-walls.md); `ExpressionWall` / `expression_wall`, `OutsideHarmonicWall` / `outside_harmonic_wall`: custom formulas and exterior harmonic restraints; [syntax and conventions](expression-walls.md); `RegionWall` / `region_wall`: sphere/plane/block/cylinder/cone/prism/ellipsoid contacts with analytic or user radial laws; [fixed geometry and work](region-walls.md), [more primitives](region-shapes.md); `OpenRegion`: removable faces and two-sided containers, reference or additive energy; [open geometry](open-regions.md); `MovingRegion`: rigid orientation, translation/rotation expressions and explicit driving work; [motion clock](moving-regions.md); `ReflectingWalls` / `reflecting_walls`: hard center reflection, single-pass or repeated-crossing fold; [integration conventions](reflection.md); `ThermalWalls` / `thermal_walls`: diffuse/Maxwell/CLL scattering, conveyors and exact random continuation; [thermal laws](thermal-walls.md) |
| Pressure control | `IsotropicNPT`; `AnisotropicNPT` / `npt.mode="aniso"`; `TriclinicNPT` / `npt.mode="tri"`; `AxisNPT` / `npt.mode="axes"`: selected/coupled normal lengths, partly periodic cells, chains, ramps and exact restart; [independent axes](anisotropic-pressure.md), [selected/coupled axes](axis-pressure.md), [shear](triclinic-pressure.md) |
| Boolean confinement | `UnionRegion`, `IntersectionRegion`, `region_contains`: nested allowed volumes, exposed child surfaces, open/moving children, composed motion and per-contact driving work; [scope and source differences](boolean-regions.md) |
| Nonhydrostatic loading | `StressNPT` / `npt.mode="stress"`: unequal normal and nonzero shear components, reference-cell work and resets; [scope](stress-control.md) |

Hard reflecting boundaries act as a discrete post-drift operator and have zero
continuous energy, force and virial.

Each conservative model supplies analytic Cartesian forces and all six global
virial components. Models can be added together, including multiple models
of the same style. Conservative models also work with the serial minimizer,
including [projected fixed-distance relaxation](constrained-minimization.md).
Many-body, electrostatic and triclinic calculations can use reference
kernels; their performance should not be inferred from the optimized
orthorhombic LJ benchmarks. The [explicit NumPy EAM option](eam-numpy.md)
is a separate accelerated path with its own composition and geometry limits. MPI currently supports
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
[Imported type-label maps](type-labels.md) additionally resolve named atom,
mass and topology rows and named coefficient fields into numeric types.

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
supported finite-cutoff central pair models, including cut/Debye/DSF/Wolf Coulomb.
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
Both charge solvers accept `slab_factor` for periodic-x/y, open-z
slabs, including xy tilt, charged backgrounds and conservative normal
cell work. [Slab equations, scope and validation](slab-electrostatics.md)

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
[Separate funcfl alloy mixing](funcfl-alloy.md) uses
`EAM.from_funcfl_alloy` or `format: "funcfl_alloy"` with named `files` rows.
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
interval past the last sample. The readers support single funcfl files,
explicit alloy/FS tables and source-compatible common-grid mixing of
separate funcfl files.

For single-element SW or Tersoff files use, for example,
`{"style":"stillinger_weber","file":"Si.sw","element":"Si"}`.
Mixture styles accept `file` and `type_elements`; every active element triplet
must have coefficients. Element names are exact file labels (some Tersoff
files use names such as `Si(D)`). [Ignored covalent types](covalent-null.md)
use `None`/JSON `null`, removing both central and neighbor contributions.
SW requires symmetric pair coefficients and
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
can be described by its three edge lengths. Fixed-cell Langevin baths also
support constrained motion, particle selection and target ramps, with exact
random continuation. [Conventions and validation](constrained-langevin.md).
Fixed-distance [minimization](constrained-minimization.md) projects tangent
forces and trial coordinates. Custom integration and NPT with constraints
remain rejected.
[Finite bodies and mixed systems](finite-constraints.md) retain independent
spin and orientation minimization with the same center-distance graph.

Temperature and Nose-Hoover chain masses use `3*N+3*N_body-M` degrees of freedom for
`M` independent distance constraints. Additional temperature exclusions use
`extra_dof`. Constraint forces are separate from conservative forces in a
NumPy Frame (`constraint_forces`). Pressure adds their continuous holonomic
virial; LAMMPS reports a constraint impulse virial, differing at finite
timestep. Dumps currently report conservative forces for constrained runs.
Checkpoint version 14 stores new interactions, charges and general cells;
version 15 adds constraints. Version 26 embeds complete charge velocities
and fictitious kinetic energy alongside the underlying particle/ensemble
format. Older formats remain readable.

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
additional auxiliary charge propagators and charge-energy families,
additional neural descriptors and model-file formats,
additional aspherical particle models and further MDR surface deformations,
additional force-field cross terms and constraints,
additional many-body/reactive image graphs, further system formats,
and distributed/accelerated kernels for the new physics. Native
[FFT dipoles and neutral dipolar slabs](polar-mesh.md) and
[charged dipolar slabs](charged-dipole-slabs.md) are implemented,
including both mesh force modes, body torques, full periodic cell work,
primitive-cell image sums, molecular exclusions and exact restart.
This page tracks
implemented behavior; it is not a claim of compatibility with arbitrary
LAMMPS systems.

[Long-range charge equilibration](longrange-qeq.md) now minimizes complete
Ewald/analytic-PPPM energies, including backgrounds, charge slabs, molecular
corrections, active/fixed groups and primitive-cell images, with exact restart.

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

## Recent additions

[Flow-aware stochastic temperature control](flow-stochastic-temperature.md) adds
CSVR/CSLD transitions, thermal-noise projection and complete random continuation.

[Flow-aware temperature control](flow-temperature-control.md) adds scheduled
rescaling and Berendsen relaxation, operation ordering and complete continuation.

[Flow temperature and rescaling](flow-thermal.md) add automatic current-cell
streaming fields, thermal tensors, preserved bias and finite-body observations.

[Constant velocity-gradient cell flow](cell-flow.md) adds exact coupled
stretch/shear evolution, complete continuation and source equation audits.

[Piecewise linear cell schedules](cell-schedule.md) add embedded stretch/shear
points, held final shapes, volume constraints and complete phase continuation.

[Polynomial cell targets](cell-polynomial.md) add embedded time-dependent
axial/shear displacements, volume constraints and complete phase continuation.

[Periodic cell oscillation](cell-oscillation.md) adds frozen-reference
axial/shear cycles, volume constraints and complete phase continuation.

[Volume-preserving strain](volume-deformation.md) adds one/two free
cell dimensions, frozen aspect ratios and complete geometry/bath continuation.

[Engineering strain and target cells](engineering-deformation.md) add frozen
reference lengths, explicit endpoints and compatible deformation continuation.

[Prescribed cell deformation](cell-deformation.md) adds axial/shear
velocity and true rates, affine group remapping and complete force-phase restart.

[Berendsen pressure coupling](berendsen-pressure.md) adds selected/coupled
cell relaxation, partial dilation, baths and complete force-phase continuation.

[YAML trajectory import](yaml-import.md) adds bounded source/native
streams, physical owner fields, reference observations and saved input resolution.

[YAML trajectory export](yaml-export.md) adds structured physical
snapshots, current cell geometry, thermo observations and CLI continuation.

[Extended CFG import](cfg-import.md) restores scaled cells, masses and
physical owner fields, with explicit source display recovery and saved runs.

[AtomEye CFG export](cfg-export.md) writes separate scaled-coordinate
snapshots with cell geometry, optional owner fields and CLI continuation.

[Screened electrostatic image sums](ewald-real-images.md) add primitive-cell
charge/multipole interactions, self-image work and translated exclusions.

[Real-space screened electrostatics](ewald-real.md) add charge and permanent
multipole pair contributions, stable correction limits and exact restart.

[Reciprocal multipoles](reciprocal-dipoles.md) add body-dipole Fourier/FFT contributions,
center forces, torques, all nine work components and exact body restart.

[Reciprocal-only electrostatics](reciprocal-only.md) adds direct and FFT contributions
for zero/coul systems, with self/background terms, slabs and exact restart.

[Zero pair interactions](zero-pair.md) retain mixed type cutoffs and bounded
half/full neighbor observations, with coefficient import and exact restart.

[Zero bonded interactions](zero-bonded.md) retain bonds, angles, dihedrals
and impropers for topology and exclusions, with coefficient import and restart.

[Force-biased Monte Carlo](tfmc.md) samples bounded configurations with
mass scaling, optional COM/rotation projection and exact random continuation.

[Prony-memory Langevin](prony-langevin.md) adds colored auxiliary
forces, uniform/Gaussian noise, combined projection and exact memory restart.

[Force-free and limited Verlet](verlet-controls.md) adds prescribed
velocity drift, bounded displacement, preserved forces and saved limit counts.

[Gaussian isokinetic integration](isokinetic.md) holds the initial
nuclear kinetic energy with analytic force flow and a checkpointed target.

[Gronbech-Jensen integration](gjf.md) adds eight GJ methods, full/half
velocity reporting and exact saved integration-velocity/noise continuation.

[BAOAB Langevin](baoab.md) adds kick/drift/OU/drift/kick dynamics,
mass-weighted noise projection, physical heat and complete noise restart.

[Generalized Langevin](generalized-langevin.md) adds matrix-coupled
auxiliary momenta, canonical or fixed covariance baths, stride control,
physical heat and complete auxiliary/random restart.

[Fast-forward Langevin](fast-forward-langevin.md) adds OU/Verlet/OU point dynamics, four
velocity flips, a saved heat ledger, absolute protocol targets and complete
random restart alongside unchanged Brownian phase conventions.

[CSLD velocity mixing](csld.md) adds normalized mass-metric Gaussian
heating from zero thermal motion, retained COM/component biases, finite-step
noise laws and exact absolute-step continuation.

[GRO coordinates and velocities](gro.md) add explicit atom-name mappings,
unit scales, tilted/changing cells, bounded streaming and five-column label
wraps without merging native owners.

[Canonical stochastic rescaling](canonical-rescale.md) adds the CSVR kinetic-energy
transition, bias-preserving selected velocities, dimensional small-time noise
and exact absolute-step random continuation.

[Spherical Brownian directors](brownian-sphere.md) add geometric/tangent and
projection rotation, laboratory noise, planar source conventions and
automatically restored random/body checkpoints.

[Brownian body motion](brownian-body.md) adds anisotropic mobility, rotational
diffusion and complete mixed-body random-state continuation.

[Point Brownian dynamics](brownian.md) adds overdamped drift/noise,
embedded integration settings and complete random-state continuation.

[Active intrinsic alignment](self-alignment.md) adds body/vector velocity torques,
finite cross products and complete driven rotational continuation.

[Active self-propulsion](self-propulsion.md) adds velocity/vector/body-directed
center forces, full force moments and complete driven continuation.

[PDB coordinate export](pdb-export.md) adds checked fixed-column ensembles,
explicit chemistry/connectivity and coordinate-only imports.

[Mass-center coordinate control](recenter.md) adds ordered recentering before
force evaluation, current-cell targets and complete physical-state continuation.

[Plain XYZ export and streaming input](xyz-export.md) add source-compatible labels,
full-precision center coordinates and explicit command-line naming.

[Extended XYZ export](extxyz-export.md) adds full-precision streaming, native physical
columns and command-line trajectories across particle shapes and ensembles.

[Hessian-free Newton relaxation](hftn.md) adds bounded trust-region steps,
force-difference curvature and complete physical-state continuation.

[Adaptive FIRE relaxation](fire.md) adds four integration schemes, ABC-FIRE mixing,
bounded geometry and exact continuation after completed relaxation.

[QuickMin damped relaxation](quickmin.md) adds mass-preconditioned artificial dynamics,
static/distance/body geometry and exact follow-up continuation.

[Berendsen temperature coupling](berendsen.md) adds active-timestep thermal relaxation,
finite dimensional increments and complete bias-preserving continuation.

[Binary custom trajectory export](binary-export.md) adds full-precision streaming,
exact tilted-cell vectors and command-line output across native ensembles.

[Binary custom-dump imports](binary-dump.md) add bounded chunk decoding,
source metadata, both byte orders and complete native continuation.

[Scheduled heat exchange](heat-drive.md) adds scalar and particle rate fields,
active-timestep impulses and complete absolute-clock continuation.

[Scheduled temperature rescaling](temperature-rescale.md) adds thermal impulses,
embedded target ramps, preserved drift and exact continuation.

[Scheduled momentum removal](momentum-control.md) adds collective velocity corrections,
optional energy restoration and exact completed-step continuation.

[Scheduled one-way gates](one-way.md) add completed-step velocity impulses,
dynamic region volumes and exact continuation after direction reversal.

[Constant-flow momentum control](flow-momentum.md) adds ordered mass-weighted force balance,
explicit work diagnostics and complete point/sphere/body continuation.

[Collective group torque](group-torque.md) adds inertia-based center-force couples,
centripetal acceleration, singular projections and exact driven continuation.

[Collective density bias](density-bias.md) adds normalized Fourier-mode umbrellas,
fixed wavevectors, optional cell work and complete group continuation.

[Variable-radius walls](breathing-regions.md) add breathing spheres and cylinders, deformation work
and MDR surface velocity with complete shape-phase continuation.

[Boolean MDR boundaries](mdr-boolean.md) add exposed nested surfaces, independent child motion
and stable face histories across complete continuation.

[Rotating MDR boundaries](mdr-rotation.md) add contact-point rigid velocity,
raw-angle clocks, periodic winding and complete pose continuation.

[Multi-face MDR confinement](mdr-facets.md) adds blocks, prisms and capped cylinders,
stable face histories and explicit source indexing/precision audits.

[Finite-temperature charge baths](charge-bath.md) add constrained Gaussian noise,
independent charge temperatures and reproducible half-step continuation.

[Fixed-atom DCD trajectories](dcd-fixed.md) add compressed free-row records,
complete frame reconstruction and checked fixed-ID export.

[Curved and translating MDR walls](mdr-regions.md) add prescribed surface motion,
curvature-aware spin resistance and complete wall-history continuation.

[Independent charge cooling](charge-damping.md) adds a zero-temperature charge bath,
separate charge temperature/power and exact phase continuation.

[Quadratic minimization search](quadratic-linesearch.md) adds bounded directional-force
interpolation, arithmetic safeguards and embedded protocol settings.

[Minimization force norms](minimization-norms.md) add global, per-vector and component
criteria with stable reductions and embedded protocol settings.

[Steepest-descent minimization](steepest-descent.md) adds fresh-gradient relaxation,
static/distance constraints and embedded protocol continuation.

[Static force-subspace minimization](projected-minimization.md) adds frozen coordinates,
group translations, line/plane relaxation and reaction-aware convergence.

[Line and plane force projection](force-projection.md) adds exact direction ratios,
ordered processing, mechanical work and embedded continuation.

[Group force averaging](average-force.md) adds arithmetic means, equal offsets,
region intersections, mechanical work and exact embedded continuation.

[Force replacement](force-override.md) adds preserved/zero/expression components,
ordered pair/bond processing, original-force/work diagnostics and exact continuation.

[Torque replacement](torque-override.md) adds preserved/zero/expression components,
ordered overrides, original-torque/work diagnostics and embedded continuation.

[Ordered Cundall dynamics](cundall-dynamics.md) adds force/torque processing in run files,
contact-memory preservation and exact embedded continuation.

[Cundall damping](cundall-damping.md) adds ordered sphere force/torque corrections,
type/particle scaling and ideal/measured mechanical power.

[Nonlinear sphere drag](nonlinear-sphere-drag.md) adds moving-fluid Schiller-Naumann forces,
factored Reynolds powers and fluid-relative dissipation diagnostics.

[Translational viscous drag](viscous-drag.md) adds center friction for every particle
shape, power diagnostics and exact point-force cache continuation.

[Sphere rotational drag](sphere-rotational-drag.md) adds signed spin damping, type/particle
scaling, removed-power diagnostics and cached-torque continuation.

[Torque expression fields](torque-fields.md) add step, spatial and material
components, bounded evaluation and embedded parameters.

[Intrinsic torque](intrinsic-torque.md) adds scheduled finite-particle spin drives,
region selections, torque composition and embedded continuation.

[Cosine acceleration](cosine-acceleration.md) adds the periodic external drive,
explicit force moments and embedded trajectory continuation.

[Cosine-flow analysis](cosine-flow.md) adds velocity amplitudes, profile-bias
temperatures/tensors and explicit viscosity scaling.

[Particle heat fields](particle-heat.md) add independent owner scales, momentum
correction and explicit requested/measured heat diagnostics.

[Muller-Plathe momentum exchange](momentum-swap.md) adds selected velocity components,
finite targets, unequal masses and measured momentum transfers.

[Muller-Plathe exchange](thermal-swap.md) adds ranked hot/cold slab pairs,
unequal-mass reflections and measured energy/momentum diagnostics.

[Scalar heat exchange](heat-exchange.md) adds momentum-preserving heating/cooling,
region selection, explicit rate impulses and measured energy diagnostics.

[Time correlations and transport](time-correlations.md) include seven pair
selections, cumulative integration and two/three-dimensional conductivity.

[Heat-current analysis](heat-flux.md) contracts explicit particle fields,
with symmetric/centroid stress, volume normalization and exact continuation.

[Core/shell kinetic analysis](core-shell-kinetics.md) includes pair-center
temperature, thermal/laboratory tensors and bias-preserving snapshot rescaling.

[Constant-magnitude attraction](attraction-field.md) includes projected
targets, dead zones, conservative energy and exact ensemble continuation.

[Whole-group springs](group-spring.md) include mass-center tethering and
coupling, overlapping groups, rest lengths and exact ensemble continuation.

[Individual position springs](particle-springs.md) include all seven
Cartesian directions, fixed captured origins and exact ensemble restart.

[Radius-of-gyration springs](gyration-spring.md) include fixed/captured
targets, mass-weighted forces, minimization and exact ensemble continuation.

[Chunk mass-center springs](chunk-springs.md) include mass-weighted forces,
automatic captured references, full optional cell work and exact restart.

[Property chunks](property-chunks.md) include type/molecule/property
assignment, exact integer identities and explicit limit/compression order.

[Cylindrical chunks](cylindrical-chunks.md) include radial/axial assignment,
all axes, lattice scaling, bounds, compression and explicit radial images.

[Spherical chunks](spherical-chunks.md) include radial assignment,
compression, unit scaling and closest images of tilted cells.

[Spatial chunks](spatial-chunks.md) include rectangular assignment,
axis ordering, bounds, lattice units, compression and moving regions.

[Particle and local reductions](reductions.md) include absolute/squared
statistics, dynamic regions and extremum-owner replacements.

[Chunk momentum correction](chunk-momentum.md) includes selected linear
and orbital projections, preserved intrinsic spin and per-chunk rescaling.

[Chunk dipole measurement](chunk-dipoles.md) includes charged centers,
laboratory/body moments and implicit TIP4P sites across chunk boundaries.

[Chunk reductions and spreading](chunk-values.md) support sum/min/max/mean,
independent receiving groups and numeric defaults for undefined values.

[Chunk correlations](chunk-correlations.md) include fixed-reference COM
MSD/VACF, owner/mass validation and exact saved-reference continuation.

[Chunk mechanics](chunk-mechanics.md) includes finite inertia/spin,
orbital or intrinsic rotation fits and supplied force/torque moments.

[Chunk kinetic analysis](chunk-kinetics.md) includes arbitrary labels,
COM/internal energy decomposition and explicit atom/chunk DOF.

[Region-selected temperature](region-kinetics.md) includes moving regions,
current spatial DOF and selected snapshot thermal rescaling.

[Rotation-removed temperature](rotation-kinetics.md) covers selected
collective drift and orbital rotation removal before thermal analysis.

[Finite-particle kinetic analysis](finite-kinetics.md) covers selected
spin and combined temperatures, bias removal and world/source tensors.

[Velocity assignment](velocity-assignment.md) supports selected constants,
per-particle fields and clamped ramps with preserved components and addition.
