# Feature catalog and validation history

Start with the [MatterWeave quickstart](../README.md) for installation and
first runs. This catalog preserves the detailed feature descriptions and
recorded validation history. Historical test counts describe their recorded
builds; the current package checks run through the test suite and CI.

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

[Time correlations and transport](time-correlations.md) add all-origin
pair averages, cumulative integration and Green-Kubo conductivity scaling.

[Heat-current analysis](heat-flux.md) adds energy/stress contractions,
centroid tensors, explicit unit/volume conversion and exact continuation.

[Core/shell kinetic analysis](core-shell-kinetics.md) adds pair-center
temperature, both tensor conventions and internal-motion-preserving rescaling.

[Constant-magnitude attraction](attraction-field.md) adds point, line
and plane targets, dead zones, conservative energy and periodic cell work.

[Whole-group springs](group-spring.md) tether or couple mass centers,
with directional projections, rest lengths and complete force responses.

[Individual position springs](particle-springs.md) add directional
tethers with captured origins, full optional cell work and exact restart.

[Radius-of-gyration springs](gyration-spring.md) add group restraints,
captured targets, conservative forces, cell work and embedded continuation.

[Chunk mass-center springs](chunk-springs.md) add conservative tethers,
automatic reference capture, cell work and embedded continuation.

[Property chunks](property-chunks.md) derive labels from types,
molecules and supplied properties, with explicit compression and limits.

[Cylindrical chunks](cylindrical-chunks.md) combine radial shells and
axial slabs, with explicit Cartesian radial images and planar inputs.

[Spherical chunks](spherical-chunks.md) add concentric shell labels,
stable radial distances and tilted-cell nearest images.

[Spatial chunks](spatial-chunks.md) derive slab, pencil and brick
labels, with bounds, compression and current-cell metadata.

[Particle and local reductions](reductions.md) add all ten statistics,
region selection and values selected from the owner of an extremum.

[Chunk momentum correction](chunk-momentum.md) adds independent
linear/orbital projections and per-chunk kinetic energy restoration.

[Chunk dipole measurement](chunk-dipoles.md) adds charged centers,
laboratory/body moments and split-water TIP4P charge sites.

[Chunk reductions and spreading](chunk-values.md) add scalar/vector
sum, min, max and mean fields with explicit empty-value defaults.

[Chunk correlations](chunk-correlations.md) add fixed COM displacement,
velocity correlations and explicit saved references with owner checks.

[Chunk mechanics](chunk-mechanics.md) adds centers, shape, finite
inertia/spin, collective angular velocity and supplied force moments.

[Chunk kinetic analysis](chunk-kinetics.md) adds arbitrary chunk
temperatures, COM/internal energies, empty chunks and explicit DOF.

[Region-selected temperature](region-kinetics.md) adds dynamic
spatial selections, kinetic diagnostics and snapshot thermal rescaling.

[Rotation-removed temperature](rotation-kinetics.md) measures thermal
motion after selected collective drift and orbital rotation removal.

[Finite-particle kinetic analysis](finite-kinetics.md) adds selected
spin temperatures, world kinetic tensors and explicit source conventions.

[Velocity assignment](velocity-assignment.md) adds selected constants,
per-particle fields, component preservation, addition and spatial ramps.

[Configuration displacement](displacement.md) adds translation,
particle fields, ramps, seeded random moves and finite-body rotations.

[Seeded velocity initialization](velocity-initialization.md) adds
uniform/Gaussian streams, mass scaling, momentum removal and thermal normalization.

[Temperature rescaling](temperature-scaling.md) sets selected thermal
temperatures while retaining COM, streaming and excluded velocity components.

[Snapshot momentum correction](momentum.md) adds selected drift and
orbital rotation removal, optional energy restoration and diagnostics.

[Group force moments](force-moments.md) add net forces, orbital and
intrinsic torques, arbitrary origins and instantaneous power.

[Spatial kinetic profiles](profile-kinetics.md) add mass-weighted
local flow removal and explicit global/per-bin thermal normalization.

[Streaming velocity fields](velocity-bias.md) add clamped ramps and
tilted-cell deformation fields for kinetic analysis.

[Selected kinetic analysis](kinetic-analysis.md) adds component and
drift removal, kinetic tensors and explicit temperature degrees of freedom.

[Group dipole measurement](dipole-analysis.md) adds charged-group
corrections, permanent moments and implicit TIP4P charge positions.

[Contact and force fabric](fabric.md) adds directional tensors,
typed contact selection and explicit normal/tangential force samples.

[Sphere contact analysis](contact-analysis.md) adds contact counts,
rattler removal waves, typed cutoffs and periodic contact graphs.

[Angular distributions](angular-distribution.md) add typed radial-shell
angle histograms, probability densities and cumulative angle populations.

[Collective rotation](group-rotation.md) adds angular velocity,
rotational energy and explicit principal-mode selection for linear groups.

[Group rotation](mass-rotation.md) adds unwrapped inertia tensors and
angular momentum with sphere and ellipsoid spin.

[Displacements and correlations](correlations.md) add ID-matched MSD,
non-Gaussian moments, VACF and persistent running references.

[Mass centers and gyration](gyration.md) add weighted centers,
unwrapped shape tensors and principal anisotropy measures.

[Pair entropy](pair-entropy.md) adds smoothed radial fingerprints,
explicit local density and neighbor averaging.

[Ackland crystal analysis](ackland.md) adds angular histograms, both
source classification variants and complete periodic shells.

[SNAP models](snap.md) add linear, quadratic and chemical bispectra,
analytic forces, model files and complete periodic neighborhoods.

[Hexatic analysis](hexatic.md) adds projected complex bond order,
planar crystal phases and complete image environments.

[Connectivity analysis](connectivity.md) adds spatial clusters, explicit
bond fragments and aggregates with exact integer component labels.

[Common-neighbor analysis](common-neighbors.md) classifies FCC, HCP, BCC
and icosahedral environments with complete physical graph signatures.

[Bond-orientational analysis](orientation.md) adds Steinhardt invariants,
normalized harmonic components and crystal connection counts.

[Snapshot structure analysis](structure.md) adds coordination counts,
centrosymmetry with local axes and partial radial distributions.

[N-M and split-core wells](nm-pairs.md) add softened cores, continuous
LJ tails, source coefficient imports and exact ensemble continuation.

[Embedded-ion interactions](eim.md) add inferred charges, complete
coupling forces, source splines and published EIM potential files.

[EDIP environments](edip.md) add coordination-dependent pair/angular
forces, mixed-element files and complete periodic image environments.

[Vashishta interactions](vashishta.md) add screened pair and angular
forces, published potential files and complete periodic environments.

[Live-diameter LJ](sphere-lj.md) adds sphere-size mixing, radius-based
cutoffs, source imports and exact continued dynamics.

[Scalar and vector bond valence](bond-valence.md) add conservative
site penalties, source coefficient imports and complete periodic images.

[E3B water corrections](e3b.md) add explicit three-water interactions,
complete molecular images, source presets and exact continued dynamics.

[Standalone Coulomb exclusions](coulomb-exclusions.md) add complete
molecular charge corrections, solver composition and translated image work.

[GROMACS LJ/Coulomb switching](gromacs.md) adds additive energy
corrections, typed source mixing/imports, stable tails and exact continuation.

[Relative-resolution LJ pairs](relres.md) add fine/coarse force
bridges, source site mixing/imports, periodic images and exact continuation.

[Slater Ewald charges](slater-ewald.md) add finite-core long-range
electrostatics, backgrounds, molecular image weights and exact continuation.

[Finite Slater charge pairs](slater-coulomb.md) add regular overlap,
typed cutoff mixing, source imports, periodic images and exact continuation.

[MOMB pair forces](momb.md) add Morse wells and damped Grimme
dispersion, typed source imports, periodic images and stable limits.

[MDF energy tapers](mdf-pairs.md) add smooth typed LJ, A/B and
Buckingham forces, source imports, periodic images and exact continuation.

[Born/Gaussian, Pedone and reference-fluid pairs](fluid-radial.md) add
four radial laws with source imports, typed mixing and stable limits.

[Distance-dependent dielectric corrections](dielectric-correction.md) add
implicit-solvent charge profiles, Coulomb composition and typed imports.

[Beck, Pirani and Wang-Frenkel pairs](special-radial.md) add
analytic radial laws, typed imports, periodic images and stable limits.

[YAFF switched pairs](yaff-pairs.md) add cubic-switched LJ/MM3,
mixed Gaussian charge radii, Ewald sums and typed source imports.

[MM3 bonds](mm3-bonds.md) add anharmonic stretching with explicit
Angstrom conversion, typed imports and exact continuation.

[MOF-FF interactions](mofff.md) add damped Buckingham, Gaussian
DSF/Ewald charges and cosine/endpoint angle forces with source imports.

[UF3 splines](uf3.md) add ordered pair and center-based tensor models,
alloy files, complete periodic images and exact continuation.

[Bend-weighted torsion tables](bend-weighted-dihedrals.md) add source
`table/cut` envelopes and conservative coupling of all three angles.

[Periodic dihedral tables](dihedral-tables.md) add cyclic source
imports, linear/spline force laws and conservative periodic energies.

[Spherical torsion/bend coupling](spherical-dihedrals.md) adds typed
angular expansions, source imports and analytic smooth collinear limits.

[Initial bond restraints](initial-bonds.md) capture a separate length
for each bond and preserve those references through protocols and restart.

[Cosine and ring impropers](cosine-impropers.md) add source pair-vector
and three-angle geometry, analytic forces and typed coefficient imports.

[Polynomial and exponential bonds](polynomial-bonds.md) add GROMOS
stretching and `quartic/exp`, with typed source imports and stable forces.

[Dipole orientation restraints](dipole-angles.md) add molecular body
alignment, conservative force couples and full shear work.

[Tabulated bonds and angles](bonded-tables.md) add source table imports,
linear/spline forces and conservative integrated energies.

[SPICA pairs and angles](spica.md) add all four named Mie forms,
explicit endpoint cores, source angle imports and charged composition.

[Bond-angle cross terms](cross-angles.md) add ordered stretch/bend
coupling, source imports and full analytic cell work.

[Quartic, MM3 and simple Fourier bending](bending-polynomials.md) add
typed angle laws, source imports and conservative source-force energies.

[Meltable chain angles](meltable-angles.md) add `mwlc` bending with
stable two-state populations and source coefficient import.

[Gaussian angle mixtures](gaussian-angles.md) add typed angular free
energies, source coefficient import and stable narrow-distribution forces.

[Linear-force-shift imports](linear-force-shift.md) recognize source
`lj/smooth/linear` and `morse/smooth/linear` with their correct force convention.

[Smoothed LJ forces](smooth-lj.md) add `lj/smooth`, including typed
mixing, source coefficient imports and stable cutoff energies.

[DCD trajectories](dcd.md) add binary coordinate import and output,
including tilted cells, metadata templates and both byte orders.

[Custom dump import](dump-import.md) reads saved coordinates and velocities as starting configurations; [polar charge response](polar-qeq.md) couples variational charges to rotating permanent dipoles.

MatterWeave is an extensible, pure-Python molecular dynamics engine for
classical particle systems. A particle can represent an atom or a coarse-grained
bead. Combine pair, electrostatic, bonded, metal and covalent interactions,
run bonded forces alone, or supply
[your own position-dependent forces](custom-potential.md). Systems can have open boundaries
or orthorhombic/triclinic cells with independently periodic directions.

Additional native controls include [individual axis targets](axis-controls.md),
[selected shear generators](selective-shear.md),
[dilation selections](dilation-groups.md),
[constrained Langevin](constrained-langevin.md), and
[explicit periodic molecular graphs](lifted-image-exclusions.md).

[Integrated RE-squared bodies](resquared.md),
[atomic neural-network potentials](neural-networks.md), and
[fixed-distance energy relaxation](constrained-minimization.md) extend
native conservative models and minimization.

[Trained n2p2 models](n2p2-import.md) include compact and
atomic-number-weighted descriptors. [Tersoff/ZBL](tersoff-zbl.md)
adds screened nuclear repulsion for close covalent encounters.
[Modified Tersoff and MOD-C](tersoff-modified.md) add smooth covalent
cutoffs, modified angular response and optional constant pair work.
[Mutual induced dipoles](induced-dipoles.md) add variational
isotropic/anisotropic response with conservative forces, torques and work.
[Joint charge and polarization](polarizable-qeq.md) relaxes charges
and induced moments in the same constrained energy functional.
Both response models include [Ewald/FFT polarization and charged slabs](longrange-induced.md).
They also retain [typed shifted-force cutoffs](shifted-induced.md)
through mutual and joint relaxation.
[Explicit Drude Thole screening](drude-thole.md) adds inherited
molecular exclusions and zero-rest-length oscillator springs.
[Drude Langevin baths](drude-baths.md) independently control hot
center and cold internal motion, with reduced kinetic measurements.
[Mixed point/ellipsoid systems](mixed-aspheres.md) include solvent
interaction branches and count only finite-body rotational degrees of freedom.
[Center-distance constraints](finite-constraints.md) also preserve
independent spin in fixed-cell dynamics and orientation minimization.
[General triclinic dump input](general-dump.md) rotates cell/state
vectors consistently and retains explicit quaternion frame conventions.
[General triclinic data files](general-data.md) also support direct
import, including molecular topology and mixed point/body state.
[Extended XYZ import](extxyz-import.md) reads declared columns, masses,
velocities and general cells, with typed reference metadata and streaming frames.
[Typed molecular bending](molecular-angles.md) adds cosine-squared,
cosine-delta and Fourier angles, with source data coefficients and exact restart.
[Shifted FENE bonds](expanded-fene.md) add typed polymer bead-size
shifts, source coefficients and explicit molecular exclusions.
[Integrated colloids](colloid.md) add exact sphere/solvent volume
interactions, typed pair import and primitive-image work.
[Surface screening and DLVO](surface-screening.md) use actual sphere
radii, stable shifted cutoffs and exact finite-body continuation.
[Typed radial mixtures](radial-mixtures.md) add Born ionic pairs,
per-pair Morse/Buckingham/Yukawa/soft parameters and complete PairIJ import.
[Second-generation COMB](comb.md) adds complete nonlinear charge
response, published element-triplet fits and analytic energy derivatives.
[Third-generation COMB](comb3.md) adds complete C/O/H libraries,
radical/torsion and dispersion terms, with conservative joint charge response.
[Plastic sphere and wall contacts](plastic-contacts.md) retain maximum
overlap for elastic-plastic-adhesive loading, unloading and exact restart.
[Nonlocal MDR contacts](mdr.md) couple particle volume, confinement,
radius growth, obstruction screening and secondary contacts, including plane walls.
[CHARMM CMAP corrections](cmap.md) couple overlapping backbone
dihedrals using unchanged map files, full derivatives and embedded restart.
[Extended Class II terms](class2-extended.md) add sixth-order bending
and dissociation-aware angle/torsion cross terms with complete import.
[CHARMM force switching](charmm-force-switch.md) adds conservative
force integrals, shifted Coulomb and source-compatible weighted 1-4 forces.
[Implicit TIP4P/OPC charge sites](tip4p.md) project electrostatic and
uniform-field forces onto physical water atoms, with rigid and flexible dynamics.
[Generalized Mie interactions](mie.md) add normalized noninteger powers,
typed mixing, molecular/image exclusions and imported coefficient tables.
[Wolf electrostatics](wolf.md) retain source forces and self energy
with a conservative pair integral and explicit source-energy audit.
[Additional proper torsions](proper-torsions.md) include arbitrary
cosine polynomials, wrapped restraints, helical, restricted and exponential wells.
[Extended bending laws](bending-extensions.md) add periodic coordination
angles, shifted/exponential wells and restricted bending with analytic limits.
[Extended bond laws](bond-extensions.md) add generalized FENE cores,
finite-deviation springs, shifted wells and stable Gaussian effective potentials.
[Custom bonded expressions](bonded-expressions.md) evaluate user-defined
bond, angle and torsion energies with analytic forces and Lepton coefficient import.
[Custom pair expressions](pair-expressions.md) add typed distance formulas,
conservative shifts, molecular weights and complete periodic images.
[Particle-dependent expressions](particle-expressions.md) use current charges
or sphere radii, including typed import and per-pair cutoff shifts.
[Screened collision expressions](zbl-expressions.md) add the source
`zbl()` kernel with analytic forces and explicit physical unit scaling.
[Switched ZBL pairs](zbl.md) add the complete smooth cutoff,
automatic nuclear type mixing and explicit cross-pair assignments.
[Gaussian pair models](gaussian-pairs.md) add tether wells and
normalized hydration barriers, signed type mixing and geometric occupancy.
[Expanded LJ pairs](expanded-lj.md) add radial size shifts, source
mixing, conservative cutoff offsets and explicit long-range charge composition.
[Radius-driven expanded LJ](sphere-expanded-lj.md) uses live spherical
sizes, recomputes interaction ranges and supports growing plastic-contact radii.
[Reactive charge and induced-dipole response](reactive-polarization.md)
minimizes complete COMB/COMB3/ReaxFF energies together with mutual polarization.
[Boolean region walls](boolean-regions.md) add nested unions,
intersections, complements and independently moving child surfaces.
[Fictitious-mass charge dynamics](charge-dynamics.md) propagate
constrained charges and velocities with complete Hamiltonians and exact restart.
Their [charge-energy families](dynamic-charge-families.md) include
long-range, overlap-field, Slater/Streitz and soft-bound CTIP functionals.
[Named data-file types](type-labels.md) resolve all five LAMMPS type
namespaces, labeled masses/topology and explicit coefficient conventions.
[Periodic charge updates](charge-schedule.md) retain a global solve
interval and exact held-charge continuation across nuclear ensembles.
[CVFF and inversion impropers](molecular-impropers.md) add typed
plane torsions, umbrella energies and summed Fourier inversion terms.
[Distance impropers](distance-impropers.md) restrain atom-to-plane
heights with quadratic/quartic and squared-distance target energies.
[Covalent image environments](covalent-images.md) retain complete
SW/Tersoff neighbor images and angular sums in primitive periodic cells.
[REBO image graphs](rebo-images.md) retain complete three-hop C/H
coordination, conjugation and dihedral environments in primitive cells.
[AIREBO image graphs](airebo-images.md) add screened LJ/Morse images,
explicit torsions and bond-centric fits with exact bath continuation.
[MEAM image graphs](meam-images.md) retain translated screening
ellipses and angular densities for conventional, multi-state and spline fits.
[Cubic LJ](cubic-lj.md) adds an inflection-point cubic attractive tail,
derived cutoff geometry, typed mixing and stable zero energy/force limits.
[Cosine-squared adhesion](cosine-pair.md) adds soft wells, WCA cores,
the pure-WCA limit and explicit typed assignments with stable endpoints.
[Dreiding hydrogen bonds](dreiding-hbond.md) add directed LJ/Morse
donor-acceptor-H terms, angle offsets and complete periodic cell work.
[CHARMM switched charges](charmm-coulomb.md) add explicit/implicit
electrostatics, implicit 1-4 terms, image sums and TIP4P projection.

Native models now include Coulomb/DSF, direct Ewald and FFT PPPM electrostatics,
heterogeneous molecular topology, fixed-distance RATTLE constraints, EAM
alloy/FS metals, conventional, multi-state and spline MEAM, Stillinger-Weber/Tersoff
covalent materials and mixtures, and reactive C/H REBO and AIREBO interactions,
including AIREBO-M and bond-centric fits. Native [ReaxFF](reaxff.md)
adds general reactive force fields with bond-order corrections, coordination,
angles, conjugation, torsion, hydrogen bonds and self-consistent QEq or
[ACKS2 charges](acks2.md), including neutral fragment dissociation.
[QTPIE and relative-potential QEq](overlap-charges.md) add Gaussian
overlaps, uniform relative fields and complete conservative energy derivatives.
[Streitz-Mintmire and Slater charge models](streitz.md) add ionic
Slater-density electrostatics and composition with fitted EAM potentials.
Native [CTIP](ctip.md) adds shielded ionic electrostatics, smooth
second-derivative cutoffs and self-consistent soft charge-bound penalties.
Permanent body dipoles support truncated and [periodic Ewald](dipole-ewald.md)
forces, torques and pressure work, including mixed charge-dipole interactions.
These models run within MatterWeave, with no LAMMPS runtime dependency.
[Slab electrostatics](slab-electrostatics.md) add open-z Ewald/PPPM,
vacuum extension, xy tilt, neutral/charged corrections and conservative
normal pressure work, with exact checkpoint and protocol continuation.
Native [FFT dipolar electrostatics](polar-mesh.md) add mixed
charge/dipole mesh forces, body torques, full periodic cell work and
neutral dipolar slabs, including xy pressure control and exact restart.
[Long-range charge equilibration](longrange-qeq.md) minimizes the same
Ewald/PPPM energy that supplies forces and pressure, including charge slabs,
backgrounds, molecular exclusions and selected active/fixed groups.
[Charged dipolar slabs](charged-dipole-slabs.md) retain intrinsic
second density moments, translation invariance and conservative torques.
[Individual pressure controls](axis-controls.md) add per-axis targets,
ramps, damping and reference-cell work, including open inactive directions.
[Orientation minimization](orientation-minimization.md) relaxes centers
and body quaternions together. Native [PDB/XYZ import](coordinate-formats.md)
adds explicit mappings, model/frame selection and written connectivity.
Pressure control supports [selected and coupled box lengths](axis-pressure.md),
including partly periodic point, sphere and ellipsoid simulations.
[Analytic planar walls](planar-walls.md) provide LJ, harmonic, Morse
and integrated colloid confinement with explicit force/work conventions.
[Tabulated walls](tabulated-walls.md) accept custom energy/force
tables, with conservative cubic interpolation and embedded restart data.
[Expression and outside-only walls](expression-walls.md) support
custom formulas with analytic derivatives and harmonic exterior restraints.
[Geometric region walls](region-walls.md) provide spherical cavities,
cylinders, blocks and arbitrary planes with native analytic or user wall laws.
[Cones, tilted prisms and ellipsoids](region-shapes.md) add exact
closest-point geometry, cap/apex contacts and complete force/work derivatives.
[Open containers](open-regions.md) remove selected faces, permit
passage and offer reference or additive bounded-face contact laws.
[Moving regions](moving-regions.md) add rigid translation, rotation,
step-driven expressions and an explicit actuator-work derivative.
[Hard reflection](reflection.md) supports selected centers, all Cartesian
faces and multiple paired-wall crossings across scalar and array dynamics.
[Thermal scattering](thermal-walls.md) adds diffuse, Maxwell and CLL
velocity distributions, tangential conveyors and exact random continuation.
[Rotational contact resistance](granular-resistance.md) adds modular
sliding, rolling and twisting springs, friction and embedded contact memory.
[Material and adhesive contacts](material-contacts.md) derive Hertz/DMT
forces from elastic properties and support restitution-controlled damping.
[JKR adhesion](jkr-contacts.md) retains tensile bridges through geometric
separation, with native pull-off, contact memory and exact continuation.
[Multiple periodic images](periodic-images.md) support small repeating
cells and self-image pressure for the supported finite-cutoff pair models.
[EAM and ADP image environments](metal-images.md) retain complete
density and angular moments in primitive metal cells, with explicit excluded types.
[Separate funcfl alloy files](funcfl-alloy.md) mix on source-compatible
grids with signed cross-element charge products and embedded restart tables.
[Neural image environments](neural-images.md) retain distinct periodic
neighbors in radial/angular descriptors, atomic energies and cell work.
[Charge and dipole image sums](longrange-images.md) extend native Ewald,
PPPM and polar interactions to primitive cells, including self-image torque.
[Molecular image exclusions](image-exclusions.md) subtract one bare
intramolecular pair while retaining interactions with periodic copies.
[Implemented coverage, numerical conventions, validation, and remaining gaps](native-coverage.md)

Import existing point-particle LAMMPS data files, including charges, masses,
triclinic image flags and typed molecular topology, through the native reader.
[System import and unit conversion](system-import.md) and
[mesh electrostatics, convergence and timings](mesh-electrostatics.md)

Native CHARMM energy-switched LJ, Urey-Bradley angles, weighted 1-4 terms
and typed impropers support the imported 2004-atom solvated peptide case.
Batched molecular constraints accelerate the 1500-molecule water case while
preserving its completed state and diagnostic values exactly.
[CHARMM conventions](charmm.md) and [validation and timings](../benchmarks/results/constraints-and-charmm/README.md)

Use a [Langevin thermostat](reference.md#langevin-dynamics) to equilibrate
a system, heat or cool it on a schedule, or couple selected particles to a
solvent bath. Both single-node engines support these runs.

To equilibrate a fluid at a specified pressure and temperature, run
`matterweave --input examples/npt-liquid.json --temperature --pressure` with
the NumPy extra installed. The periodic box changes volume and each output row
includes the mass density. [NPT run file](run-files.md#constant-pressure-dynamics)
and [measurements against LAMMPS](lammps-comparison.md#isotropic-npt)

For a multicomponent fluid, assign a type to each particle and set the
Lennard-Jones parameters for each species. Cross interactions can be specified
explicitly or generated with LAMMPS mixing rules.
[Two-species input](../examples/lj-mixture.json) | [Run file format](run-files.md#type-dependent-lennard-jones-interactions)

For molecular chains and rings, `special_bonds` scales nonbonded forces by
the number of connecting bonds. The folded-chain example excludes 1-2 and
1-3 interactions and applies half the LJ force between the end beads.
[Run file](../examples/weighted-chain.json) and [comparison with LAMMPS](lammps-comparison.md#special-bond-weights)

To relax a strained structure before dynamics, add a `minimize` block to the
run file. MatterWeave reports the final potential energy, force norm, and
stopping reason. [Relax a molecular chain](../examples/relax-chain.json) and
[compare the minimized geometry with LAMMPS](lammps-comparison.md#energy-minimization)

## Installation choices

The reference engine uses the Python standard library. NumPy, MPI and the
separate browser workbench are optional; LAMMPS is needed only to reproduce external
comparisons. No simulation command installs packages automatically.
[Minimal, optional and offline installation](installation.md)

Use [fixed-volume NVT](../examples/nvt-liquid.json) with Nose-Hoover chains, or
run [a complete liquid protocol](../examples/liquid-protocol.json) through
minimization, heating, NPT equilibration and NVE production. Protocol checkpoints
retain the current stage and its ramp progress.
[Run-file instructions](run-files.md#staged-simulation-protocols)

## Run your own simulation

Install from this repository into an active Python environment. The installed
`matterweave` command reads a JSON run file and writes energies to standard
output. For a periodic system, it can also record a LAMMPS custom trajectory.

```sh
python3 -m pip install '.[arrays]'
matterweave --input examples/periodic-pair.json --backend numpy \
  --dump pair.lammpstrj --dump-every 10 --checkpoint pair.npz > energies.csv
matterweave --resume pair.npz --steps 100 --dump continuation.lammpstrj \
  --dump-every 10 > continuation.csv
```

For a charged molecule with typed bonds/angles, OPLS torsions, Ewald,
nonbonded exclusions and fixed-distance constraints, run
`matterweave --input examples/native-charged-chain.json --temperature --pressure`.
This is an illustrative reduced-unit model; supply a suitable parameter set
for the physical system being studied.

Use `python3 -m pip install .` and the default Python backend for a
standard-library installation. [Run file fields, particle numbering, and how
to replay a trajectory in LAMMPS](run-files.md)

Add `--pressure` to record scalar pressure and all six pressure tensor
components for a periodic system. Python, NumPy, and MPI support the
measurement. [Pressure and stress conventions](reference.md#pressure-and-stress)

## Run a bundled example

From the root of this repository, run the eight-particle chain for one step:

```sh
python3 -m matterweave chain --steps 1
```

```csv
step,potential,kinetic,total
0,-6.97513192054,3.52277244833,-3.45235947222
1,-6.97424850258,3.52188724815,-3.45236125442
```

Row 0 describes the initial configuration. Row 1 describes the system after one
timestep. Each energy is summed over the whole system in reduced units.
To record a longer run of the periodic 64-particle fluid:

```sh
python3 -m matterweave fluid --dt 0.002 --steps 100 > fluid.csv
```

Both examples start with seeded velocities. The default timestep is 0.002 and
the default run length is 20 steps. For use from other project directories,
install from the repository root into your active Python environment with
`python3 -m pip install .`.

For a chain that resists bending, run the periodic eight-bead zigzag.

```sh
python3 -m matterweave bent-chain --steps 100
```

Its seven springs hold neighboring beads together, and six angle terms pull
the initial 120-degree bends toward 110 degrees. Add `--backend numpy` to
use the array engine, or specify your own triplets with
[`HarmonicAngles`](reference.md#harmonic-bond-angles).

To simulate four beads twisting about their middle bond, run

```sh
python3 -m matterweave torsion --steps 100
```

The example has three preferred twists per revolution. Both single-node
backends support it. [Specify Fourier dihedrals](reference.md#proper-dihedrals)
or [reproduce the rotation and LAMMPS benchmarks](torsion-benchmark.md).

## Run a larger periodic fluid

Install the optional NumPy backend and run a 48 by 48 by 48 lattice (110,592
particles) on one machine with four CPU workers:

```sh
python3 -m pip install '.[arrays]'
python3 -m matterweave fluid --backend numpy --side 48 --workers 4 --steps 10
```

The side length sets the number of sites per axis at fixed initial density.
The command streams total energies as CSV. For periodic and final saves during longer runs,
add `--checkpoint fluid.npz --checkpoint-every 50`. [Large-system runs and measurements](large-systems.md)

For distributed-memory periodic fluids, install the MPI extra and launch
one process per slab. MPI checkpoints can resume with a different rank count
on a shared filesystem. [MPI setup, restart, and scaling measurements](mpi.md)

## Comparison with LAMMPS

Across nine 100-step runs of two periodic fluids and a bonded-chain system,
all 99 sampled frames agreed within the benchmark tolerance of 1e-8 in
reduced units. The largest force-component difference was 1.70e-12, and the
largest total-energy difference per particle was 3.46e-14.

LAMMPS ran 11.8 to 13.9 times faster across six single-core timing cases on
an Intel Core i9-12900K. For the 110,592-particle fluid, MatterWeave ran at
6.69 steps/s and LAMMPS at 89.50 steps/s. MatterWeave computed frame energies
every step, while LAMMPS reported energies less frequently.
[Results by system, raw measurements, and reproduction instructions](lammps-comparison.md)

For the binary fluid, all three mixing rules and an explicit cross interaction
gave a maximum force-component difference of 4.93e-12 from LAMMPS. On 4,096 particles with
explicit cross coefficients, median single-core throughput was 94.1 steps/s
for MatterWeave and 1,423 steps/s for LAMMPS.
[Binary-fluid accuracy, timings, and reproduction command](lammps-comparison.md#binary-lennard-jones-fluid)

## MPI agreement and energy conservation

For a 512-particle fluid, trajectories on 1, 2, and 4 MPI ranks agreed with
NumPy to within 1.05e-12 per force component. Checks also covered interacting
pairs crossing slab and periodic boundaries and a restart from 2 to 4 ranks.
[MPI results](mpi.md#trajectory-agreement-across-rank-counts)

Over 20 reduced time units in NumPy, halving the timestep from 0.002 to 0.001
reduced the peak total-energy change per particle from 1.45e-4 to 6.80e-5.
[Energy conservation results](large-systems.md#energy-conservation-over-20-reduced-time-units)

## Working with the engine

Native [spline MEAM](spline-meam.md) supports single/multicomponent
parameter files, angular density forces, minimization and exact restart.

Native [rotating spheres and granular contacts](sphere-contacts.md)
support Hooke/Hertz forces, damping, friction, shear history, sphere system
import, spin output and exact damped restart.
Full-body sphere NVT and Langevin baths add rotational equilibration,
temperature ramps and exact continuation of thermostatted contact memory.
Sphere NPT also supports all four pressure modes, with fixed radii,
full-body thermostatting and exact restart of frictional contact histories.
[Planar walls and uniform fields](walls-fields.md) add confinement,
gravity, conveyor shear and selected force loading.

Native [Class II molecular force fields](class2.md) support 9-6 LJ,
anharmonic bonds/angles, every base class2 bonded cross term, charge coupling
and complete LAMMPS coefficient-section import.

Native [ellipsoids and Gay-Berne fluids](ellipsoids.md) support analytic
forces/torques, reversible rigid-rotor integration, NVE/NVT/NPT, shape and
force-field import, orientation output and exact restart. Ellipsoid pressure
control includes independent lengths, tilts and applied stress, with full
translation/rotation thermostats and conservative shear work.
Fixed-cell Langevin dynamics also support rotational drag, thermal noise,
particle selection, temperature ramps and exact restart.
Native [dipolar rigid particles](dipoles.md) add charge-dipole and
dipole-dipole interactions, uniform-field torques, full noncentral virials
and exact continuation with the existing body integrators.

Native [ADP metals and alloys](angular-metals.md) support extended
setfl files, angular forces and exact restart.
[Independent-axis NPT](anisotropic-pressure.md) supports separate
orthorhombic length dynamics, thermostat chains and ramps.
[Six-component NPT](triclinic-pressure.md) also controls all three
cell tilts with symmetric shear integration and exact restart.
[Nonhydrostatic stress control](stress-control.md) adds unequal normal
and nonzero shear loading, reference-cell work and optional reference resets.

Native [charge equilibration](charge-equilibration.md) supports point
and shielded models with consistent energy, forces and charge output.
It works with minimization, dynamics, staged runs and exact restart.

Optional force-shifted LJ and conservative Hermite tables support smoother
energy-conserving dynamics. Constant-target NVT/NPT can report extended energy.
MPI fluids now support unequal masses, mixtures and reusable neighbor lists.
[Numerical conventions, measurements, and reproduction commands](engine-validation.md)

- [Simulate a stretched bond](first-simulation.md) and check your results against the motion of two masses connected by a spring.
- [Write a potential](custom-potential.md) and check that its forces agree with the derivative of its energy.
- [Look up the public API and numerical conventions](reference.md), including particle identity, periodic distances, units, and the cutoff convention.

The reference backend runs serially with Python 3.10+ and the standard
library. The NumPy backend supports periodic dynamics on a shared-memory CPU. Practical system size depends on interaction range, density, trajectory
length, and available time and memory. Lennard-Jones interactions use an automatic choice of direct or cell-list
neighbor search. Both methods support open and periodic systems. Run the
physics tests from the repository root with `python3 -m unittest discover -s tests -v`.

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
