# Physical systems studied with MatterWeave

For broad software coverage, the separate
[277-configuration campaign](system-campaign.md) checks short execution,
backend observations and exact checkpoint-state continuation. It covers many
more model configurations than the physical studies listed here, with its
own explicit limits.

MatterWeave can represent metals, simple fluids, covalent solids, ionic
liquids, molecular liquids and coarse-grained chains when an appropriate
explicit model is supplied. The table identifies systems with retained
scientific trajectories and analyses. The
[interaction catalog](native-coverage.md) covers a larger set of implemented
interactions; this table describes the material studies themselves.

| System and model | Studied conditions | Observations and evidence |
| --- | --- | --- |
| FCC copper, two identified EAM parameterizations | 300/600 K, multiple cells and registered sampling windows | Expansion, shear response, stress conventions and microscopic temperature/volume interactions; [precision results](copper-precision-results.md) and [material article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-elasticity.pdf) |
| FCC aluminium, Mendelev 2008 EAM | 256/500 atoms, 300/600 K at fixed volume | Thermal pressure and radial structure, source controls and static energy-volume fit; [additional-system results](system-expansion-results.md) |
| Argon-scaled, linearly force-shifted LJ fluid | 108/256 atoms, reduced density 0.8, targets 89.85/119.8 K | Pressure and energy versus the same-Hamiltonian NIST equation of state, radial structure and displacement; [original campaign](materials-campaign-results.md) and [fixed follow-up](materials-followup-results.md) |
| Diamond silicon, original Stillinger-Weber parameters | 64/216 atoms, zero pressure, targets 295.65/900 K | Lattice response, tetrahedral order, static energy-volume scan and room-temperature CODATA comparison; [original campaign](materials-campaign-results.md) and [fixed follow-up](materials-followup-results.md) |
| Pure molten NaCl, recorded Tosi-Fumi law plus PPPM | 216/512 ions, 1 bar, targets 1083/1300 K | Predicted density versus the Janz reference correlation, unlike-ion coordination, partial radial structure, disorder and analytic Madelung control; [original campaign](materials-campaign-results.md) and [fixed follow-up](materials-followup-results.md) |
| Rigid water with SPC/E parameters | 64/125 molecules at 300/350 K; 216 molecules at 300 K, fixed mass density 1 g/cm3 | Directed hydrogen bonds, O coordination, displacement and electrostatic/cutoff sensitivity; [original study](system-expansion-results.md) and [fresh refined-water runs](materials-campaign-results.md) |
| Eight-bead WCA/FENE polymer melts | 64/512 beads, reduced density 0.85, targets 0.8/1.2 | Bond geometry, chain gyration, initial-state sensitivity, [500,1000) and fresh [1000,2000) tau sampling and size/window intervals; [original campaign](materials-campaign-results.md) and [fixed follow-up](materials-followup-results.md) |

The separate [fixed precision and refined-salt follow-up](materials-followup-results.md)
adds 32 fresh 108-atom fluid runs over [50,250) ps, 32 fresh low-temperature
64/512-bead melt runs over [1000,2000) tau, sixteen fresh silicon runs over
[10,30) ps and sixteen doubled-mesh salt continuations over [4,12) ps after
restart. Four different source seed groups support 32 long salt controls
with both meshes and [10,40) ps primary windows. Fresh fluid/polymer states
have sixteen seed groups; silicon and salt have four. Continuations add
zero new independent native salt parents. The four targeted comparisons are
3 within the unchanged practical margins, 0 beyond and 1 inconclusive. The [article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-followup.pdf)
and [four current movies](media/materials-followup/README.md) retain the
experimental density/lattice comparisons and every declared diagnostic.

These are calculations for specified potentials, cells and windows. Read
the complete result intervals and declared decisions, including inconclusive
outcomes, in the linked study. Target temperatures and measured kinetic
temperatures are recorded separately. The preceding five-family study contains
92 thermal trajectories with four independent seed groups within each state;
temperature and cutoff branches share initial randomness and do not create
extra independent replicas.

The original salt mesh exceeds the study's fixed source-force tolerance.
Its failed comparisons and separate doubled-mesh follow-up are retained;
the follow-up does not replace the original thermal density results.

The [fluid free-energy studies](fluid-confirmation.md) additionally test
alchemical overlap, local excluded-volume structure, replica uncertainty
and sensitivity to particle count. Their free-energy and sampling conclusions
have their own state-point and correlation-analysis bounds.

## Using a study as a starting point

Select a model for the material and observable you want to investigate,
then supply coordinates, types, masses, charges, topology and coefficients
through [run files](run-files.md), [imports](system-import.md) or Python.
The [fixed fresh-material methods](materials-campaign.md) identify all
parameters and collection commands for argon, silicon, salt, water and
polymers. The [recorded movies](media/materials-campaign/README.md) show five
selected trajectories in the current browser renderer.

Agreement with matched LAMMPS inputs tests the numerical implementation.
Comparison with a physical reference assesses a model prediction under the
sampled conditions. Cutoff, timestep, cell-size and window studies address
specific numerical and sampling sensitivities. Each result has a defined
scope; a supported interaction does not assign a force field automatically.

For example, the pure-water and pure-NaCl studies do not test aqueous salt
solutions. SW silicon does not establish silicon chemistry, interfaces or
defect kinetics at arbitrary conditions. The eight-bead melts test a specified
coarse-grained model and finite windows; they do not identify a chemically
specific polymer or an entangled-chain limit. New mixtures, phases and
parameterizations need their own physical reference and sampling evidence.

The [backend matrix](support-matrix.md) helps choose a practical execution
path, and the [validation guide](validation.md) explains the separate
numerical, sampling and physical questions. The engine evolves classical
particle models with explicit interactions; it does not perform an
electronic-structure calculation.
