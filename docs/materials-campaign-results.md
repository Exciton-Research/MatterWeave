# Fresh material responses and sampling checks

This completed campaign contains **92 thermal trajectories**:
16 argon-scaled fluid, 16 silicon, 16 NaCl, 28 refined-water and 16 fresh
short-chain polymer runs. Four independent seed groups support each state;
temperatures and cutoff branches share preparations. Branches do not create
extra independent replicas. The [fixed methods](materials-campaign.md),
[collection protocol](../benchmarks/materials-campaign-protocol.json),
[analysis clarification](../benchmarks/materials-analysis-protocol.json) and
[references](../benchmarks/materials-campaign-references.json) preserve the
sampling and numerical conventions. Earlier observations remain in the
[preceding study](system-expansion-results.md).

All intervals below are pointwise 95% intervals over the four seed groups.
Size intervals use the conservative envelope of the originally declared
independent-group interval and the paired-seed sensitivity interval.
There are 22 declared practical comparisons:
18 within their margins,
0 beyond their margins, and
4 inconclusive. These counts are descriptive and
have no familywise error correction. Numerical source agreement, practical
sampling checks and experimental model accuracy are distinct questions.
The original salt mesh fails the fixed matched-source force tolerance;
the separate doubled-mesh controls meet the unchanged numerical
bounds. The original thermal salt trajectories were not rerun at the refined
mesh, and their density statistics remain unchanged.

## Argon-scaled fluid: a matched external equation of state

The Lennard-Jones model has an explicit linear force shift at 2.5 sigma,
epsilon/kB = 119.8 K, sigma = 3.405 A and density rho*=0.8. Its 89.85 and
119.8 K states correspond to reduced temperatures 0.75 and 1.00. The NIST
reference uses the same potential but 10000 particles and much longer runs.
The comparison margins are 0.08 for reduced pressure and 0.03 for reduced
potential energy. The report retains every size, state, reference standard
error and rounding allowance. These are model-equation-of-state comparisons,
rather than experimental validation of argon at arbitrary conditions.

In the 256-atom cell, the paired high-minus-low reduced pressure change is
1.2692 [1.2322, 1.3062], while the potential-energy change is
0.22969 [0.2255, 0.23387] epsilon.

![Argon-scaled pressure, energy, displacement and radial structure](../benchmarks/results/materials-campaign/argon.png)

## Silicon: zero-pressure thermal structure

The zero-temperature SW fit gives lattice constant
5.4309489 A, energy
-4.3366006 eV/atom and fitted bulk modulus
101.5339 GPa. NIST's displayed same-model
diamond values are 5.4309 A and -4.3366 eV/atom.

At the 295.65 K target, the 216-atom finite-window lattice mean is
**5.4372 [5.437, 5.4375] A**. Its simulation-minus-CODATA
relative difference is **0.11446 [0.11031, 0.11861]%**.
The measured kinetic temperature is
292.53 [289.01, 296.05] K. Experimental metrological
uncertainty is shown separately from seed uncertainty, finite-window effects
and classical-potential error. In particular, some finite-window temperature
intervals exclude their thermostat targets; the target labels are not a claim
of exact thermal equilibration. The 900 K records and tetrahedral-order
measurements remain in the complete report.

Over the target-temperature interval, the larger-cell lattice contrast is
0.011077 [0.010402, 0.011752] A and the tetrahedral-order
contrast is -0.010904 [-0.011775, -0.010034].
These finite-window responses use paired seed groups.

![Silicon thermal lattice and tetrahedral structure](../benchmarks/results/materials-campaign/silicon.png)

## NaCl: density of a disordered ionic liquid

The fixed high-temperature preparation disorders the initial rocksalt before
the NPT measurement. The subsequent density is predicted at 1 bar, rather
than fixed. With the stated Tosi-Fumi short-range law and PPPM, the largest
cell has densities **1.449 [1.4427, 1.4553]** and
**1.3463 [1.3118, 1.3808] g/cm3** at targets 1083 and
1300 K. The Janz reference correlation is
`rho = 2.1389 - 0.0005426*T` g/cm3 in its 1080-1300 K range.
The historical calibration-accuracy band is kept separate from the simulation
confidence intervals. The short-range 9 A cutoff and classical model remain
part of the physical comparison.

The larger-cell simulation-minus-reference density differences are
-6.5921 [-6.9989, -6.1853]% and
-6.086 [-8.4937, -3.6782]%. The corresponding
mean number-density Bragg orders are
0.0017773 [0.001344, 0.0022105] and
0.0016516 [0.0015113, 0.0017919]; small finite-system values
are interpreted with the unlike-ion radial structure and coordination.
The paired higher-minus-lower target density and unlike-coordination changes
are -0.10273 [-0.13912, -0.066333] g/cm3 and
-0.25401 [-0.31288, -0.19514] neighbors, respectively.

The independent pure-Coulomb crystal control gives
-8.92350512 eV per ion pair, versus
the analytic Madelung value
-8.92351440 eV. The absolute
residual is 9.281e-06 eV per pair. The full
ionic model's zero-temperature fitted lattice is
5.6203797 A. Its energy is an ionic potential
energy, not the energy of atomizing neutral NaCl.

![NaCl density, coordination, disorder and unlike-ion radial structure](../benchmarks/results/materials-campaign/salt.png)

## Water: refined electrostatics in thermal runs

The new 64- and 125-molecule thermal parents use alpha 0.6/A, order five
and meshes 32^3/40^3. Paired 125-molecule runs change the cutoff from 6 to
7.5 A; a 216-molecule 300 K state provides a size comparison at 7.5 A.
The 125-molecule long-minus-short cutoff hydrogen-bond differences are
**-0.0099467 [-0.029297, 0.0094041]** at 300 K and
**0.0032 [-0.012479, 0.018879]** at 350 K.

Across the ten water cutoff/size checks,
10 meet their declared practical bounds,
0 lie beyond them, and
0 remain inconclusive. The bounds are 0.05
directed hydrogen bonds per molecule and 0.20 O neighbors. Complete intervals
and decisions appear below. They test robustness over these cells and
cutoffs; shifted LJ, the omitted dispersion tail and constant polarization
term still prevent direct identification with every bulk SPC/E reference.
Oxygen displacement is reported without a fitted diffusion coefficient.
The 125-molecule, 6 A-cutoff temperature contrast is
-0.095927 [-0.11537, -0.076485] directed bonds per molecule and
0.15339 [0.11076, 0.19601] O neighbors.

![Refined water and paired cutoff comparisons](../benchmarks/results/materials-campaign/water.png)

## Polymer melts: fresh preparations and a longer fixed window

Random legal chain-tail exchanges and small positional jitter create new
starting paths. The construction is not assumed to sample equilibrium.
The fixed primary window is [500,1000) tau, with new seeds, instead of
continuing the earlier parents. The 512-bead gyration means are
**1.6703 [1.6451, 1.6955]** and
**1.6577 [1.6433, 1.6721] sigma^2** at reduced
temperatures 0.8 and 1.2.

Of the two large-cell window and two size checks,
2 meet the stated bounds,
0 are beyond them, and
2 remain inconclusive. Window and size margins
are 0.05 and 0.10 sigma^2. These statements use complete intervals, including
the size sensitivity to shared seeds, rather than zero inclusion alone.
The original 10-40 and 160-240 tau results are preserved as separate cohorts.
This is evidence for these eight-bead melts, not entangled long-chain dynamics.
The 512-bead temperature contrast in Rg^2 is
-0.012595 [-0.048851, 0.02366] sigma^2, with a mean bond-length contrast
0.0020154 [0.001864, 0.0021667] sigma.

![Fresh longer polymer sampling and window check](../benchmarks/results/materials-campaign/polymer.png)

## Numerical resolution and retained salt failures

The original salt source comparisons reach a maximum force difference of
0.0009653 eV/A, above the fixed 0.0005 eV/A bound. All four
original matched salt force checks fail that bound. Their energy comparisons,
independent native energy derivatives and NVE excursions remain within their
original limits. Native analytic forces differentiate the mesh energy;
LAMMPS additionally subtracts an approximate mesh self force, as documented
in the [mesh conventions](mesh-electrostatics.md).

The [separate fixed refinement](../benchmarks/materials-salt-refinement-protocol.json)
doubles meshes to 72^3/96^3 at the same two final states, with new short
matched NVE/NPT and conservation branches. Its maximum source force
difference is 2.315e-05 eV/A; the refined controls
meet the unchanged bounds. These are numerical controls with
zero new independent parents. They do not replace the failed original
settings or establish refined-mesh thermal densities. The physical density
gap and finite-window limits remain in the original cohort.

## Every declared practical comparison

| Family / comparison | Size or target | Observation | Difference, 95% interval | Margin | Outcome |
| --- | --- | --- | --- | --- | --- |
| argon: NIST-reference | side 3, T=89.85 | pressure_reduced | -0.049291 [-0.11283, 0.014244] | 0.08 | inconclusive |
| argon: NIST-reference | side 3, T=89.85 | energy_reduced | -0.0020574 [-0.014079, 0.0099639] | 0.03 | within_margin |
| argon: NIST-reference | side 3, T=119.8 | pressure_reduced | -0.045422 [-0.10514, 0.014297] | 0.08 | inconclusive |
| argon: NIST-reference | side 3, T=119.8 | energy_reduced | -0.0032245 [-0.015142, 0.0086935] | 0.03 | within_margin |
| argon: NIST-reference | side 4, T=89.85 | pressure_reduced | -0.010233 [-0.055423, 0.034958] | 0.08 | within_margin |
| argon: NIST-reference | side 4, T=89.85 | energy_reduced | -0.0004922 [-0.0075493, 0.0065649] | 0.03 | within_margin |
| argon: NIST-reference | side 4, T=119.8 | pressure_reduced | -0.01895 [-0.050351, 0.01245] | 0.08 | within_margin |
| argon: NIST-reference | side 4, T=119.8 | energy_reduced | -0.0028063 [-0.0070255, 0.001413] | 0.03 | within_margin |
| water: size-base-cutoff | T=300 | hbonds | 0.0082681 [-0.0061714, 0.022708] | 0.05 | within_margin |
| water: size-base-cutoff | T=300 | coordination | -0.042443 [-0.11321, 0.028327] | 0.2 | within_margin |
| water: size-base-cutoff | T=350 | hbonds | 0.00067479 [-0.017756, 0.019105] | 0.05 | within_margin |
| water: size-base-cutoff | T=350 | coordination | -0.039187 [-0.14009, 0.061713] | 0.2 | within_margin |
| water: cutoff | T=300 | hbonds | -0.0099467 [-0.029297, 0.0094041] | 0.05 | within_margin |
| water: cutoff | T=300 | coordination | 0.051147 [0.0018989, 0.10039] | 0.2 | within_margin |
| water: cutoff | T=350 | hbonds | 0.0032 [-0.012479, 0.018879] | 0.05 | within_margin |
| water: cutoff | T=350 | coordination | 0.00108 [-0.059153, 0.061313] | 0.2 | within_margin |
| water: size-long-cutoff | T=300 | hbonds | 0.0070306 [-0.015008, 0.02907] | 0.05 | within_margin |
| water: size-long-cutoff | T=300 | coordination | -0.027569 [-0.094916, 0.039777] | 0.2 | within_margin |
| polymer: window | side 8, T=0.8 | rg2 | 0.0032315 [-0.06359, 0.070053] | 0.05 | inconclusive |
| polymer: window | side 8, T=1.2 | rg2 | 6.4294e-05 [-0.010279, 0.010408] | 0.05 | within_margin |
| polymer: size | T=0.8 | rg2 | 0.0032732 [-0.14094, 0.14748] | 0.1 | inconclusive |
| polymer: size | T=1.2 | rg2 | -0.00089678 [-0.064032, 0.062238] | 0.1 | within_margin |

## Every primary-window diagnostic

| Family / particles / variant | Target temperature | Measured temperature, 95% interval | Main observation late minus early |
| --- | --- | --- | --- |
| argon / 108 / base | 89.85 | 90.055 [89.609, 90.501] | -0.029489 [-0.058795, -0.00018308] |
| argon / 108 / base | 119.8 | 120.06 [119.28, 120.84] | 0.019671 [-0.061644, 0.10099] |
| argon / 256 / base | 89.85 | 89.82 [89.275, 90.365] | -0.028009 [-0.07423, 0.018213] |
| argon / 256 / base | 119.8 | 119.83 [119.32, 120.35] | -0.038825 [-0.11029, 0.032635] |
| silicon / 64 / base | 295.65 | 301.64 [296.47, 306.81] | 5.6728e-05 [-0.00014992, 0.00026337] |
| silicon / 64 / base | 900 | 915.89 [899.35, 932.43] | 0.0008335 [-0.00057245, 0.0022395] |
| silicon / 216 / base | 295.65 | 292.53 [289.01, 296.05] | -0.00016917 [-0.00036333, 2.4985e-05] |
| silicon / 216 / base | 900 | 889.18 [883.17, 895.19] | 0.00055553 [-0.00045034, 0.0015614] |
| salt / 216 / base | 1083 | 1082.9 [1073.9, 1092] | -0.0062096 [-0.042788, 0.030369] |
| salt / 216 / base | 1300 | 1300.3 [1293.1, 1307.5] | 0.01669 [-0.0088128, 0.042192] |
| salt / 512 / base | 1083 | 1083.5 [1079.4, 1087.6] | 0.018177 [-0.011664, 0.048018] |
| salt / 512 / base | 1300 | 1296.7 [1289.7, 1303.7] | -0.0074678 [-0.052156, 0.03722] |
| water / 192 / base | 300 | 298.81 [296.69, 300.92] | -0.0019792 [-0.039559, 0.0356] |
| water / 192 / base | 350 | 351.09 [345.72, 356.46] | -0.00067708 [-0.028286, 0.026932] |
| water / 375 / base | 300 | 299.63 [299.49, 299.76] | 0.010973 [-0.01334, 0.035286] |
| water / 375 / longcut | 300 | 300.17 [298.71, 301.63] | -0.0031867 [-0.025884, 0.01951] |
| water / 375 / base | 350 | 350.3 [347.86, 352.74] | 0.00496 [-0.026284, 0.036204] |
| water / 375 / longcut | 350 | 350.21 [347.08, 353.33] | 0.0043733 [-0.039124, 0.047871] |
| water / 648 / larger | 300 | 300.02 [297.82, 302.22] | 0.0034954 [-0.0085766, 0.015567] |
| polymer / 64 / base | 0.8 | 0.79703 [0.79259, 0.80147] | -0.066643 [-0.24218, 0.10889] |
| polymer / 64 / base | 1.2 | 1.1991 [1.1972, 1.201] | 0.060714 [-0.0454, 0.16683] |
| polymer / 512 / base | 0.8 | 0.79989 [0.79775, 0.80204] | 0.0032315 [-0.06359, 0.070053] |
| polymer / 512 / base | 1.2 | 1.1997 [1.1953, 1.2041] | 6.4294e-05 [-0.010279, 0.010408] |

The complete JSON reports retain all other observations and contrasts.
Primary-window differences need not vanish in every state, and a narrow
interval does not establish exact ensemble sampling or model accuracy.

## Measured pressure in every NPT state

| Family / particles | Target temperature (K) | Target pressure (bar) | Measured pressure, 95% interval (bar) |
| --- | --- | --- | --- |
| silicon / 64 | 295.65 | 0 | -50.374 [-73.681, -27.068] |
| silicon / 64 | 900 | 0 | 74.615 [-29.744, 178.97] |
| silicon / 216 | 295.65 | 0 | -14.216 [-17.977, -10.454] |
| silicon / 216 | 900 | 0 | 45.534 [-24.106, 115.17] |
| salt / 216 | 1083 | 1 | 1.2718 [-51.275, 53.819] |
| salt / 216 | 1300 | 1 | 44.208 [-94.282, 182.7] |
| salt / 512 | 1083 | 1 | -10.328 [-72.058, 51.401] |
| salt / 512 | 1300 | 1 | 20.515 [-17.208, 58.238] |


Targets specify the imposed bath settings. Some finite-window pressure and
temperature intervals exclude those targets, including near-room-temperature
silicon pressure. These deviations remain part of the sampling limitations.

## Reproduce and inspect

- [Data selection and units](../benchmarks/results/materials-campaign/README.md).
- [Recorded WebGL movies and GIFs](media/materials-campaign/README.md).
- [Scientific report PDF](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-campaign.pdf),
  [source](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-campaign.tex), and
  [PDF verification](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-campaign-verification.json).

From a source checkout with NumPy and Matplotlib, regenerate all parent
statistics and figures using the published scalar and RDF traces:

```bash
python -m benchmarks.analyze_materials_campaign \
  --data benchmarks/results/materials-campaign \
  --out build/materials-campaign/reanalysis
```

The [methods guide](materials-campaign.md) supplies collection and model
conventions. The dataset retains raw scalar/RDF observations, all hot-stage
traces, source inputs and console output, numerical energy traces, selected
coordinate arrays, ten numerical-control checkpoints and source hashes.
All checkpoints and unselected coordinates also remain locally retained
and can be regenerated.
