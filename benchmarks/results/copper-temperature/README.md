# FCC copper at 300 and 600 K

This collection retains all 16 NPT roots and 108 paired NVT branches in each implementation: 124 native trajectories and 124 matched LAMMPS trajectories. Four independent roots per size/temperature determine uncertainty. Branches and frames are not extra independent replicas.

The 108- and 256-atom cells use the identified Cu_u3.eam file. NPT lasts 16 ps with primary window [4,16); NVT lasts 12 ps with primary window [4,12). The timestep is 0.002 ps and scalar cadence is 0.02 ps. The retained records are genuine dynamical observations, not generated illustrations.

## Expansion

| Atoms | Engine | Log expansion (1e-6/K) | Approximate interval (1e-6/K) |
| --- | --- | --- | --- |
| 108 | native | 16.098 | [13.311,18.885] |
| 108 | lammps | 16.098 | [13.311,18.885] |
| 256 | native | 17.632 | [16.996,18.268] |
| 256 | lammps | 17.632 | [16.994,18.269] |

The matching NIST SRM736 interval value is 17.827 in these units, derived from its relative-length entries at both temperatures. These are finite-interval logarithmic coefficients, not differential endpoint values. Both native intervals include the certified point. The larger-cell point differs by about -1.09%; this is not a bound on all physical error.

NPT center-of-mass (COM) motion limits the canonical interpretation. Mean COM kinetic fractions at 300/600 K are 2.50/6.71% at 108 atoms and 3.04/1.04% at 256 atoms. The canonical Maxwell expectation with 3N velocity components is 1/N, or 0.93/0.39% for these sizes. Individual root fractions differ widely and remain nearly fixed across the primary blocks. Four roots and matching total temperature do not certify this velocity distribution or internal thermalization. All observations are retained without post hoc COM projection or temperature correction. The expansion comparison remains conditional on the sampled NPT protocol.

## Isothermal stiffness

Entries below are native mean plus/minus approximate pointwise 95% interval half width, in GPa, at strain magnitude 0.005. Complete source values, independent-temperature differences and all individual roots are in analysis.json. Secondary amplitude checks are single-parent sensitivity tests.

| Atoms | Target (K) | C11 | C12 | C44 | B |
| --- | --- | --- | --- | --- | --- |
| 108 | 300 | 152.98 +/- 0.51 | 116.12 +/- 0.26 | 69.18 +/- 0.26 | 128.49 +/- 0.29 |
| 108 | 600 | 139.87 +/- 1.63 | 108.95 +/- 0.91 | 62.29 +/- 0.26 | 119.34 +/- 1.17 |
| 256 | 300 | 153.09 +/- 0.64 | 116.15 +/- 0.34 | 69.15 +/- 0.27 | 128.50 +/- 0.42 |
| 256 | 600 | 138.98 +/- 0.41 | 107.78 +/- 0.49 | 61.85 +/- 0.24 | 118.23 +/- 0.40 |

These are finite-strain isothermal stress slopes at replica-selected native mean volumes. Source NVT branches use the same initial geometry. Ultrasonic experimental elasticity is adiabatic; no unverified 600-K elastic values are introduced. Cell size, sampling, strain, quantum-nuclear and thermodynamic-response differences remain. Static elasticity and vacancy energies were fitting targets for this potential family.

The native C44 change from 300 to 600 K is -7.30 GPa with approximate independent-group interval [-7.66,-6.94] at 256 atoms, and -6.89 [-7.26,-6.52] at 108 atoms. These are pointwise intervals. The 256-atom, 600-K late-minus-early shear shift is 0.47 [-0.01,0.94] GPa, larger in point value than the primary interval half width of 0.24 GPa. It does not certify stationarity at that precision. At 300 K, the native shear means are about 8% below the measured 75.4 GPa. Cubic linear-response thermoelasticity leaves C44 unchanged between adiabatic and isothermal conventions; that correction alone cannot explain the shear difference. The study guide cites the primary relation and retains the other limitations.

## Controls and isolated trajectory costs

All 16 deterministic 80-step source comparisons pass their preset tolerance. Six same-phase NVE pairs compare three timesteps over 2 ps. They check deterministic integration, not all thermostat biases. Six isolated timing pairs give three 2,000-step trials per size, each spanning 4 ps. Engine order alternates; both engines run one process/thread on the same pinned CPU after production workers finish.

| Atoms | Engine | Median steps/s | Observed range (steps/s) | Peak RSS range (MiB) |
| --- | --- | --- | --- | --- |
| 108 | native | 40.76 | 38.90-41.12 | 75.0-75.0 |
| 108 | lammps | 19260.77 | 11044.84-19341.99 | 13.4-13.5 |
| 256 | native | 8.85 | 8.85-8.94 | 75.0-75.0 |
| 256 | lammps | 7726.15 | 7252.26-7909.08 | 13.6-13.7 |

Native timing includes initial force setup and public-frame construction, and excludes model loading and file output. Source Loop timing excludes setup, requests energy and pressure every step and prints observations every ten steps. Process memory includes setup and runtime/interpreter costs. Collection receipt durations were measured under concurrent load and are not isolated throughput benchmarks. These small-system timings do not establish large-system or cross-host scaling.

The pinned CPU is not reserved, and unrelated host workloads remain uncontrolled. Source integration loops last 0.10-0.28 s; these short durations and the shared host limit precision of speed comparisons. Retain all trials and their observed ranges.

## Files and recordings

Complete native and source scalar observations are losslessly compressed under raw/. Original receipts, all final checkpoints and parent branch states are retained. The original large source screens/force dumps and unselected coordinate series remain in the ignored local build output; their hashes remain in the receipts. published.json identifies exactly which observation bytes and receipts are needed for reanalysis.

evidence.json hashes the published artifacts. verification.json checks all hashes, all trial receipts, exact scalar reanalysis, decoded movies and the final coordinate/checkpoint agreement. media-environment.json identifies rendering software and encoder bytes. Artifact integrity does not certify equilibration, interval coverage or material accuracy.

The two cu-108-T300-r0.mp4 and cu-108-T600-r0.mp4 movies each contain all 161 recorded NPT frames, with 16 ps physical duration and 13.417 display seconds at 12 fps. Their titles identify target temperature. JSON receipts retain source indices/steps, source hashes, camera and physical units. No dynamics is interpolated. Display radii and view autoscaling are presentation choices; quantitative dilation comes from measurements.

Open summary.json in the separate desktop. Numeric selectors expose lattice, volume and tensor components; bounds remain integration steps while time axes can show ps. The lattice column is V^(1/3)/s: it is the cubic NPT lattice parameter, or an equivalent cubic length for a strained NVT cell. NVT clocks restart after deformation. Derived stiffness uncertainty comes from the whole paired-root analysis, not pooled branch frames.

## Reproduce

See [the study guide](../../../docs/copper-temperature.md), [the working material article](../../../paper/copper-elasticity.pdf) and the protocol copied here. The collectors require committed programs/protocols and verified input digests. Pilot and interrupted reporting-preflight outputs are excluded. Use fresh output directories and the recorded numerical environment.
