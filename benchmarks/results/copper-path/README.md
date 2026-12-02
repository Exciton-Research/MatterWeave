# Copper convergence and both temperature-volume paths

All 544 declared matched native/LAMMPS case pairs completed. The frozen
protocol comprises 240 conditional convergence pairs, 80 original-model
reverse-path/unstrained-pressure pairs, and two fresh 112-pair campaigns:
1372-atom universal-3 and 864-atom Mishin EAM1. No successful seed replaces
a failed case. The original 396-pair study remains in `../copper-confirmation/`.

Production adds 39.680 ns per implementation, including 4.096 ns of exact
replayed long2 prefixes. Together with the original study this is 940
trajectory records and 59.456 ns per implementation. There are 80 distinct
parent initializations across the two studies; conditional numerical
profiles reuse parents and do not increase independent replication.

The two paths use A=(300 K,V300), B=(600 K,V300), C=(600 K,V600), and
D=(300 K,V600). Their contributions are B-A and C-B, or D-A and C-D.
Both sum to C-A. The interaction is A-B+C-D. Eight parents define each
condition. A/B and C/D share their respective cold and warm parent groups;
both covariance blocks enter contrasts and joint delta-method fractions.
Intervals are approximate pointwise 95% Student intervals with seven
degrees of freedom, without calibrated or simultaneous coverage.

Native shear results are:

| Model / atoms | Original volume fraction | Reverse volume fraction | Interaction (GPa) |
| --- | --- | --- | --- |
| Universal-3 / 864 | 0.568 [0.561, 0.576] | 0.568 [0.563, 0.573] | -0.003 [-0.070, 0.065] |
| Universal-3 / 1372 | 0.571 [0.568, 0.575] | 0.566 [0.563, 0.569] | -0.038 [-0.078, 0.001] |
| Mishin EAM1 / 864 | 0.639 [0.635, 0.643] | 0.569 [0.566, 0.572] | -0.470 [-0.509, -0.432] |

Every scalar row and native final checkpoint is retained in `raw/`,
along with initial phases, source inputs, run metadata, and original
completion receipts. Lossless compression preserves original hashes after
decompression. `case-analysis/` retains every case's block, half-window,
and correlation diagnostics. `analysis.json` contains all components,
both engines, parent-level estimates, unstrained pressure tensors,
convergence profiles and negative results. `summary.json` opens all 544
native saved results in the separate desktop's Experiments tab.

`verification.json` records exact complete-cohort reanalysis, artifact
checks, original receipts, source gates and decoded movies. The original
publication artifact map is in `evidence.json`; this explanatory README
is not an original observation or part of that map. Eight short source
controls retain the declared 1e-8 absolute field bound and exact native
restart checks. Source agreement does not establish ensemble equivalence
or material accuracy.

The two movies show every saved frame of the original-model reverse
300-K/V600 positive-shear branch and unstrained 600-K/V300 pressure control.
Each contains 241 frames spanning 48 ps; 16 display frames/s gives 15.0625
movie seconds. No dynamics are interpolated. PNG posters show actual final
recorded frames; sidecars retain coordinate hashes, physical steps, volume
labels and rendering choices. Motion alone does not certify defects or
equilibration.

V300 and V600 are ensembles of model-specific, parent-specific reference
cells: volume is the cube of the mean lattice length, rather than mean(V).
Native NPT parents set common native/source branch cells and phases.
Unstrained cells can remain loaded; all reported stiffnesses are Cauchy
stress tangents at the specified state. The larger-cell and second-model
extensions measure shear and pressure, without a full tensor extension.
Finite strains, short windows, two potentials and one larger periodic
cell do not establish a thermodynamic limit or a unique physical partition.

See `docs/copper-path.md` and `paper/copper-path-protocol.json` for the
registered design and detailed interpretation. Reproduce with
`benchmarks/copper_path.py`, `benchmarks/copper_path_analysis.py`, and
`benchmarks/publish_copper_path.py`, using fresh output directories and
the recorded producing environment. Detailed observations and movies
belong to the checkout evidence, rather than the installed engine wheel.
