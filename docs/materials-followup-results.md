# Sampling precision and refined salt thermal results

The completed fixed follow-up contains **96 native trajectories**: 80 fresh
preparations and 16 refined salt continuations. It also contains **32 LAMMPS
salt control trajectories from four separate source seed groups**. A continuation adds zero new native salt parents.
The preceding 92-trajectory campaign and all four original inconclusive
comparisons remain separate. [Methods](materials-followup.md),
[selected evidence](../benchmarks/results/materials-followup/README.md),
[article PDF](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-followup.pdf) and
[four recorded movies](media/materials-followup/README.md) give the full context.

Of the four targeted comparisons, 3 fall wholly within the unchanged practical bounds, 0 lie beyond a bound and 1 remain inconclusive. The refined 512-ion liquid has simulation-minus-reference density differences of -6.19 and -6.84 percent at 1083 and 1300 K. Independent fine-grid source calculations give corresponding differences of -6.53 and -6.5 percent. The native density-window checks are 0 within margin, 0 beyond margin and 4 inconclusive; source-grid checks are 4 within margin, 0 beyond margin and 0 inconclusive. The new endpoint numerical guards pass.

Intervals are pointwise 95% seed intervals: 16 groups for fresh argon/polymer,
four for silicon and salt. Shared seed branches do not multiply the independent
count. There is no familywise error correction or pooling with old cohorts.
Containing zero alone does not establish practical equivalence.

## Four targeted comparisons

| Comparison | Contrast and 95% interval | Fixed margin | Outcome |
| --- | --- | --- | --- |
| argon NIST-reference T=89.85 | -0.0693 [-0.080429, -0.058172] | +/-0.08 | inconclusive |
| argon NIST-reference T=119.8 | -0.062267 [-0.070295, -0.054238] | +/-0.08 | within margin |
| polymer window T=0.8 | 0.0039002 [-0.010323, 0.018123] | +/-0.05 | within margin |
| polymer size T=0.8 | -0.0058066 [-0.02327, 0.011657] | +/-0.1 | within margin |

Argon contrasts are reduced pressure minus the same-model NIST value at
10000 particles. Polymer contrasts are in sigma2: late minus early Rg2 in
the 512-bead window and 512 minus 64 beads. Size uncertainty envelopes both
independent-group and paired-seed assumptions. These are finite-cell and
finite-window comparisons, not proof of the thermodynamic limit.

![Fixed fresh precision comparisons](../benchmarks/results/materials-followup/precision.png)

## Thermal lattice and short-chain conformation

The 216-atom silicon lattice at target 295.65 K is **5.4371 [5.4369, 5.4374] A**, with simulation-minus-CODATA difference **0.1126 [0.10821, 0.11699]%**. Its measured temperature is 296.94 [295.48, 298.39] K and pressure 1.078 [-5.7987, 7.9548] bar.

The paired 900-minus-295.65 K lattice and tetrahedral-order changes are 0.011671 [0.011332, 0.01201] A and -0.010548 [-0.01068, -0.010416], respectively. The finite-interval volume expansion per kelvin is 1.0691e-05 [1.0383e-05, 1.0999e-05] /K; this is a secant over the two targets, not an instantaneous expansion coefficient.

The 512-bead, eight-bead-chain melt has Rg2 **1.6739 [1.6666, 1.6813] sigma2** and mean bond length 0.96343 [0.96341, 0.96345] sigma at T*=0.8. The two cell sizes contain eight and 64 chains. Neither these short chains nor two sizes establish entanglement physics or asymptotic chain scaling.

![Silicon thermal diagnostics](../benchmarks/results/materials-followup/silicon.png)

![Fresh polymer conformation and radial structure](../benchmarks/results/materials-followup/polymer.png)

## Molten salt: thermal refinement and independent source controls

| 512-ion state | Native fine continuation density (g/cm3) | Source fine density (g/cm3) | Native difference from Janz (%) | Source difference from Janz (%) |
| --- | --- | --- | --- | --- |
| 1083 K | 1.4552 [1.4438, 1.4666] | 1.45 [1.4411, 1.4588] | -6.1921 [-6.9245, -5.4597] | -6.528 [-7.0985, -5.9574] |
| 1300 K | 1.3355 [1.3141, 1.3569] | 1.3403 [1.3346, 1.3459] | -6.8352 [-8.3285, -5.342] | -6.5046 [-6.8997, -6.1095] |

In the 512-ion native continuations, mean number-density Bragg order is 0.0016445 [0.0015475, 0.0017415] and 0.0015966 [0.0013433, 0.0018499] at 1083 and 1300 K, respectively. Unlike coordination and partial RDFs accompany this disorder diagnostic.

The paired native 1300-minus-1083 K density change is -0.11967 [-0.13202, -0.10732] g/cm3; the unlike-coordination change is -0.28619 [-0.30459, -0.2678] neighbors. The independent fine-grid source cohort gives density change -0.10972 [-0.12168, -0.097762] g/cm3. Thermal response and absolute density agreement are separate physical comparisons.

The four native density-window checks are **0 within margin, 0 beyond margin and 4 inconclusive**. The four paired source-grid checks are **4 within margin, 0 beyond margin and 0 inconclusive**. A bounded source-grid response does not establish native thermal equilibration; the finite native continuation windows retain their own uncertainty.

Native salt means use [4,12) ps after the doubled-mesh restart, corresponding
to original parent ages [12,20) ps. Source means use [10,40) ps after their
own fresh hot preparations. Native and source seeds differ. Their difference
is an independent-group comparison with different preparations and windows,
not a paired trajectory difference or an isolated engine effect. The native
old-to-refined contrast changes age and mesh together. Only the separate,
paired source original/doubled-grid branches address the grid comparison.

The historical Janz correlation is rho=2.1389-0.0005426*T g/cm3 for
1080-1300 K. Its approximately 1% calibration-accuracy context is separate
from simulation seed intervals. No parameter is fitted to this correlation.
The measured kinetic temperatures, pressure intervals, unlike coordination,
Bragg order and partial RDFs accompany every density result.

The recorded pair law follows Shah et al., Table I and Eq. (1), including
negative tabulated D with the explicit +D/r8 term; C and D carry eV A6 and
eV A8. This campaign uses PPPM, while that paper uses damped shifted-force
Coulomb, so its simulation predictions are not matched references.
[Malescio et al. (1985)](https://doi.org/10.1080/00319108508081001) reported
atmospheric-density underprediction with an earlier Born-Mayer pair model.
Different conditions and parameters prevent a quantitative match. We do not
identify a microscopic cause here.

![Salt density, source grid contrasts and disorder](../benchmarks/results/materials-followup/salt-source.png)

## Complete declared comparisons

The four targeted comparisons above address the preceding inconclusive
results. The following table also retains the two fluid energy comparisons,
eight silicon bath diagnostics, four native salt window diagnostics and
four source grid diagnostics. Silicon temperature bounds are 1% of target;
pressure bounds are 100 bar. Salt density bounds are 0.02 g/cm3. These
secondary diagnostics are distinct from experimental accuracy tolerances.

| Comparison | Observable | Contrast and 95% interval | Margin | Outcome |
| --- | --- | --- | --- | --- |
| argon NIST-reference T=89.85 | pressure_reduced | -0.0693 [-0.08043, -0.05817] | 0.08 | inconclusive |
| argon NIST-reference T=89.85 | energy_reduced | -0.004677 [-0.00734, -0.002015] | 0.03 | within margin |
| argon NIST-reference T=119.8 | pressure_reduced | -0.06227 [-0.0703, -0.05424] | 0.08 | within margin |
| argon NIST-reference T=119.8 | energy_reduced | -0.004674 [-0.006543, -0.002805] | 0.03 | within margin |
| polymer window T=0.8 | rg2 | 0.0039 [-0.01032, 0.01812] | 0.05 | within margin |
| polymer size T=0.8 | rg2 | -0.005807 [-0.02327, 0.01166] | 0.1 | within margin |
| silicon temperature N=64 T=295.65 | temperature | 3.1 [0.2854, 5.915] | 2.9565 | inconclusive |
| silicon pressure-bar N=64 T=295.65 | pressure-bar | -1.86 [-19.34, 15.62] | 100 | within margin |
| silicon temperature N=64 T=900 | temperature | -0.6907 [-12.48, 11.1] | 9 | inconclusive |
| silicon pressure-bar N=64 T=900 | pressure-bar | 23.36 [0.6547, 46.07] | 100 | within margin |
| silicon temperature N=216 T=295.65 | temperature | 1.288 [-0.1685, 2.744] | 2.9565 | within margin |
| silicon pressure-bar N=216 T=295.65 | pressure-bar | 1.078 [-5.799, 7.955] | 100 | within margin |
| silicon temperature N=216 T=900 | temperature | -2.226 [-7.563, 3.11] | 9 | within margin |
| silicon pressure-bar N=216 T=900 | pressure-bar | 1.661 [-17.46, 20.78] | 100 | within margin |
| salt density-window N=216 T=1083 | density-window | 0.009061 [-0.03547, 0.05359] | 0.02 | inconclusive |
| salt density-window N=216 T=1300 | density-window | -0.0007215 [-0.03493, 0.03348] | 0.02 | inconclusive |
| salt density-window N=512 T=1083 | density-window | 0.0127 [-0.01327, 0.03867] | 0.02 | inconclusive |
| salt density-window N=512 T=1300 | density-window | 0.0008324 [-0.03051, 0.03217] | 0.02 | inconclusive |
| salt-source source-density-grid N=216 T=1083 | source-density-grid | -0.006424 [-0.01696, 0.004107] | 0.02 | within margin |
| salt-source source-density-grid N=216 T=1300 | source-density-grid | 0.00225 [-0.01229, 0.01679] | 0.02 | within margin |
| salt-source source-density-grid N=512 T=1083 | source-density-grid | -2.422e-05 [-0.01832, 0.01827] | 0.02 | within margin |
| salt-source source-density-grid N=512 T=1300 | source-density-grid | 0.005145 [-0.00643, 0.01672] | 0.02 | within margin |

## Numerical evidence and remaining scope

The original salt coarse-grid force failures remain failures. Separate
earlier doubled-grid short controls remain separate, and the new first-seed
endpoint guards test the final follow-up states. Numerical source agreement,
practical sampling bounds and experimental model accuracy answer different
questions. A numerical pass does not remove classical-potential error or
establish transferability to other compositions or phases.

All 96 native scalar/RDF traces, summaries and final checkpoints, sixteen
original salt restart checkpoints, four selected native coordinate histories,
all 32 source inputs/output/scalar/structure/RDF records and compressed source
coordinate histories are published. The figures show pointwise intervals;
their time-resolved ribbons are descriptive and are not simultaneous bands.
Unselected native coordinate histories remain local and can be regenerated.
The dataset verification's `passed` field means evidence identity and
complete-cohort analysis, not that every scientific comparison passes.
