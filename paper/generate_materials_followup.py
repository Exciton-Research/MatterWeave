#!/usr/bin/env python3
"""Generate an outcome-bound material article and complete results guide."""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FAMILIES=('argon','polymer','silicon','salt')


def load(path):return json.loads(path.read_text())


def stat(value,digits=5):
    return f'{value["mean"]:.{digits}g} [{value["low"]:.{digits}g}, {value["high"]:.{digits}g}]'


def label(row):
    name=row['family']+' '+row['comparison']
    if 'side' in row:name+=f' N={row["side"]**3*(1 if row["family"]=="polymer" else 4 if row["family"]=="argon" else 8)}'
    return name+f' T={row["target"]:g}'


def status(value):return value.replace('_',' ')


def outcome_counts(rows):
    counts=Counter(row['status'] for row in rows)
    return (f'{counts["within_margin"]} within margin, '
        f'{counts["beyond_margin"]} beyond margin and {counts["inconclusive"]} inconclusive')


def native_pressure(row):
    return {k:row['observations']['pressure'][k]*1.6021765e6 for k in ('mean','low','high')}


def generate(data):
    reports={f:load(data/(f+'.json')) for f in FAMILIES};source=load(data/'salt-source.json')
    decisions=load(data/'decisions.json');primary=decisions['primary'];counts=Counter(d['status'] for d in primary)
    controls=load(data/'controls/results.json');previous=ROOT/'benchmarks/results/materials-campaign'
    old_coarse=load(previous/'controls/salt.json');old_fine=load(previous/'controls/salt-refinement/results.json')
    salt=[r for r in reports['salt']['states'] if r['side']==4]
    si=next(r for r in reports['silicon']['states'] if r['side']==3 and r['target']==295.65)
    polymer=next(r for r in reports['polymer']['states'] if r['side']==8)
    source_large=[r for r in source['states'] if r['side']==4 and r['grid']=='doubled']
    si_response=next(r for r in reports['silicon']['temperature_response'] if r['side']==3)
    salt_response=next(r for r in reports['salt']['temperature_response'] if r['side']==4)
    source_response=next(r for r in source['temperature_response'] if r['side']==4 and r['grid']=='doubled')
    salt_windows=outcome_counts(reports['salt']['decisions'])
    source_grids=outcome_counts(source['decisions'])
    numerical='pass' if controls['passed'] else 'do not all pass'
    abstract=(f'Of the four targeted comparisons, {counts["within_margin"]} fall wholly within the unchanged practical bounds, '
        f'{counts["beyond_margin"]} lie beyond a bound and {counts["inconclusive"]} remain inconclusive. '
        f'The refined 512-ion liquid has simulation-minus-reference density differences of '
        f'{salt[0]["reference"]["relative_difference_percent"]["mean"]:.3g} and '
        f'{salt[1]["reference"]["relative_difference_percent"]["mean"]:.3g} percent at 1083 and 1300 K. '
        f'Independent fine-grid source calculations give corresponding differences of '
        f'{source_large[0]["reference"]["relative_difference_percent"]["mean"]:.3g} and '
        f'{source_large[1]["reference"]["relative_difference_percent"]["mean"]:.3g} percent. '
        f'The native density-window checks are {salt_windows}; source-grid checks are {source_grids}. '
        f'The new endpoint numerical guards {numerical}.')
    md=f'''# Sampling precision and refined salt thermal results

The completed fixed follow-up contains **96 native trajectories**: 80 fresh
preparations and 16 refined salt continuations. It also contains **32 LAMMPS
salt control trajectories from four separate source seed groups**. A continuation adds zero new native salt parents.
The preceding 92-trajectory campaign and all four original inconclusive
comparisons remain separate. [Methods](materials-followup.md),
[selected evidence](../benchmarks/results/materials-followup/README.md),
[article PDF](../paper/materials-followup.pdf) and
[four recorded movies](media/materials-followup/README.md) give the full context.

{abstract}

Intervals are pointwise 95% seed intervals: 16 groups for fresh argon/polymer,
four for silicon and salt. Shared seed branches do not multiply the independent
count. There is no familywise error correction or pooling with old cohorts.
Containing zero alone does not establish practical equivalence.

## Four targeted comparisons

| Comparison | Contrast and 95% interval | Fixed margin | Outcome |
| --- | --- | --- | --- |
'''
    for row in primary:md+=f'| {label(row)} | {stat(row["contrast"])} | +/-{row["margin"]:g} | {status(row["status"])} |\n'
    md+='''
Argon contrasts are reduced pressure minus the same-model NIST value at
10000 particles. Polymer contrasts are in sigma2: late minus early Rg2 in
the 512-bead window and 512 minus 64 beads. Size uncertainty envelopes both
independent-group and paired-seed assumptions. These are finite-cell and
finite-window comparisons, not proof of the thermodynamic limit.

![Fixed fresh precision comparisons](../benchmarks/results/materials-followup/precision.png)

## Thermal lattice and short-chain conformation

'''
    md+=f'The 216-atom silicon lattice at target 295.65 K is **{stat(si["observations"]["lattice_A"])} A**, '
    md+=f'with simulation-minus-CODATA difference **{stat(si["reference_relative_difference_percent"])}%**. '
    md+=f'Its measured temperature is {stat(si["observations"]["temperature"])} K and pressure {stat(native_pressure(si))} bar.\n\n'
    md+=f'The paired 900-minus-295.65 K lattice and tetrahedral-order changes are {stat(si_response["high_minus_low"]["lattice_A"])} A '
    md+=f'and {stat(si_response["high_minus_low"]["tetrahedral_order"])}, respectively. '
    md+=f'The finite-interval volume expansion per kelvin is {stat(si_response["secant_volume_expansion_per_K"])} /K; '
    md+='this is a secant over the two targets, not an instantaneous expansion coefficient.\n\n'
    md+=f'The 512-bead, eight-bead-chain melt has Rg2 **{stat(polymer["observations"]["rg2"])} sigma2** '
    md+=f'and mean bond length {stat(polymer["observations"]["bond_length"])} sigma at T*=0.8. '
    md+='The two cell sizes contain eight and 64 chains. Neither these short chains nor two sizes establish entanglement physics or asymptotic chain scaling.\n\n'
    md+='![Silicon thermal diagnostics](../benchmarks/results/materials-followup/silicon.png)\n\n'
    md+='![Fresh polymer conformation and radial structure](../benchmarks/results/materials-followup/polymer.png)\n\n'
    md+='## Molten salt: thermal refinement and independent source controls\n\n'
    md+='| 512-ion state | Native fine continuation density (g/cm3) | Source fine density (g/cm3) | Native difference from Janz (%) | Source difference from Janz (%) |\n| --- | --- | --- | --- | --- |\n'
    for n,s in zip(salt,source_large):
        md+=f'| {n["target"]:g} K | {stat(n["observations"]["density_g_cm3"])} | {stat(s["observations"]["density_g_cm3"])} | {stat(n["reference"]["relative_difference_percent"])} | {stat(s["reference"]["relative_difference_percent"])} |\n'
    md+='\nIn the 512-ion native continuations, mean number-density Bragg order is '
    md+=stat(salt[0]['observations']['crystal_order'])+' and '+stat(salt[1]['observations']['crystal_order'])
    md+=' at 1083 and 1300 K, respectively. Unlike coordination and partial RDFs accompany this disorder diagnostic.\n'
    md+=f'\nThe paired native 1300-minus-1083 K density change is {stat(salt_response["high_minus_low"]["density_g_cm3"])} g/cm3; '
    md+=f'the unlike-coordination change is {stat(salt_response["high_minus_low"]["unlike_coordination"])} neighbors. '
    md+=f'The independent fine-grid source cohort gives density change {stat(source_response["high_minus_low"]["density_g_cm3"])} g/cm3. '
    md+='Thermal response and absolute density agreement are separate physical comparisons.\n'
    md+=f'\nThe four native density-window checks are **{salt_windows}**. '
    md+=f'The four paired source-grid checks are **{source_grids}**. '
    md+='A bounded source-grid response does not establish native thermal equilibration; the finite native continuation windows retain their own uncertainty.\n'
    md+='''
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
'''
    for row in decisions['all']:
        md+=f'| {label(row)} | {row.get("observable",row["comparison"])} | {stat(row["contrast"],4)} | {row["margin"]:g} | {status(row["status"])} |\n'
    md+='''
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
'''
    (ROOT/'docs/materials-followup-results.md').write_text(md)
    tex=r'''\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,array,booktabs,graphicx,longtable,hyperref,placeins}
\setlength{\emergencystretch}{3em}
\title{Sampling precision and electrostatic resolution in\\
classical fluids, silicon and short-chain melts}
\author{}
\date{Working manuscript, December 2026}
\begin{document}\maketitle
\begin{abstract}
Density, lattice structure and chain conformation probe distinct limits of
classical material models. We ask which unresolved finite-system comparisons
narrow with fixed fresh sampling, and whether a molten-salt density
discrepancy changes with electrostatic resolution. We collect 80 fresh
argon-scaled fluid, silicon and eight-bead-melt trajectories, sixteen
refined-mesh NaCl thermal continuations and 32 LAMMPS salt control
trajectories from four separate source seed groups. Earlier evidence is preserved without pooling.
'''+abstract+r'''
Statistical precision, numerical agreement and physical model accuracy are
assessed separately, with every inconclusive or adverse outcome retained.
\end{abstract}

\section{Physical questions}
Pressure in a small dense fluid depends on both local forces and finite-cell
correlations. Polymer gyration additionally samples collective conformation,
which can relax more slowly than bond geometry. In a covalent crystal,
thermal motion and angular disorder change the equilibrium lattice. For an
ionic liquid at fixed external pressure, the volume is predicted rather than
imposed: density can therefore expose a physical error that local structure
or short numerical trajectories do not diagnose.

The preceding campaign left two 108-atom fluid pressure comparisons and two
low-temperature polymer shape comparisons inconclusive. Its original salt
mesh also failed a matched-source force guard, while a separate doubled-grid
short control passed the unchanged bound. Those short branches did not
measure a refined thermal density. Here we extend the physical evidence
with fixed fresh groups and full refined salt continuations. The previous
92-trajectory dataset and its four inconclusive comparisons remain intact.

\section{Models and fixed sampling}
\subsection{Simple fluid and short-chain melt}
The fluid uses a linearly force-shifted Lennard--Jones law,
\begin{equation}
 u_{\mathrm{LFS}}(r)=u(r)-u(r_c)-(r-r_c)u'(r_c),\quad
 u(r)=4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6],
\end{equation}
below $r_c=2.5\sigma$ and zero above it. The argon scale is
$\epsilon/k_B=119.8$ K, $\sigma=3.405$ \AA, mass 39.948 amu and
$\rho^*=0.8$~\cite{verlet}. The 108-atom cell has targets 89.85 and
119.8 K, 5 fs steps, 4 ps hot preparation at 239.6 K and NVT sampling
over $[50,250)$ ps. Sixteen fresh seed groups per state are compared with
NIST's same-Hamiltonian, 10000-particle equation of state~\cite{nist}.
This is a model comparison, not experimental validation of arbitrary argon
conditions. No thermodynamic-limit extrapolation is attempted.

The melt combines WCA repulsion and FENE bonds with the recorded
Kremer--Grest parameters~\cite{kg}. Each chain has eight beads. Cells of
64 and 512 beads contain eight and 64 chains at $\rho^*=0.85$ and
$T^*=0.8$. Legal chain-tail exchanges on an occupied cubic lattice and
independent small positional jitter provide fresh preparations; they are
not asserted to sample equilibrium. Sixteen fresh seed groups use
$\Delta t=0.005\tau$ and primary window $[1000,2000)\tau$.
The chain statistic is
$R_g^2=N_c^{-1}\sum_i|\mathbf r_i-\mathbf r_{\rm cm}|^2$, averaged over
unwrapped chains, with $N_c=8$ beads per chain. Short eight-bead chains do
not establish entanglement physics or asymptotic chain-length scaling.

\subsection{Silicon and molten sodium chloride}
The original Stillinger--Weber silicon parameters~\cite{sw} describe
64- and 216-atom diamond cells at targets 295.65 and 900 K, zero pressure,
1 fs steps and primary window $[10,30)$ ps. Four fresh groups per state
use thermostat/piston damping 0.1/0.5 ps and three-element chains. We
report measured temperature and pressure, lattice constant and four-neighbor
tetrahedral order
$q=1-(3/8)\sum_{j<k}(\cos\theta_{jk}+1/3)^2$.
The room-temperature comparison uses the CODATA lattice parameter in vacuum
at 295.65 K~\cite{codata}; metrological uncertainty is separate from
finite-cell sampling and classical model error.

The salt short-range law is
\begin{equation}
 u_{ij}^{\rm sr}(r)=A_{ij}\exp[(\sigma_{ij}-r)/\rho]
                 -C_{ij}/r^6+D_{ij}/r^8,\quad\rho=0.317\,\text{\AA}.
\end{equation}
We retain Shah et al.'s Table I and Eq. (1) conventions~\cite{shah},
including negative tabulated $D$ with the explicit positive sign before
$D/r^8$. Coefficients $C,D$ have units eV \AA$^6$, eV \AA$^8$.
The 9 \AA\ energy-shifted short-range cutoff, charges $\pm e$, 1 bar
target and all physical parameters are unchanged. Our long-range Coulomb
calculation uses PPPM; Shah et al. use damped shifted-force Coulomb, so
their predicted properties are not matched references.

Every original 216/512-ion, 1083/1300 K endpoint is continued for 12 ps
with doubled $72^3/96^3$ meshes at $\alpha=0.6$ \AA$^{-1}$, order five
and 2 fs steps. Positions, velocities and cells are preserved; thermostat
and piston chains are reset without rescaling velocities. The primary
$[4,12)$ ps window after restart is original parent age $[12,20)$ ps.
Sixteen continuations add zero new independent native salt parents.

Independent LAMMPS calculations use four fresh source groups, both cell
sizes and temperatures, and both original and doubled meshes: 32 trajectories.
Each branch has 2 ps NVT at 2500 K, a post-hot Bragg-order guard below 0.1,
one center-of-mass velocity removal and rescaling to target, followed by
40 ps NPT with primary window $[10,40)$ ps. Scalar cadence is 0.1 ps;
30 primary coordinate frames at 1 ps cadence support coordination, order
and partial RDFs. Every step enforces cell faces above twice the 9 \AA\
cutoff. Native and source seed groups and preparation histories differ.

\subsection{Statistical and numerical analysis}
The seed group is the independent unit within each state. Fresh fluid/melt
intervals use $t_{15}=2.1314495456$; four-group silicon/salt intervals use
$t_3=3.1824463053$. No frame is treated as an independent replica.
Temperature and equal-half-window contrasts are paired by seed. Size
intervals envelope independent-group and paired-seed intervals; this
retains uncertainty under both dependence assumptions. Source grid contrasts
are paired across shared source seed groups. Native minus source uses
independent groups and different preparations/windows, so it is not a pure
engine-effect estimate. Native old-to-refined differences change age and
mesh together and are descriptive.

The four targeted comparisons retain the preceding practical bounds:
fluid reduced pressure $\pm0.08$, melt window $\Delta R_g^2=\pm0.05\sigma^2$
and melt size $\pm0.10\sigma^2$. Fluid energy bounds remain
$\pm0.03\epsilon$. NIST standard errors and rounding are retained.
Secondary silicon bath bounds are 1\% of temperature target and 100 bar;
salt window and source grid density bounds are 0.02 g/cm$^3$.
An interval must lie wholly inside both bounds to count as within margin.
An interval wholly outside one bound is beyond margin; all others are
inconclusive. Merely containing zero is not equivalence. There is no
multiplicity correction and no simultaneous-coverage claim. No optional
stopping, pooling with old groups, parent selection or outcome-based window
extension is used.

At seven first-seed, lower-temperature final states we repeat the original
matched-source force/energy checks, three independent energy derivatives
and NVE conservation at the production and half timestep. Silicon/salt
also have short matched NPT branches. Original numerical tolerances and
analytic controls are retained; no model parameter is fitted to reference
density. Protocol and producer identities accompany the evidence.

\section{Results and physical interpretation}
\subsection{Fresh precision for the four unresolved comparisons}
'''
    tex+=abstract.split('The refined')[0]+'\n'
    tex+=r'\begin{center}\small\begin{tabular}{llll}\toprule Comparison & Contrast and 95\% interval & Margin & Outcome\\\midrule'+'\n'
    for row in primary:
        name=f'Fluid {row["target"]:g} K' if row['family']=='argon' else 'Melt '+row['comparison']
        tex+=f'{name} & {stat(row["contrast"],4)} & {row["margin"]:g} & {status(row["status"])}'+r'\\'+'\n'
    tex+=r'''\bottomrule\end{tabular}\end{center}
The fluid contrasts compare a finite 108-atom cell with a much larger
same-model reference. A resolved difference may coexist with a practical
pass; improving statistical precision alone cannot remove finite-size bias.
Likewise, the melt checks bound differences for two finite cells and a
fixed window rather than proving complete relaxation at all longer times.
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-followup/precision.pdf}
\caption{Fixed fresh precision follow-up. Fluid intervals include reference
standard error and rounding. Melt intervals are divided by their respective
unchanged practical margins. Shaded regions denote practical bounds;
bars are pointwise 95\% intervals.}\end{figure}\FloatBarrier
'''
    tex+=f'The 512-bead melt has $R_g^2={stat(polymer["observations"]["rg2"])}$ $\\sigma^2$ and mean bond length '
    tex+=f'{stat(polymer["observations"]["bond_length"])} $\\sigma$. '
    tex+='The complete radial and time-dependent shape measurements accompany these contrasts. Local bond geometry and collective shape remain distinct observables.\n'
    tex+=r'''\begin{figure}[htbp]\centering
\includegraphics[width=.96\linewidth]{../benchmarks/results/materials-followup/polymer.pdf}
\caption{Fresh eight-bead melts at $T^*=0.8$. Sixteen seed groups per cell.
Gray trace region is excluded from primary means. Ribbons are descriptive
pointwise intervals across seeds, not simultaneous confidence bands.}\end{figure}\FloatBarrier
\subsection{Silicon: thermal bath and lattice structure}
'''
    tex+=f'At target 295.65 K, the 216-atom lattice is {stat(si["observations"]["lattice_A"])}~\\AA. '
    tex+=f'Its simulation-minus-CODATA relative difference is {stat(si["reference_relative_difference_percent"])} percent. '
    tex+=f'The paired 900-minus-295.65 K lattice change is {stat(si_response["high_minus_low"]["lattice_A"])}~\\AA, '
    tex+=f'and tetrahedral-order change is {stat(si_response["high_minus_low"]["tetrahedral_order"])}. '
    tex+=f'The finite-interval volume expansion per kelvin is {stat(si_response["secant_volume_expansion_per_K"])}~K$^{{-1}}$. '
    tex+='This is a secant over two target temperatures, not an instantaneous expansion coefficient. The joint lattice/order observations connect thermal dilation to local angular structure within the specified classical model. '
    tex+='The comparison is a finite-temperature classical prediction, rather than the zero-temperature energy-minimum lattice. The measured bath variables for all states are:\n'
    tex+=r'\begin{center}\small\begin{tabular}{llll}\toprule Atoms & Target (K) & Measured temperature (K) & Measured pressure (bar)\\\midrule'+'\n'
    for row in reports['silicon']['states']:
        tex+=f'{row["particles"]} & {row["target"]:g} & {stat(row["observations"]["temperature"],4)} & {stat(native_pressure(row),4)}'+r'\\'+'\n'
    tex+=r'''\bottomrule\end{tabular}\end{center}
Intervals for target agreement are reported with their fixed practical
bounds in the complete diagnostic table. The target label alone does not
establish the observed thermodynamic state.
\begin{figure}[htbp]\centering
\includegraphics[width=.96\linewidth]{../benchmarks/results/materials-followup/silicon.pdf}
\caption{Silicon lattice, tetrahedral order, measured kinetic temperature
and radial structure. Four fresh groups per state. The experimental lattice
marker has metrological uncertainty much smaller than the display scale;
it does not represent uncertainty in the classical potential.}\end{figure}\FloatBarrier
\subsection{Molten NaCl: density, spatial resolution and disorder}
'''
    tex+='The largest refined native cell has densities '+stat(salt[0]['observations']['density_g_cm3'])+' and '+stat(salt[1]['observations']['density_g_cm3'])+r' g/cm$^3$ at targets 1083 and 1300 K. '
    tex+='Corresponding independent doubled-grid source densities are '+stat(source_large[0]['observations']['density_g_cm3'])+' and '+stat(source_large[1]['observations']['density_g_cm3'])+r' g/cm$^3$. '
    tex+=f'The paired native higher-minus-lower-temperature density change is {stat(salt_response["high_minus_low"]["density_g_cm3"])} g/cm$^3$, '
    tex+=f'with unlike-coordination change {stat(salt_response["high_minus_low"]["unlike_coordination"])} neighbors. '
    tex+=f'The independent fine-grid source cohort gives density change {stat(source_response["high_minus_low"]["density_g_cm3"])} g/cm$^3$. '
    tex+='Thermal density response and absolute density agreement are separate physical comparisons. '
    tex+=r'''The historical Janz correlation is
$\rho=2.1389-0.0005426T$ g/cm$^3$ over 1080--1300 K~\cite{janz}.
Its approximately 1\% calibration-accuracy context remains separate from
simulation seed uncertainty. No parameter is fitted to this correlation.
\begin{center}\small\begin{tabular}{llll}\toprule
Ions & Target (K) & Native minus reference (\%) & Source fine minus reference (\%)\\\midrule
'''
    for n,s in zip(salt,source_large):
        tex+=f'512 & {n["target"]:g} & {stat(n["reference"]["relative_difference_percent"],4)} & {stat(s["reference"]["relative_difference_percent"],4)}'+r'\\'+'\n'
    tex+=r'''\bottomrule\end{tabular}\end{center}
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-followup/salt-source.pdf}
\caption{Density predictions and source grid contrasts for molten salt.
Native and source observations use different preparations and finite
windows. Gray density band is the reference's approximate 1\% calibration
context, not a simulated confidence interval. Only the source grid panel
pairs original and doubled grids at otherwise common source protocols.
Bragg order and unlike-ion RDFs assess retained liquid structure.}
\end{figure}\FloatBarrier
The density comparison must be read together with measured temperature,
pressure, unlike coordination and disorder. A low finite-cell Bragg order
is a structural diagnostic, not proof of phase coexistence or a melting point.
The full temperature and pressure observations are given below. Density
window and grid decisions remain separate from the experimental comparison.
'''
    tex+=f'The four native density-window checks are {salt_windows}. '
    tex+=f'The four paired source-grid checks are {source_grids}. '
    tex+='A bounded source-grid response does not establish native thermal equilibration; the finite native continuation windows retain their own uncertainty.\n'
    tex+=r'''
An earlier Born--Mayer pair theory predicts 1.3 kbar at 1148 K and
experimental NaCl density, versus experimental zero~\cite{malescio}.
Its atmospheric-density underprediction provides qualitative context only;
conditions and parameters differ. Our comparison does not isolate polarization
or establish a microscopic cause. Finite cells, windows, cutoff conventions
and model choices remain separate possible contributors.

\section{Complete diagnostics and numerical controls}
'''
    tex+=r'\small\begin{longtable}{lllll}\toprule Comparison & State & Contrast and 95\% interval & Margin & Outcome\\\midrule\endhead'+'\n'
    for row in decisions['all']:
        name=dict(argon='Fluid',polymer='Melt',silicon='Si',salt='NaCl',**{'salt-source':'Source'})[row['family']]
        kind=row['observable'] if row.get('observable') else row['comparison']
        kind=kind.replace('pressure_reduced','P*').replace('energy_reduced','U*').replace('source-density-grid','grid').replace('density-window','window').replace('pressure-bar','P bar')
        state=f'T={row["target"]:g}'+(f' s{row["side"]}' if 'side' in row else '')
        tex+=f'{name} {kind if row["family"]!="polymer" else row["comparison"]} & {state} & {stat(row["contrast"],4)} & {row["margin"]:g} & {status(row["status"])}'+r'\\'+'\n'
    tex+=r'\bottomrule\end{longtable}\normalsize'+'\n'
    tex+=r'\small\begin{longtable}{llll}\toprule Salt cohort & Target / ions & Measured temperature (K) & Measured pressure (bar)\\\midrule\endhead'+'\n'
    for row in reports['salt']['states']:
        tex+=f'Native fine & {row["target"]:g} / {row["particles"]} & {stat(row["observations"]["temperature"],4)} & {stat(native_pressure(row),4)}'+r'\\'+'\n'
    for row in source['states']:
        tex+=f'Source {row["grid"]} & {row["target"]:g} / {row["particles"]} & {stat(row["observations"]["temperature"],4)} & {stat(row["observations"]["pressure_bar"],4)}'+r'\\'+'\n'
    tex+=r'\bottomrule\end{longtable}\normalsize'+'\n'
    tex+=r'\small\begin{longtable}{llll}\toprule Salt cohort & Target / ions & Unlike coordination & Number-density Bragg order\\\midrule\endhead'+'\n'
    for row in reports['salt']['states']+source['states']:
        obs=row.get('structure',row['observations'])
        cohort='Source '+row['grid'] if 'grid' in row else 'Native fine'
        tex+=f'{cohort} & {row["target"]:g} / {row["particles"]} & {stat(obs["unlike_coordination"],4)} & {stat(obs["crystal_order"],4)}'+r'\\'+'\n'
    tex+=r'\bottomrule\end{longtable}\normalsize'+'\n'
    tex+=r'\begin{center}\small\begin{tabular}{llll}\toprule Endpoint & Maximum source force residual & Limit & Guard\\\midrule'+'\n'
    for row in controls['parents']:
        maximum=max(r['max_force'] for r in row['matched']);limit=row['matched'][0]['force_limit']
        tex+=f'{row["family"]}, N={row["side"]**3*(1 if row["family"]=="polymer" else 4 if row["family"]=="argon" else 8)} & {maximum:.4g} & {limit:.4g} & '+('pass' if all(r['passed'] for r in row['matched']) else 'FAIL')+r'\\'+'\n'
    tex+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    tex+=r'Force units are eV/\AA\ for physical models and $\epsilon/\sigma$ for polymer. '
    tex+=f'The new endpoint numerical guards {numerical}; energy residuals, energy derivatives and both NVE timestep traces remain in the numerical dataset. '
    tex+=f'The original coarse salt force failures remain failures, with maximum residual {max(r["max_force"] for r in old_coarse["matched"]):.4g} eV/\\AA. '
    tex+=f'The preceding separate doubled-grid short controls had maximum {max(r["max_force"] for r in old_fine["matched"]):.4g} eV/\\AA. '
    tex+='Native forces differentiate the mesh energy. The source analytic-differentiation implementation also subtracts an approximate self force. Increasing the mesh resolves that numerical discrepancy without changing the physical potential or loosening a tolerance. The new thermal continuations are distinct from those earlier short controls.\n'
    tex+=r'''\section{Scope and conclusions}
This study tests specified finite models and observables. Fresh seed groups
and longer fixed windows address sampling uncertainty; doubled electrostatic
meshes address a numerical discretization error; reference lattice and
density comparisons address physical model predictions. These operations
answer different questions and their evidence is reported separately.
Every declared inconclusive or adverse comparison remains visible.
Two finite sizes do not establish thermodynamic-limit convergence, short
chains do not test entangled rheology, and two salt temperatures do not
define a phase diagram. No transport coefficient, latent heat, polarization
response or many-body decomposition is inferred from these trajectories.

\section*{Data availability and reproducibility}
All 96 native scalar/RDF records, summaries and final checkpoints, sixteen
original salt restart checkpoints, four selected native coordinate histories,
and all 32 source inputs, console outputs, scalar/structure/RDF records and
compressed source coordinate histories are retained under
\begin{quote}\small\path{benchmarks/results/materials-followup}\end{quote}
Unselected native coordinate histories remain locally retained and can be
regenerated from fixed inputs. Seven endpoint numerical-control selections
add no thermal parents. Data identities, all 310 native module hashes and
producer/protocol hashes support CSV reanalysis and checkpoint restoration.
The four recorded WebGL movies use actual coordinates with no interpolation;
polymer time is explicitly tau, and salt display time starts at the refined
restart. Movies and evidence-integrity checks are not experimental validation.

\begin{thebibliography}{9}
\bibitem{verlet} L. Verlet, Computer experiments on classical fluids. I.
Thermodynamical properties of Lennard-Jones molecules, Phys. Rev. 159, 98
(1967), DOI: 10.1103/PhysRev.159.98.
\bibitem{nist} NIST, LAMMPS MD equation of state, linear-force-shifted LJ
at $2.5\sigma$, table at $\rho^*=0.8$.
\href{https://www.nist.gov/mml/csd-mml/informatics/lammps-md-equation-state-pressure-vs-density-linear-force-shifted-potential}{Reference dataset}.
\bibitem{kg} K. Kremer and G. S. Grest, Dynamics of entangled linear polymer
melts, J. Chem. Phys. 92, 5057 (1990), DOI: 10.1063/1.458541.
\bibitem{sw} F. H. Stillinger and T. A. Weber, Computer simulation of local
order in condensed phases of silicon, Phys. Rev. B 31, 5262 (1985),
DOI: 10.1103/PhysRevB.31.5262.
\bibitem{codata} P. J. Mohr et al., CODATA recommended values of the
fundamental physical constants: 2022, Rev. Mod. Phys. 97, 025002 (2025),
DOI: 10.1103/RevModPhys.97.025002.
\bibitem{shah} T. Shah et al., First-principles molten salt phase diagrams
through thermodynamic integration (2023), arXiv:2306.02406, Table I and Eq. (1).
\bibitem{janz} G. J. Janz, Molten Salts Data as Reference Standards for
Density, Surface Tension, Viscosity, and Electrical Conductance:
KNO$_3$ and NaCl, J. Phys. Chem. Ref. Data 9, 791 (1980),
DOI: 10.1063/1.555634, Table 18.1.
\bibitem{malescio} G. P. Malescio, G. Pastore, P. Ballone and M. P. Tosi,
Evidence for Many-Body Interactions in the Structure of Molten Alkali
Chlorides, Phys. Chem. Liq. 15(1), 31--40 (1985),
DOI: 10.1080/00319108508081001.
\end{thebibliography}\end{document}
'''
    (ROOT/'paper/materials-followup.tex').write_text(tex)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'benchmarks/results/materials-followup')
    args=parser.parse_args();generate(args.data)


if __name__=='__main__':main()
