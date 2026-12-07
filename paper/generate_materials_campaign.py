#!/usr/bin/env python3
"""Generate the fresh-material scientific report from retained measurements."""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('argon', 'silicon', 'salt', 'water', 'polymer')


def load(path):
    return json.loads(path.read_text())


def stat(value, digits=5):
    return f"{value['mean']:.{digits}g} [{value['low']:.{digits}g}, {value['high']:.{digits}g}]"


def state(report, target, variant='base'):
    selected = [r for r in report['states'] if r['target'] == target and r['variant'] == variant]
    return max(selected, key=lambda r:r['particles'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'benchmarks/results/materials-campaign')
    args = parser.parse_args(); data = args.data
    reports = {f:load(data/(f+'.json')) for f in FAMILIES}
    controls = {f:load(data/'controls'/(f+'.json')) for f in FAMILIES}
    static = load(data/'controls/static.json')
    refined = load(data/'controls/salt-refinement/results.json')
    coarse_salt_force = max(r['max_force'] for r in controls['salt']['matched'])
    fine_salt_force = max(r['max_force'] for r in refined['matched'])
    refined_status = 'meet' if refined['passed'] else 'do not meet'
    protocol = load(data/'protocol.json'); refs = load(data/'reference.json')
    all_decisions = [(f, r) for f in FAMILIES for r in reports[f]['decisions']]
    statuses = Counter(r['status'] for _, r in all_decisions)
    argon_counts = Counter(r['status'] for r in reports['argon']['decisions'])
    water = reports['water']; polymer = reports['polymer']
    water_counts = Counter(r['status'] for r in water['decisions'])
    polymer_counts = Counter(r['status'] for r in polymer['decisions'])
    silicon = state(reports['silicon'], 295.65)
    silicon_reference = next(r for r in reports['silicon']['reference_comparisons'] if r['side'] == silicon['side'])
    salt = [state(reports['salt'], t) for t in protocol['salt']['temperatures']]
    polymer_states = [state(polymer, t) for t in protocol['polymer']['temperatures']]
    water_cutoff = [r for r in water['cutoff_response']]
    si_response = reports['silicon']['temperature_response'][-1]
    ar_response = reports['argon']['temperature_response'][-1]['high_minus_low']
    salt_response = reports['salt']['temperature_response'][-1]['high_minus_low']
    water_response = reports['water']['temperature_response'][-1]['high_minus_low']
    polymer_response = reports['polymer']['temperature_response'][-1]['high_minus_low']
    salt_reference = [r for r in reports['salt']['reference_comparisons'] if r['side'] == salt[-1]['side']]
    counts = {f:reports[f]['thermal_trajectories'] for f in FAMILIES}
    trajectory_count = sum(counts.values())
    markdown = f"""# Fresh material responses and sampling checks

This completed campaign contains **{trajectory_count} thermal trajectories**:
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
There are {len(all_decisions)} declared practical comparisons:
{statuses['within_margin']} within their margins,
{statuses['beyond_margin']} beyond their margins, and
{statuses['inconclusive']} inconclusive. These counts are descriptive and
have no familywise error correction. Numerical source agreement, practical
sampling checks and experimental model accuracy are distinct questions.
The original salt mesh fails the fixed matched-source force tolerance;
the separate doubled-mesh controls {refined_status} the unchanged numerical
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
{stat(ar_response['pressure_reduced'])}, while the potential-energy change is
{stat(ar_response['energy_reduced'])} epsilon.

![Argon-scaled pressure, energy, displacement and radial structure](../benchmarks/results/materials-campaign/argon.png)

## Silicon: zero-pressure thermal structure

The zero-temperature SW fit gives lattice constant
{static['silicon_eos']['lattice_A']:.7f} A, energy
{static['silicon_eos']['energy_per_particle']:.7f} eV/atom and fitted bulk modulus
{static['silicon_eos']['bulk_modulus_GPa']:.4f} GPa. NIST's displayed same-model
diamond values are 5.4309 A and -4.3366 eV/atom.

At the 295.65 K target, the 216-atom finite-window lattice mean is
**{stat(silicon['observations']['lattice_A'])} A**. Its simulation-minus-CODATA
relative difference is **{stat(silicon_reference['relative_difference_percent'])}%**.
The measured kinetic temperature is
{stat(silicon['observations']['temperature'])} K. Experimental metrological
uncertainty is shown separately from seed uncertainty, finite-window effects
and classical-potential error. In particular, some finite-window temperature
intervals exclude their thermostat targets; the target labels are not a claim
of exact thermal equilibration. The 900 K records and tetrahedral-order
measurements remain in the complete report.

Over the target-temperature interval, the larger-cell lattice contrast is
{stat(si_response['high_minus_low']['lattice_A'])} A and the tetrahedral-order
contrast is {stat(si_response['high_minus_low']['tetrahedral_order'])}.
These finite-window responses use paired seed groups.

![Silicon thermal lattice and tetrahedral structure](../benchmarks/results/materials-campaign/silicon.png)

## NaCl: density of a disordered ionic liquid

The fixed high-temperature preparation disorders the initial rocksalt before
the NPT measurement. The subsequent density is predicted at 1 bar, rather
than fixed. With the stated Tosi-Fumi short-range law and PPPM, the largest
cell has densities **{stat(salt[0]['observations']['density_g_cm3'])}** and
**{stat(salt[1]['observations']['density_g_cm3'])} g/cm3** at targets 1083 and
1300 K. The Janz reference correlation is
`rho = 2.1389 - 0.0005426*T` g/cm3 in its 1080-1300 K range.
The historical calibration-accuracy band is kept separate from the simulation
confidence intervals. The short-range 9 A cutoff and classical model remain
part of the physical comparison.

The larger-cell simulation-minus-reference density differences are
{stat(salt_reference[0]['relative_difference_percent'])}% and
{stat(salt_reference[1]['relative_difference_percent'])}%. The corresponding
mean number-density Bragg orders are
{stat(salt[0]['observations']['crystal_order'])} and
{stat(salt[1]['observations']['crystal_order'])}; small finite-system values
are interpreted with the unlike-ion radial structure and coordination.
The paired higher-minus-lower target density and unlike-coordination changes
are {stat(salt_response['density_g_cm3'])} g/cm3 and
{stat(salt_response['unlike_coordination'])} neighbors, respectively.

The independent pure-Coulomb crystal control gives
{static['madelung']['native_energy_per_ion_pair']:.8f} eV per ion pair, versus
the analytic Madelung value
{static['madelung']['analytic_energy_per_ion_pair']:.8f} eV. The absolute
residual is {static['madelung']['absolute_error']:.4g} eV per pair. The full
ionic model's zero-temperature fitted lattice is
{static['salt_eos']['lattice_A']:.7f} A. Its energy is an ionic potential
energy, not the energy of atomizing neutral NaCl.

![NaCl density, coordination, disorder and unlike-ion radial structure](../benchmarks/results/materials-campaign/salt.png)

## Water: refined electrostatics in thermal runs

The new 64- and 125-molecule thermal parents use alpha 0.6/A, order five
and meshes 32^3/40^3. Paired 125-molecule runs change the cutoff from 6 to
7.5 A; a 216-molecule 300 K state provides a size comparison at 7.5 A.
The 125-molecule long-minus-short cutoff hydrogen-bond differences are
**{stat(water_cutoff[0]['long_minus_short']['hbonds'])}** at 300 K and
**{stat(water_cutoff[1]['long_minus_short']['hbonds'])}** at 350 K.

Across the ten water cutoff/size checks,
{water_counts['within_margin']} meet their declared practical bounds,
{water_counts['beyond_margin']} lie beyond them, and
{water_counts['inconclusive']} remain inconclusive. The bounds are 0.05
directed hydrogen bonds per molecule and 0.20 O neighbors. Complete intervals
and decisions appear below. They test robustness over these cells and
cutoffs; shifted LJ, the omitted dispersion tail and constant polarization
term still prevent direct identification with every bulk SPC/E reference.
Oxygen displacement is reported without a fitted diffusion coefficient.
The 125-molecule, 6 A-cutoff temperature contrast is
{stat(water_response['hbonds'])} directed bonds per molecule and
{stat(water_response['coordination'])} O neighbors.

![Refined water and paired cutoff comparisons](../benchmarks/results/materials-campaign/water.png)

## Polymer melts: fresh preparations and a longer fixed window

Random legal chain-tail exchanges and small positional jitter create new
starting paths. The construction is not assumed to sample equilibrium.
The fixed primary window is [500,1000) tau, with new seeds, instead of
continuing the earlier parents. The 512-bead gyration means are
**{stat(polymer_states[0]['observations']['rg2'])}** and
**{stat(polymer_states[1]['observations']['rg2'])} sigma^2** at reduced
temperatures 0.8 and 1.2.

Of the two large-cell window and two size checks,
{polymer_counts['within_margin']} meet the stated bounds,
{polymer_counts['beyond_margin']} are beyond them, and
{polymer_counts['inconclusive']} remain inconclusive. Window and size margins
are 0.05 and 0.10 sigma^2. These statements use complete intervals, including
the size sensitivity to shared seeds, rather than zero inclusion alone.
The original 10-40 and 160-240 tau results are preserved as separate cohorts.
This is evidence for these eight-bead melts, not entangled long-chain dynamics.
The 512-bead temperature contrast in Rg^2 is
{stat(polymer_response['rg2'])} sigma^2, with a mean bond-length contrast
{stat(polymer_response['bond_length'])} sigma.

![Fresh longer polymer sampling and window check](../benchmarks/results/materials-campaign/polymer.png)

## Numerical resolution and retained salt failures

The original salt source comparisons reach a maximum force difference of
{coarse_salt_force:.4g} eV/A, above the fixed 0.0005 eV/A bound. All four
original matched salt force checks fail that bound. Their energy comparisons,
independent native energy derivatives and NVE excursions remain within their
original limits. Native analytic forces differentiate the mesh energy;
LAMMPS additionally subtracts an approximate mesh self force, as documented
in the [mesh conventions](mesh-electrostatics.md).

The [separate fixed refinement](../benchmarks/materials-salt-refinement-protocol.json)
doubles meshes to 72^3/96^3 at the same two final states, with new short
matched NVE/NPT and conservation branches. Its maximum source force
difference is {fine_salt_force:.4g} eV/A; the refined controls
{refined_status} the unchanged bounds. These are numerical controls with
zero new independent parents. They do not replace the failed original
settings or establish refined-mesh thermal densities. The physical density
gap and finite-window limits remain in the original cohort.

## Every declared practical comparison

| Family / comparison | Size or target | Observation | Difference, 95% interval | Margin | Outcome |
| --- | --- | --- | --- | --- | --- |
"""
    for family, item in all_decisions:
        scope = f"side {item['side']}, " if 'side' in item else ''
        scope += f"T={item['target']:g}"
        markdown += f"| {family}: {item['comparison']} | {scope} | {item['observable']} | {stat(item['contrast'])} | {item['margin']:g} | {item['status']} |\n"
    markdown += '\n## Every primary-window diagnostic\n\n| Family / particles / variant | Target temperature | Measured temperature, 95% interval | Main observation late minus early |\n| --- | --- | --- | --- |\n'
    primary = dict(argon='pressure_reduced', silicon='lattice_A', salt='density_g_cm3', water='hbonds', polymer='rg2')
    for family in FAMILIES:
        for s in reports[family]['states']:
            markdown += f"| {family} / {s['particles']} / {s['variant']} | {s['target']:g} | {stat(s['observations']['temperature'])} | {stat(s['late_minus_early'][primary[family]])} |\n"
    markdown += """
The complete JSON reports retain all other observations and contrasts.
Primary-window differences need not vanish in every state, and a narrow
interval does not establish exact ensemble sampling or model accuracy.

## Measured pressure in every NPT state

| Family / particles | Target temperature (K) | Target pressure (bar) | Measured pressure, 95% interval (bar) |
| --- | --- | --- | --- |
"""
    for family in ('silicon', 'salt'):
        for s in reports[family]['states']:
            measured = {k:s['observations']['pressure'][k]*1602176.634 for k in ('mean', 'low', 'high')}
            markdown += f"| {family} / {s['particles']} | {s['target']:g} | {protocol[family]['pressure_bar']:g} | {stat(measured)} |\n"
    markdown += """

Targets specify the imposed bath settings. Some finite-window pressure and
temperature intervals exclude those targets, including near-room-temperature
silicon pressure. These deviations remain part of the sampling limitations.

## Reproduce and inspect

- [Data selection and units](../benchmarks/results/materials-campaign/README.md).
- [Recorded WebGL movies and GIFs](media/materials-campaign/README.md).
- [Scientific report PDF](../paper/materials-campaign.pdf),
  [source](../paper/materials-campaign.tex), and
  [PDF verification](../paper/materials-campaign-verification.json).

From a source checkout with NumPy and Matplotlib, regenerate all parent
statistics and figures using the published scalar and RDF traces:

```bash
python -m benchmarks.analyze_materials_campaign \\
  --data benchmarks/results/materials-campaign \\
  --out build/materials-campaign/reanalysis
```

The [methods guide](materials-campaign.md) supplies collection and model
conventions. The dataset retains raw scalar/RDF observations, all hot-stage
traces, source inputs and console output, numerical energy traces, selected
coordinate arrays, ten numerical-control checkpoints and source hashes.
All checkpoints and unselected coordinates also remain locally retained
and can be regenerated.
"""
    (ROOT/'docs/materials-campaign-results.md').write_text(markdown)
    # Scientific narrative and tables use the same full-precision result records.
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,array,booktabs,graphicx,longtable,hyperref,placeins}
\setlength{\emergencystretch}{2em}
\title{Thermal response and sampling sensitivity across\\
simple fluids, covalent and ionic matter}
\author{Author names and affiliations to be supplied}
\date{Scientific working report, December 2026}
\begin{document}\maketitle
\begin{abstract}
Different interaction laws couple temperature to pressure, local order,
volume and collective conformation. We measure these responses in an
argon-scaled force-shifted Lennard-Jones fluid, Stillinger-Weber silicon,
Tosi--Fumi molten NaCl, rigid SPC/E-parameterized water and eight-bead
polymer melts. The campaign comprises 92 thermal trajectories with four
independent seed groups within each state; temperatures and cutoff branches
share preparations. Matched external equation-of-state data, experimental
lattice and density references, source trajectories and analytic controls
assess distinct parts of the calculation. Fresh longer polymer sampling and
refined thermal water runs test the earlier initialization and spatial-error
diagnostics. All declared practical intervals, including inconclusive
comparisons, remain in the report. The observations characterize specified
finite models and sampling windows, with model error distinguished from
numerical agreement and statistical precision.
ABSTRACT_RESULTS
\end{abstract}

\section{Physical question}
Heating can raise pressure at fixed density, change the volume of a solid
or ionic liquid at fixed pressure, weaken angular bonding, and alter polymer
shape. These responses involve different physical constraints and relaxation
times. Local bond geometry alone does not establish representative collective
conformation. Likewise, a small integration step cannot remove spatial
electrostatic truncation error. We examine these issues across five classical
descriptions, using observed properties and explicit reference comparisons.
The study broadens the preceding aluminium, polymer and water campaign;
the original observations remain separate rather than being replaced by
later sampling.

\section{Models and protocols}
The collection parameters were fixed after cost/preparation pilots and
before the campaign. Two base sizes and two temperatures, with four seeds
within each state, give 80 thermal trajectories. Eight paired water cutoff
branches and four larger water trajectories give 92 in total. A seed is the
independent statistical unit within a state, not a frame or molecule.
The temperature and cutoff branches share their seed-specific preparations.
They do not increase the independent count of the parent groups.

\subsection{Argon-scaled simple fluid}
The Lennard-Jones energy is $u(r)=4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]$.
The simulated interaction is explicitly linearly force-shifted,
\begin{equation}
 u_{\rm LFS}(r)=u(r)-u(r_c)-(r-r_c)u'(r_c),\quad r<r_c=2.5\sigma,
\end{equation}
and zero beyond the cutoff. The conventional argon scale uses
$\epsilon/k_B=119.8$~K, $\sigma=3.405$~\AA\ and mass
39.948~amu~\cite{verlet}. At density $\rho\sigma^3=0.8$, the 108- and
256-atom NVT cells have targets 89.85 and 119.8~K, corresponding to reduced
temperatures 0.75 and 1.00. A 4~ps hot stage disorders the initial FCC
configuration. The subsequent sampling window is 20--100~ps, using 5~fs steps.
The external comparison is NIST's same-Hamiltonian equation of state with
10000 particles and much longer sampling~\cite{nistlj}, rather than an
experimental equation of state for real argon.

\subsection{Covalent silicon}
The Stillinger--Weber potential combines pair and angular terms, with the
three-body penalty proportional to
$(\cos\theta+1/3)^2$ and exponential radial envelopes~\cite{sw}.
The original pinned \texttt{Si.sw} parameters describe 64- and 216-atom
diamond cells. NPT targets are 295.65 and 900~K at zero external pressure,
with 1~fs steps and a 2--6~ps sampling window. Three-element thermostat
and piston chains use damping times 0.1 and 0.5~ps. Four-neighbor
tetrahedral order is
\begin{equation}
 q=1-\frac{3}{8}\sum_{j<k}^{4}(\cos\theta_{jk}+1/3)^2.
\end{equation}
The same-model zero-temperature lattice/energy reference~\cite{nistsi}
is distinguished from the experimental CODATA lattice at 22.5~C in
vacuum~\cite{codata}. Measured kinetic temperatures are retained; short
windows do not imply exact thermal equilibration.

\subsection{Ionic liquid NaCl}
The short-range law is
\begin{equation}
 u_{ij}=A_{ij}\exp[(\sigma_{ij}-r)/\rho]-C_{ij}/r^6+D_{ij}/r^8,
\end{equation}
with $\rho=0.317$~\AA\ and signed coefficients from Table I in
Shah et al.~\cite{shah}. Unit charges add long-range Coulomb interactions.
\begin{center}\begin{tabular}{lrrrr}\toprule
Pair & $A$ (eV) & $\sigma$ (\AA) & $C$ (eV\,\AA$^6$) & $D$ (eV\,\AA$^8$)\\\midrule
Na--Na & 0.2637 & 2.340 & 1.0486 & -0.4993\\
Na--Cl & 0.2110 & 2.755 & 6.9906 & -8.6758\\
Cl--Cl & 0.1582 & 3.170 & 72.4022 & -145.4285\\
\bottomrule\end{tabular}\end{center}
Short-range energy is shifted at 9~\AA\ without a dispersion tail. PPPM
uses $\alpha=0.6$~\AA$^{-1}$, order five and meshes $36^3/48^3$.
The source parameter paper uses a different electrostatic approximation;
its predicted properties are not used as matched-Hamiltonian references.
A 2~ps, 2500~K NVT stage at initial density 1.5~g/cm$^3$ disorders the
rocksalt configuration. Its number-density Bragg order must fall below the
fixed 0.1 preparation bound. Velocities are rescaled to target temperature
before initializing fresh NPT chains. The 216- and 512-ion measurements
use 1083/1300~K, 1~bar, 2~fs steps and a 3--8~ps sampling window.
The density is predicted, not constrained. Opposite-ion coordination uses
a fixed 3.8~\AA\ radius. The Janz ambient-pressure density correlation
provides a physical comparison within its 1080--1300~K range~\cite{janz}.

\subsection{Water and polymer follow-ups}
Fresh rigid-water seeds use SPC/E charges, masses and geometry~\cite{spce},
energy-shifted O--O LJ, no dispersion tail and no constant polarization
energy. The 64- and 125-molecule NVT states have density 1~g/cm$^3$,
targets 300/350~K, 0.5~fs steps and a 2--8~ps sampling window.
Refined PPPM settings are $\alpha=0.6$~\AA$^{-1}$, order five and
meshes $32^3/40^3$. Paired 125-molecule branches extend the cutoff
from 6 to 7.5~\AA; a 216-molecule 300~K state with $48^3$ mesh tests
size at the longer cutoff. Directed hydrogen bonds require OO below
3.5~\AA\ and donor OH within $30^\circ$ of donor-to-acceptor OO.
Each directed bond is counted once and divided by molecule count.

The Kremer--Grest melts~\cite{kg} retain eight-bead chains, density
$0.85\sigma^{-3}$, WCA repulsion and FENE bonds with $K=30$,
$R_0=1.5$, unit mass, energy and length. Legal exchanges of equal-length
chain tails on an occupied lattice, followed by independent small jitter,
create new paths. This initialization is not assumed to sample equilibrium.
The 64- and 512-bead states use reduced temperatures 0.8/1.2, step
$0.005\tau$ and a fresh 500--1000~$\tau$ primary window. Each chain is
unwrapped through consecutive minimum-image bonds before calculating
$R_g^2=n^{-1}\sum_i|\mathbf r_i-\mathbf r_{\rm cm}|^2$.

All initial velocities have zero mass-weighted center velocity and the
prescribed temperature after any rigid projection. Three COM modes are
subtracted once; water excludes three distance constraints per molecule.
There are no later momentum resets. Radial distributions use finite-particle
pair normalization and the instantaneous volume. NPT displacements subtract
affine dilation. No long-time diffusion coefficient or phase-transition
temperature is fitted.

\section{Uncertainty and practical comparisons}
Four-parent means use pointwise Student intervals
$\bar y\pm t_{0.975,3}s/\sqrt{4}$. Temperature, cutoff and window
contrasts pair the aligned seed means. Before computing new size contrasts,
an explicit analysis clarification addressed shared random seeds across sizes:
the originally declared independent-group interval is retained and a paired
seed interval is added. The envelope of both intervals is used for the
practical size decision. This conservative sensitivity does not change any
collection parameter or erase the originally declared interval.

The complete interval must lie within both practical bounds: large-polymer
window and size margins are 0.05 and 0.10~$\sigma^2$; water margins are
0.05 directed hydrogen bonds and 0.20 O neighbors. LJ reference pressure
and energy margins are 0.08 and 0.03 in reduced units. Published NIST
standard errors and displayed rounding are included separately in the LJ
comparison. Experimental metrological uncertainty and historical calibration
accuracy are distinguished from seed uncertainty and potential error.
There is no multiplicity correction. A nonzero difference can be practically
small, and zero inclusion alone does not establish equivalence.

\section{Physical observations}
\subsection{Simple-fluid reference}
"""
    tex += f"Of eight pressure/energy comparisons, {argon_counts['within_margin']} meet the declared bounds, {argon_counts['beyond_margin']} are beyond them and {argon_counts['inconclusive']} are inconclusive. Every size and temperature is retained in Table~\\ref{{tab:decisions}}. Finite-cell and finite-sampling effects remain distinct from the much larger reference system.\n"
    tex += f"The 256-atom high-minus-low reduced pressure contrast is {stat(ar_response['pressure_reduced'])}, with potential-energy contrast {stat(ar_response['energy_reduced'])}~$\\epsilon$. These paired responses describe heating the specified fixed-density model.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-campaign/argon.pdf}
\caption{Argon-scaled LFS fluid: pressure and energy versus the matched NIST
model reference, with displacement and radial structure. Error bars/bands
represent four seed groups, not independent frames.}\end{figure}
\subsection{Silicon lattice response}
"""
    tex += f"The zero-temperature fit gives $a_0={static['silicon_eos']['lattice_A']:.7f}$~\\AA, energy ${static['silicon_eos']['energy_per_particle']:.7f}$~eV/atom and $B={static['silicon_eos']['bulk_modulus_GPa']:.4f}$~GPa. Its fit residual is {static['silicon_eos']['max_fit_residual']:.4g}~eV/atom. "
    tex += f"At target 295.65~K, the larger-cell lattice mean is {stat(silicon['observations']['lattice_A'])}~\\AA, or {stat(silicon_reference['relative_difference_percent'])} percent above the experimental reference. Its measured kinetic temperature is {stat(silicon['observations']['temperature'])}~K. "
    tex += "The reference's metrological precision is not a model-accuracy tolerance. Some finite-window temperature intervals exclude their thermostat targets, so the temperature labels denote targets rather than exact equilibration. The larger-temperature lattice and angular-order observations remain conditioned on the stated windows.\n"
    tex += f"The larger-cell high-minus-low lattice contrast is {stat(si_response['high_minus_low']['lattice_A'])}~\\AA, accompanied by a tetrahedral-order change of {stat(si_response['high_minus_low']['tetrahedral_order'])}. These are paired finite-window responses over the target range.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-campaign/silicon.pdf}
\caption{Zero-pressure SW silicon: lattice, angular order, time dependence
and radial structure. The CODATA point is a physical reference, while the
zero-temperature NIST comparison concerns the same classical model.}\end{figure}
\subsection{Density and local order of molten salt}
"""
    tex += f"The larger-cell NaCl density means are {stat(salt[0]['observations']['density_g_cm3'])} and {stat(salt[1]['observations']['density_g_cm3'])}~g/cm$^3$ at targets 1083 and 1300~K. The reference correlation is $\\rho=2.1389-0.0005426T$~g/cm$^3$. "
    tex += f"The full ionic crystal fit gives $a_0={static['salt_eos']['lattice_A']:.7f}$~\\AA. Its potential energy is defined relative to ions, rather than neutral-atom atomization. The pure-Coulomb Madelung residual is {static['madelung']['absolute_error']:.4g}~eV per ion pair. "
    tex += "Number-density Bragg order, unlike-ion coordination and the partial RDF distinguish the disordered liquid from the starting rocksalt. Density-reference differences include classical-potential and cutoff effects, with historical calibration accuracy kept separate from statistical intervals.\n"
    tex += f"The larger-cell relative density differences from that reference are {stat(salt_reference[0]['relative_difference_percent'])} and {stat(salt_reference[1]['relative_difference_percent'])} percent. The respective number-density Bragg orders are {stat(salt[0]['observations']['crystal_order'])} and {stat(salt[1]['observations']['crystal_order'])}.\n"
    tex += f"The paired high-minus-low density contrast is {stat(salt_response['density_g_cm3'])}~g/cm$^3$, with an unlike-coordination contrast of {stat(salt_response['unlike_coordination'])} neighbors.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-campaign/salt.pdf}
\caption{NaCl at 1 bar: predicted density, unlike coordination, number-density
order and unlike-ion radial structure. The gray density band is historical
calibration context; colored intervals describe the four simulation groups.}\end{figure}
\subsection{Thermal water after spatial refinement}
"""
    tex += f"The long-minus-short cutoff hydrogen-bond differences are {stat(water_cutoff[0]['long_minus_short']['hbonds'])} at 300~K and {stat(water_cutoff[1]['long_minus_short']['hbonds'])} at 350~K. Across ten cutoff/size checks, {water_counts['within_margin']} meet the practical bounds, {water_counts['beyond_margin']} exceed them and {water_counts['inconclusive']} remain inconclusive. "
    tex += "These measurements test refined electrostatics during thermal sampling and robustness over the specified cutoffs and cells. They do not certify all bulk-water properties, tail corrections or a long-time transport limit.\n"
    tex += f"At the base 6~\\AA\\ cutoff, the 125-molecule temperature contrasts are {stat(water_response['hbonds'])} directed bonds per molecule and {stat(water_response['coordination'])} oxygen neighbors.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-campaign/water.pdf}
\caption{Refined water: angular/radial coordination at paired cutoffs,
same-origin oxygen displacement and OO structure. No diffusion fit is made.}
\end{figure}
\subsection{Fresh polymer conformation}
"""
    tex += f"The larger-cell $R_g^2$ means are {stat(polymer_states[0]['observations']['rg2'])} and {stat(polymer_states[1]['observations']['rg2'])}~$\\sigma^2$. Of four large-window/size checks, {polymer_counts['within_margin']} meet their bounds, {polymer_counts['beyond_margin']} are beyond them and {polymer_counts['inconclusive']} remain inconclusive. "
    tex += "This new cohort tests the earlier chain-relaxation diagnostic with fresh preparations and a fixed longer window. The preceding 10--40 and 160--240~$\\tau$ values remain separate. Any practical agreement concerns these short melts and declared resolution, rather than exact convergence or entangled-polymer dynamics.\n"
    tex += f"The larger-cell temperature contrasts are {stat(polymer_response['rg2'])}~$\\sigma^2$ for gyration and {stat(polymer_response['bond_length'])}~$\\sigma$ for bond length.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/materials-campaign/polymer.pdf}
\caption{Fresh short-chain melts: gyration means, large-cell early/late
contrast, long-time trace and radial structure. The shaded window margin is
fixed before this collection; decisions use full-precision intervals.}\end{figure}
\FloatBarrier
\section{Local order, volume response and conformation}
The models connect thermal motion to different physical constraints.
Fixed-density fluid pressure and energy test a specified pair Hamiltonian
against a much larger same-model reference. Zero-pressure silicon combines
volume relaxation with an angular preference for tetrahedral order; its
experimental lattice comparison exposes a physical-model discrepancy that
source-force agreement cannot remove. NaCl adds ionic screening and local
charge ordering while allowing density to emerge at fixed pressure. Its
partial radial structure and number-density order accompany the density
comparison, so density is not the sole description of the sampled state.

The water and polymer studies probe two different limits of a stable local
structure. Water's radial and angular neighbor counts can change when the
spatial treatment changes, even if a trajectory is stable in time. A polymer
bond distribution can appear stationary while its collective chain shape
still depends on preparation and sampling window. Consequently the fresh
cohort tests complete practical intervals for the declared observables.
The polymer follow-up changes both preparation and duration; it does not
isolate their separate causal contributions. Its eight-bead chains do not
test an entangled-chain limit. Water's cutoff checks do not identify a
long-time transport coefficient or establish every bulk-water property.

These finite windows also constrain physical reference comparisons. The
measured-temperature table exposes deviations from thermostat targets;
experimental precision, historical calibration accuracy and simulation seed
precision are separate quantities. The resulting observations characterize
thermal response and sensitivity in the stated finite systems. Additional
phases, pressures, chain lengths and force-field transferability remain
outside this campaign.
\section{Complete practical decisions}
Argon entries use reduced pressure/energy, polymer entries use
$\sigma^2$, and water entries use counts per molecule.
\small
\begin{longtable}{>{\raggedright\arraybackslash}p{1.25cm}>{\raggedright\arraybackslash}p{2.0cm}r>{\raggedright\arraybackslash}p{1.8cm}>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{2.1cm}}
\caption{Every declared pointwise practical comparison. Difference intervals
retain the registered and sensitivity conventions. No familywise inference
is claimed.}\label{tab:decisions}\\
\toprule Family & Contrast & Target & Observable & Mean [95\% interval] & Outcome\\\midrule
\endfirsthead
\toprule Family & Contrast & Target & Observable & Mean [95\% interval] & Outcome\\\midrule
\endhead
"""
    abbrev = dict(pressure_reduced='pressure', energy_reduced='energy', hbonds='H bonds', coordination='O neighbors', rg2='$R_g^2$')
    for family, item in all_decisions:
        contrast = item['comparison'].replace('size-base-cutoff', 'size, 6 A').replace('size-long-cutoff', 'size, 7.5 A').replace('NIST-reference', 'NIST')
        if 'side' in item:
            count = next(s['particles'] for s in reports[family]['states'] if s['side'] == item['side'])
            contrast += f", N={count}"
        outcome = item['status'].replace('_margin', '').replace('_', ' ')
        tex += f"{family} & {contrast} & {item['target']:g} & {abbrev[item['observable']]} & {stat(item['contrast'], 4)} & {outcome}" + r" \\" + '\n'
    tex += r"""\bottomrule\end{longtable}\normalsize
\section{Measured thermal states}
Temperature labels in the figures and decision table denote thermostat targets.
The measured temperatures below use the same primary window and four seed
groups as the physical observations. Silicon and salt density/lattice
comparisons with experimental values retain these finite-window limitations.
All temperatures are in K except the explicitly reduced polymer rows.
\small
\begin{longtable}{llrrl}
\caption{Every sampled state and its measured kinetic temperature.}\label{tab:temperatures}\\
\toprule Family & Variant & Particles & Target & Measured [95\% interval]\\\midrule
\endfirsthead
\toprule Family & Variant & Particles & Target & Measured [95\% interval]\\\midrule
\endhead
"""
    for family in FAMILIES:
        for s in reports[family]['states']:
            tex += f"{family} & {s['variant']} & {s['particles']} & {s['target']:g} & {stat(s['observations']['temperature'])}" + r" \\" + '\n'
    tex += r"""\bottomrule\end{longtable}\normalsize
The corresponding measured pressures in every NPT state are retained below.
Some pressure intervals, including near-room-temperature silicon, exclude
the imposed target. Bath settings are not claims of exact finite-window
temperature or pressure equilibration.
\small
\begin{longtable}{lrrrl}
\caption{Imposed and measured pressures for all NPT states, in bar.}\\
\toprule Family & Particles & Target $T$ (K) & Target $P$ & Measured $P$ [95\% interval]\\\midrule
\endfirsthead
\toprule Family & Particles & Target $T$ (K) & Target $P$ & Measured $P$ [95\% interval]\\\midrule
\endhead
"""
    for family in ('silicon', 'salt'):
        for s in reports[family]['states']:
            measured = {k:s['observations']['pressure'][k]*1602176.634 for k in ('mean', 'low', 'high')}
            tex += f"{family} & {s['particles']} & {s['target']:g} & {protocol[family]['pressure_bar']:g} & {stat(measured)}" + r" \\" + '\n'
    tex += r"""\bottomrule\end{longtable}\normalsize
\section{Numerical controls and limits}
Final lower-temperature states at both sizes undergo matched LAMMPS source
checks: 20 NVE steps except static atomic water checks, with ten additional
NPT steps for Si/NaCl. Controls reset the integration/bath state identically
in both engines; they are not additional independent thermal parents.
All five families also have independent atomic energy derivatives and paired
NVE timesteps. Water and salt have mesh-refinement measurements. Analytic
LFS pair values and the NaCl Madelung energy provide independent controls.
The pure-Coulomb energy per ion pair is $-M k_e e^2/(a/2)$, using
$M=1.747564594633182$, $k_e e^2=14.3996454784255$~eV\,\AA\ and
$a=5.64$~\AA. Static energy--volume scans use 13 equally spaced lattice
constants: 5.38--5.48~\AA\ for Si and 5.50--5.74~\AA\ for NaCl.
A cubic fit in volume per atom/ion yields the interior energy minimum
and $B=V\,d^2 E/dV^2$; these are classical zero-temperature model fits.
"""
    tex += r"""\begin{center}\begin{tabular}{lllll}\toprule
System & Maximum source force residual & Limit & Units & Force guard\\\midrule
"""
    for family in FAMILIES:
        maximum = max(r['max_force'] for r in controls[family]['matched'])
        unit = r'$\epsilon/\sigma$' if family == 'polymer' else r'eV/\AA'
        limit = controls[family]['matched'][0]['force_limit']
        label = 'pass' if maximum < limit else r'\textbf{FAIL}'
        tex += f"{family} & {maximum:.4g} & {limit:.4g} & {unit} & {label}" + r" \\" + '\n'
    limit = controls['salt']['matched'][0]['force_limit']
    label = 'pass' if fine_salt_force < limit else r'\textbf{FAIL}'
    tex += f"salt, refined & {fine_salt_force:.4g} & {limit:.4g} & eV/\\AA & {label}" + r" \\" + '\n'
    tex += r"\bottomrule\end{tabular}\end{center}"+'\n'
    tex += "Individual limits, energies, cells, pressure tensors and NVE excursions remain in the data reports. "
    tex += f"The original salt force guard fails in all four matched branches, with maximum difference {coarse_salt_force:.4g}~eV/\\AA. Its energy, independent energy derivatives and NVE conservation remain within the original bounds. "
    tex += "Native analytic forces differentiate the mesh energy; LAMMPS additionally subtracts an approximate self force. The separate fixed refinement doubles the meshes to $72^3/96^3$ at the same endpoint states. "
    tex += f"Its maximum source force difference is {fine_salt_force:.4g}~eV/\\AA; the refined controls {refined_status} the unchanged bounds. "
    tex += "The original thermal salt trajectories were not rerun at the refined mesh. No new independent parents are added, and the original failed controls and thermal density statistics remain unchanged. "
    tex += "Numerical agreement concerns the specified equations. It does not establish a force field's transferability or remove finite sampling, finite cells, quantum effects, classical potential error or uncertainty in reference measurements.\n"
    tex += r"""\section{Data and reproducibility}
The source checkout stores the complete selected evidence under
\begin{quote}\small\path{benchmarks/results/materials-campaign}\end{quote}
It contains all 92 scalar/RDF traces and summaries, hot-stage traces, source
inputs and console output, numerical energy traces and five selected native
coordinate histories. Ten first-seed, lower-temperature checkpoints support
direct control reruns. All checkpoints and other coordinates also remain
locally retained and can be regenerated. Code/protocol hashes identify the
calculation. CSV reanalysis recomputes every parent mean and window contrast.
The documentation gives commands to collect the experiments, regenerate
figures, compile this report and render five WebGL movies from the actual
saved positions. Arbitrary display radii and a fixed camera do not measure
equilibration. Reduced polymer time is explicitly labeled as tau.

\begin{thebibliography}{9}
\bibitem{verlet} L. Verlet, Computer experiments on classical fluids. I.
Thermodynamical properties of Lennard-Jones molecules, Phys. Rev. 159, 98
(1967), DOI: 10.1103/PhysRev.159.98.
\bibitem{nistlj} NIST, LAMMPS MD equation of state, linear-force-shifted LJ
at $2.5\sigma$, table at $\rho^*=0.8$.
\href{https://www.nist.gov/mml/csd-mml/informatics/lammps-md-equation-state-pressure-vs-density-linear-force-shifted-potential}{Reference dataset}.
\bibitem{sw} F. H. Stillinger and T. A. Weber, Computer simulation of local
order in condensed phases of silicon, Phys. Rev. B 31, 5262 (1985),
DOI: 10.1103/PhysRevB.31.5262.
\bibitem{nistsi} NIST Interatomic Potentials Repository, SW Si LAMMPS ipr1,
\href{https://www.ctcms.nist.gov/potentials/entry/1985--Stillinger-F-H-Weber-T-A--Si/1985--Stillinger-F-H--Si--LAMMPS--ipr1.html}{computed diamond properties}.
\bibitem{codata} P. J. Mohr et al., CODATA recommended values of the
fundamental physical constants: 2022, Rev. Mod. Phys. 97, 025002 (2025),
DOI: 10.1103/RevModPhys.97.025002.
\bibitem{shah} T. Shah et al., First-principles molten salt phase diagrams
through thermodynamic integration (2023), arXiv:2306.02406.
\bibitem{janz} G. J. Janz, Molten Salts Data as Reference Standards for
Density, Surface Tension, Viscosity, and Electrical Conductance:
KNO$_3$ and NaCl, J. Phys. Chem. Ref. Data 9, 791 (1980),
DOI: 10.1063/1.555634, Table 18.1.
\href{https://srd.nist.gov/jpcrdreprint/1.555634.pdf}{NIST reference reprint}.
\bibitem{spce} H. J. C. Berendsen, J. R. Grigera and T. P. Straatsma,
The missing term in effective pair potentials, J. Phys. Chem. 91, 6269
(1987), DOI: 10.1021/j100308a038.
\bibitem{kg} K. Kremer and G. S. Grest, Dynamics of entangled linear polymer
melts, J. Chem. Phys. 92, 5057 (1990), DOI: 10.1063/1.458541.
\end{thebibliography}\end{document}
"""
    abstract = (f"Of eight matched-fluid reference comparisons, {argon_counts['within_margin']} meet the declared practical bounds. "
        f"The larger silicon cell's near-room-temperature lattice differs from the experimental reference by "
        f"{silicon_reference['relative_difference_percent']['mean']:.3g} percent. "
        f"Larger-cell NaCl density deviations are {salt_reference[0]['relative_difference_percent']['mean']:.2g} "
        f"and {salt_reference[1]['relative_difference_percent']['mean']:.2g} percent. "
        f"The ten water cutoff/size checks yield {water_counts['within_margin']} within their margins, "
        f"{water_counts['beyond_margin']} beyond and {water_counts['inconclusive']} inconclusive; "
        f"the four polymer window/size checks yield {polymer_counts['within_margin']}, "
        f"{polymer_counts['beyond_margin']} and {polymer_counts['inconclusive']}, respectively.")
    abstract += (f" The original salt mesh fails the fixed source-force bound; "
        f"separate doubled-mesh controls {refined_status} the unchanged bounds without replacing its thermal data.")
    (ROOT/'paper/materials-campaign.tex').write_text(tex.replace('ABSTRACT_RESULTS', abstract))


if __name__ == '__main__':
    main()
