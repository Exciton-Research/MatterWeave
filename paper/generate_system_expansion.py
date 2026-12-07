#!/usr/bin/env python3
"""Generate the additional-system results note from verified study records."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def stat(value, scale=1, digits=5):
    return f"{value['mean']*scale:.{digits}g} [{value['low']*scale:.{digits}g}, {value['high']*scale:.{digits}g}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'benchmarks/results/system-expansion')
    args = parser.parse_args(); data = args.data
    a, p, w = [load(data/(f+'.json')) for f in ('aluminium', 'polymer', 'water')]
    c = load(data/'controls/results.json')
    longer = load(data/'polymer-relaxation/results.json')
    spatial = load(data/'water-spatial/results.json')
    al = a['temperature_response'][-1]['high_minus_low']['pressure']
    bond = p['temperature_response'][-1]['high_minus_low']['bond_length']
    hb = w['temperature_response'][-1]['high_minus_low']['hbonds']
    coord = w['temperature_response'][-1]['high_minus_low']['coordination']
    early_rg = [s['observations']['rg2'] for s in p['states'] if s['side'] == 8]
    late_rg = [s['observations']['rg2'] for s in longer['states'] if s['side'] == 8]
    later_shift = next(s for s in longer['states'] if s['side'] == 8 and s['target'] == 1.2)['late_minus_early']['rg2']
    eos = c['aluminium_eos']
    rigid = max(s['max_rigid_error'] for s in w['states'])
    original = [r for r in spatial['runs'] if r['treatment'] == 'original' and r['dt_ps'] == .0005]
    refined = [r for r in spatial['runs'] if r['treatment'] == 'split-and-mesh' and r['dt_ps'] == .0005]
    intro = f"""# Temperature response beyond copper

The completed study adds FCC aluminium, eight-bead polymer melts and rigid
SPC/E-parameterized water. It contains **48 independent primary trajectories**,
six half-timestep repeats, twelve original NVE branches, sixteen longer polymer
continuations and twelve water spatial-control branches. The continuations and
control branches reuse parents; they do not increase the independent replica count.
Four seeds support each size/temperature state. All intervals below are
pointwise 95% Student t intervals over those four parents.

The [methods](system-expansion.md) give parameters and definitions. The
[original fixed protocol](../benchmarks/system-expansion-protocol.json),
[longer polymer protocol](../benchmarks/polymer-relaxation-protocol.json) and
[water spatial protocol](../benchmarks/water-spatial-protocol.json) retain the
order of the studies. The two follow-ups were fixed after observing specific
diagnostics in the first study; they are not independent confirmations of that
study. The [study report](../paper/system-expansion.pdf) develops the physical
interpretation and its limits.

## Aluminium: heating raises pressure at fixed volume

For the Mendelev 2008 Al potential, a 13-volume zero-temperature energy scan
gives lattice constant {eos['lattice_A']:.7f} A, potential energy
{eos['energy_eV_per_atom']:.7f} eV/atom and fitted bulk modulus
{eos['bulk_modulus_GPa']:.4f} GPa. The maximum cubic-fit energy residual is
{eos['max_fit_energy_residual_eV_per_atom']:.4g} eV/atom. NIST's displayed
model values are 4.0453 A and -3.4107 eV/atom. This is a comparison with the
same potential, rather than an independent experimental validation.

Heating the 500-atom fixed cell from 300 to 600 K raises mean pressure by
**{stat(al, 160.2176634)} GPa**. The fixed reference lattice prevents thermal
expansion, so heating produces additional compressive pressure. The 256-atom
cell is retained as a size comparison. Neither run measures a zero-pressure
thermal expansion coefficient.

![Aluminium equation of state, energy and thermal pressure](../benchmarks/results/system-expansion/aluminium.png)

## Polymer melts: bond response and chain relaxation differ

The eight-bead Kremer-Grest chains have density 0.85, WCA repulsion and
FENE connectivity. The larger-cell mean bond-length increase on heating from
0.8 to 1.2 is **{stat(bond)} sigma** in the original window. The local bond
potential has its analytic minimum at
{c['fene_analytic']['equilibrium_bond_length_sigma']:.8f} sigma; a finite-temperature
mean bond length need not equal that minimum.

The original 10-40 tau large-cell squared gyration radii are
{stat(early_rg[0])} and {stat(early_rg[1])} sigma^2 at the two temperatures.
Their late-minus-early differences exclude zero at both temperatures. Those
short-window temperature and size differences therefore cannot be assigned
solely to equilibrium chain conformation.

The separately fixed continuation retains the original thermostat phase and
extends all sixteen polymer parents from 40 to 240 tau. All sixteen boundary
coordinate arrays match their original final positions bit for bit. In its
160-240 tau primary window the larger-cell means are
**{stat(late_rg[0])} and {stat(late_rg[1])} sigma^2**. The original and longer
observations are both retained. The later size and window intervals appear
below; an interval containing zero is not proof of practical equivalence.
At 512 beads and temperature 1.2, the later window difference remains
{stat(later_shift)} sigma^2. Complete chain-shape equilibration is therefore
not established by this follow-up.

![Longer chain relaxation and later-window comparisons](../benchmarks/results/system-expansion/polymer-relaxation/relaxation.png)

## Water: angular bonding weakens on heating

At fixed input density 1 g/cm3, the 125-molecule cell loses
**{stat(hb)} directed hydrogen bonds per molecule** on heating from 300 to
350 K. Its O coordination within 3.5 A increases by **{stat(coord)}**.
Heating thus reduces the angularly selected hydrogen-bond count while
increasing this radial neighbor count in the specified finite-cutoff model.
The 64-molecule state provides the second size. The maximum observed rigid
distance error across all primary runs is {rigid:.4g} A.

These are 1-4 ps observations with energy-shifted 6 A LJ and no LJ tail.
The model omits the constant SPC/E polarization energy. Density was supplied,
and the oxygen displacements cover only three picoseconds; no equilibrium
density or long-time diffusion coefficient is claimed.

![Water hydrogen bonds, coordination, motion and radial distributions](../benchmarks/results/system-expansion/water.png)

The original water NVE excursion divided by initial kinetic energy is
{original[0]['max_energy_excursion_over_initial_kinetic']:.5g} and
{original[1]['max_energy_excursion_over_initial_kinetic']:.5g} at the two sizes.
Halving the timestep or doubling only the mesh leaves a similar floor.
The registered spatial follow-up instead increases alpha from 0.4/A to
0.6/A, doubles the mesh and uses order five. At the original timestep the
excursions fall to **{refined[0]['max_energy_excursion_over_initial_kinetic']:.5g}
and {refined[1]['max_energy_excursion_over_initial_kinetic']:.5g}**. This identifies
spatial electrostatic settings as the dominant original energy-conservation
limitation; a small timestep alone did not resolve it. The refined settings
have short NVE evidence here, rather than a new thermal-ensemble study.

## Every primary window diagnostic

These are late-minus-early parent differences. The full machine-readable
reports retain every measured observable, all size comparisons and all six
single-seed timestep repeats.

| Original system / particles | Temperature | Observable | Late minus early, 95% interval |
| --- | --- | --- | --- |
"""
    for report, key, label, scale in ((a, 'pressure', 'pressure (GPa)', 160.2176634),
        (p, 'rg2', 'Rg^2 (sigma^2)', 1), (w, 'hbonds', 'hydrogen bonds / molecule', 1)):
        for state in report['states']:
            intro += f"| {report['family']} / {state['particles']} | {state['target']:g} | {label} | {stat(state['late_minus_early'][key], scale)} |\n"
    intro += '\n| Longer polymer / beads | Temperature | Rg^2 late minus early | Large-minus-small Rg^2 |\n| --- | --- | --- | --- |\n'
    for state in longer['states']:
        size = next(s for s in longer['size_response'] if s['target'] == state['target'])['large_minus_small']['rg2']
        intro += f"| {state['particles']} | {state['target']:g} | {stat(state['late_minus_early']['rg2'])} | {stat(size)} |\n"
    intro += """
## Evidence, videos and reproduction

- [All parent traces, selected coordinates and results](../benchmarks/results/system-expansion/README.md).
- [Analysis verification](../benchmarks/results/system-expansion/verification.json),
  [numerical controls](../benchmarks/results/system-expansion/controls/results.json),
  [longer polymer verification](../benchmarks/results/system-expansion/polymer-relaxation/verification.json),
  [water spatial results](../benchmarks/results/system-expansion/water-spatial/results.json).
- [Six recorded WebGL movies and previews](media/system-expansion/README.md).

Recompute all original parent means and window differences from the published
CSV traces, and regenerate the original figures into a new directory:

```bash
python -m benchmarks.analyze_system_studies \\
  --data benchmarks/results/system-expansion --out build/system-expansion/reanalysis
python -m benchmarks.polymer_relaxation \\
  --analyze benchmarks/results/system-expansion/polymer-relaxation \\
  --out build/system-expansion/polymer-reanalysis
```

These finite-cell results broaden the measured model families. They do not
establish phase diagrams, arbitrary material transferability, entangled-polymer
dynamics, a bulk-water transport limit or experimental accuracy.
"""
    (ROOT/'docs/system-expansion-results.md').write_text(intro)
    # The short scientific report uses the same numeric records as the guide.
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,booktabs,graphicx,hyperref}
\setlength{\emergencystretch}{2em}
\title{Local structure and collective relaxation under heating\\
in aluminium, short-chain melts and rigid water}
\author{Author names and affiliations to be supplied}
\date{Exploratory study report, December 2026}
\begin{document}
\maketitle
\begin{abstract}
Temperature changes can affect local coordination, bonded geometry and
collective conformation on different time scales. We measure these responses
in fixed-volume FCC aluminium, eight-bead polymer melts and rigid water with
SPC/E parameters. Two sizes and two temperatures per system, with four seeds
per state, give 48 independent primary trajectories. Aluminium develops
additional compressive pressure on heating; the polymer bonds lengthen
slightly, while the initially apparent chain-conformation response is
confounded by relaxation. A separately fixed continuation extends the same
polymer parents to 240 reduced time units. Water loses angularly selected
hydrogen bonds while gaining radial neighbors in its finite-cutoff model.
Short NVE branches distinguish timestep error from spatial electrostatic
truncation. The results characterize specified finite models and expose
observable-dependent sampling and numerical requirements.
\end{abstract}

\section{Physical question}
Local bonds, radial neighborhoods and whole-chain shapes need not reach a
representative distribution on the same time scale. Comparing only a mean
kinetic temperature cannot establish their relaxation. We study the response
to heating within three established classical descriptions: the Mendelev
aluminium embedded-atom potential~\cite{al}, Kremer--Grest bead--spring
chains~\cite{kg}, and rigid SPC/E-parameterized water~\cite{water}. We separate
the physical observations from numerical source comparisons and distinguish
new independent parents from diagnostic branches of those parents.

\section{Systems and measurements}
All cells are periodic, fixed volume, and coupled to a three-element
Nose--Hoover chain. Four seeds per temperature/size give the independent
replicates. Initial velocities have zero center velocity and the prescribed
kinetic temperature after projection onto any rigid constraints. Thermal
degrees exclude the three center-translation modes once, and water excludes
three rigid distances per molecule. Temperatures share initial geometry and
rescaled random velocities within each size/seed.

Aluminium uses 256 and 500 FCC atoms, lattice constant 4.04527~\AA,
300/600~K, 2~fs steps, and a 2--8~ps sampling window. Its mass is
26.98154~amu. A separate zero-temperature scan uses 13 lattice constants
spanning 3.98527--4.10527~\AA. Fitting cubic energy per atom versus atomic
volume gives $B=v\,d^2E/dv^2$ at the fitted minimum.

Polymer melts contain 64 or 512 unit-mass beads in eight-bead chains at
density $0.85\sigma^{-3}$ and $k_BT/\epsilon=0.8,1.2$. Nonbonded WCA
repulsion is energy-shifted at $2^{1/6}\sigma$. Each FENE bond includes
its WCA core and the term
\begin{equation}
 U_{\rm FENE}(r)=-\frac{KR_0^2}{2}\log(1-r^2/R_0^2),\qquad
 K=30\epsilon/\sigma^2,\quad R_0=1.5\sigma .
\end{equation}
Bonded neighbors are excluded from the nonbonded term, while second and
third neighbors retain full weight. Initial chains follow a cubic-lattice
path. The original window is 10--40~$\tau$, with step $0.005\tau$.
Each chain is unwrapped through consecutive minimum-image bonds before
computing $R_g^2=n^{-1}\sum_i|\mathbf r_i-\mathbf r_{\rm cm}|^2$.

Water contains 64 or 125 rigid molecules at imposed density
1~g/cm$^3$, 300/350~K, 0.5~fs steps, and sampling over 1--4~ps.
OH is 1~\AA, HOH is $\arccos(-1/3)$, charges are $-0.8476e$ and
$+0.4238e$, and oxygen LJ parameters are $\sigma=3.166$~\AA\ and
$\epsilon=0.1553$~kcal/mol. LJ is energy-shifted at 6~\AA\ with no tail
correction. PPPM uses analytic differentiation, $\alpha=0.4$~\AA$^{-1}$,
order four and meshes $16^3/20^3$. Intramolecular nonbonded interactions
are excluded and the constant polarization energy is omitted. A directed
hydrogen bond requires OO below 3.5~\AA\ and donor OH within $30^\circ$
of donor-to-acceptor OO; each directed bond is counted once and divided by
molecule count. Oxygen motion is a same-origin displacement over the
sampling window, rather than a diffusion fit.

The independent unit for uncertainty is the seed. Pointwise intervals use
$\bar y\pm t_{0.975,3}s/\sqrt{4}$. Temperature contrasts pair seed means;
size contrasts use independent-group standard errors and the conservative
same $t(3)$ multiplier. There is no multiplicity correction. Late-minus-early
comparisons use equal halves of the specified sampling window. All
preparation and sampling endpoints are retained, and no interval containing
zero is interpreted as proof of practical equivalence.

\section{Aluminium thermal pressure}
NIST tabulates the same-model reference properties~\cite{nist}.
"""
    tex += f"The zero-temperature fit gives $a_0={eos['lattice_A']:.7f}$~\\AA, energy ${eos['energy_eV_per_atom']:.7f}$~eV/atom and $B={eos['bulk_modulus_GPa']:.4f}$~GPa. "
    tex += f"The maximum fit residual is {eos['max_fit_energy_residual_eV_per_atom']:.4g}~eV/atom. The lattice and energy agree with NIST's rounded same-model values, 4.0453~\\AA\\ and $-3.4107$~eV/atom. "
    tex += f"Heating the 500-atom cell raises pressure by {stat(al, 160.2176634)}~GPa. Fixed volume prevents thermal dilation, so heating increases compressive pressure. This is a thermal-pressure response rather than an expansion coefficient.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/system-expansion/aluminium.pdf}
\caption{Aluminium energy--volume scan, fixed-volume pressure and energy,
and radial structure. Intervals use four seeds per state.}\end{figure}
\section{Local bonds and collective chain shape}
"""
    tex += f"The larger-cell mean bond-length increase on heating is {stat(bond)}~$\\sigma$. The analytic bond-potential minimum is {c['fene_analytic']['equilibrium_bond_length_sigma']:.8f}~$\\sigma$. "
    tex += f"The original large-cell $R_g^2$ means are {stat(early_rg[0])} and {stat(early_rg[1])}~$\\sigma^2$. Both late-minus-early intervals exclude zero. Consequently the apparent short-window shrinkage on heating is confounded by chain relaxation. "
    tex += f"A follow-up fixed after that diagnostic continues the same sixteen parents from 40 to 240~$\\tau$, preserving thermostat phase. The later 160--240~$\\tau$ means are {stat(late_rg[0])} and {stat(late_rg[1])}~$\\sigma^2$. "
    tex += f"The later 512-bead, temperature-1.2 window difference remains {stat(later_shift)}~$\\sigma^2$, so complete chain-shape equilibration is not established. "
    tex += "These are dependent follow-up observations, not new independent confirmation parents. The original means and every later window/size comparison remain in the dataset.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/system-expansion/polymer-relaxation/relaxation.pdf}
\caption{Chain relaxation before and after exact continuation. Shading
marks the later primary window. Bottom panels retain later gyration means
and all later window contrasts. Intervals containing zero establish neither
equivalence nor complete equilibration.}\end{figure}
\section{Radial and angular order in water}
"""
    tex += f"At 125 molecules, heating changes the directed hydrogen-bond count by {stat(hb)} per molecule and radial coordination by {stat(coord)}. Thus the angularly selected count falls while the radial count rises in this finite-cutoff model. The largest rigid-distance error is {rigid:.4g}~\\AA. "
    tex += "Density is supplied, not predicted. The small cells, short oxygen displacement record, shifted LJ and missing tail/polarization terms prevent direct identification with long-time bulk transport or reference SPC/E energies.\n"
    tex += r"""\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../benchmarks/results/system-expansion/water.pdf}
\caption{Water angular bonding, radial coordination, oxygen motion and
OO structure. Displacement intervals are pointwise over four seeds; serial
frames are not treated as independent samples.}\end{figure}
\section{Numerical controls and interpretation}
Aluminium and polymer source controls compare 20 NVE steps with matched
LAMMPS inputs. Water compares static atomic forces and energy, with explicit
residuals for mesh differentiation conventions. Analytic potential
derivatives and the FENE minimum supply additional controls. Six larger-cell
single-seed trajectories repeat the physical windows at half timestep.
At both sizes, lower-temperature final states also seed short NVE branches.
Aluminium and polymer energy excursions decrease with timestep refinement.
Water instead retains an energy-conservation floor when changing only the
timestep or mesh.
"""
    tex += f"At the main timestep its original excursions, normalized by initial kinetic energy, are {original[0]['max_energy_excursion_over_initial_kinetic']:.5g} and {original[1]['max_energy_excursion_over_initial_kinetic']:.5g}. A separately fixed spatial study raises $\\alpha$ to 0.6~\\AA$^{{-1}}$, doubles the mesh and uses order five; the excursions become {refined[0]['max_energy_excursion_over_initial_kinetic']:.5g} and {refined[1]['max_energy_excursion_over_initial_kinetic']:.5g}. "
    tex += r"""The sensitivity identifies spatial electrostatic truncation as the
dominant original energy-conservation limitation. Its small-timestep limit
cannot be inferred from mesh refinement alone. The improved settings have
short NVE evidence; no new thermal-ensemble accuracy claim follows.

The three systems show why local and collective observations require
separate sampling checks. Pressure, local bond geometry and angular neighbor
counts show physical temperature responses under the stated protocols,
whereas the original chain-shape contrast depends strongly on preparation.
Source agreement verifies a specified calculation; it does not establish
experimental accuracy or transferability to arbitrary materials.

\section{Data and reproducibility}
The published selection contains all 54 primary/timestep scalar traces and
RDFs, six selected original
coordinate arrays, source inputs, numerical residuals and uncertainty
reports. Its subdirectories retain sixteen polymer continuation traces,
two selected longer coordinate arrays, and all twelve spatial-control energy
traces. Full final checkpoints and unselected coordinates remain local and
can be regenerated by the fixed collectors. Native source hashes and
per-artifact checksums identify the computation. The methods guide gives
commands to rerun simulations and recompute reports from the published CSVs.
Six movies show the actual recorded positions with explicit physical or
reduced time; their display radii and camera do not measure equilibration.
The selection is stored in the source checkout under:
\begin{quote}\small\path{benchmarks/results/system-expansion}\end{quote}

\begin{thebibliography}{9}
\bibitem{al} M. I. Mendelev, M. J. Kramer, C. A. Becker and M. Asta,
Analysis of semi-empirical interatomic potentials appropriate for simulation
of crystalline and liquid Al and Cu, Philosophical Magazine 88, 1723--1750
(2008). DOI: 10.1080/14786430802206482.
\bibitem{kg} K. Kremer and G. S. Grest, Dynamics of entangled linear polymer
melts: A molecular-dynamics simulation, J. Chem. Phys. 92, 5057 (1990).
DOI: 10.1063/1.458541.
\bibitem{water} H. J. C. Berendsen, J. R. Grigera and T. P. Straatsma,
The missing term in effective pair potentials, J. Phys. Chem. 91, 6269--6271
(1987). DOI: 10.1021/j100308a038.
\bibitem{nist} NIST Interatomic Potentials Repository, 2008 Mendelev Al
LAMMPS ipr1 implementation, computed FCC structure properties.
\href{https://www.ctcms.nist.gov/potentials/entry/2008--Mendelev-M-I-Kramer-M-J-Becker-C-A-Asta-M--Al/2008--Mendelev-M-I--Al--LAMMPS--ipr1.html}{Al ipr1 computed properties}.
Accessed December 2026.
\end{thebibliography}
\end{document}
"""
    (ROOT/'paper/system-expansion.tex').write_text(tex)


if __name__ == '__main__':
    main()
