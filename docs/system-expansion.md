# Aluminium, polymer melts and water

This study measures temperature response in three additional systems:
FCC aluminium with the Mendelev 2008 potential, eight-bead Kremer-Grest melts,
and rigid water with SPC/E parameters. The fixed
[protocol](../benchmarks/system-expansion-protocol.json) defines all seeds,
sizes, windows, comparisons and numerical checks before collection. The
twenty-step cost pilots and initialization pilots are excluded from results.

The completed [results](system-expansion-results.md) include the measured
responses, all window diagnostics, a longer polymer follow-up and a water
electrostatic precision study. The original records remain unchanged.

## Systems and measurements

| System | Sizes | Temperatures | Preparation + sampling | Main observations |
| --- | --- | --- | --- | --- |
| FCC Al | 256, 500 atoms | 300, 600 K | 2 + 6 ps | Energy, fixed-volume pressure, radial distribution |
| Short-chain melt | 64, 512 beads; eight beads per chain | 0.8, 1.2 reduced | 10 + 30 tau | Bond length, squared radius of gyration, end-to-end distance |
| Rigid water | 64, 125 molecules | 300, 350 K | 1 + 3 ps | O-O radial distribution, coordination, hydrogen bonds |

Each temperature/size state has four independent seeds. Temperatures share
the same initial geometry and rescaled random velocities within a seed/size.
Initial velocities have zero mass-weighted center velocity, satisfy rigid
constraints when present, and are rescaled to the specified kinetic
temperature. The three center-translation modes are counted once. The water
temperature additionally excludes its three rigid distance constraints per
molecule. A three-element Nose-Hoover chain controls temperature. All cells
have fixed volume. The density is an input, rather than a predicted result.

Al uses lattice constant 4.04527 A, mass 26.98154 amu, and the exact recorded
`Al_mm.eam.fs` bytes. The kinetic calculation uses A, ps and eV, with masses
converted by 1.0364269e-4 and kB = 8.617343e-5 eV/K. Al pressure is a
constant-volume thermal response, rather than a zero-pressure expansion
measurement. A separate 13-volume, zero-temperature energy scan estimates
the equilibrium lattice and bulk modulus.

Polymer melts have number density 0.85 and unit mass, epsilon and sigma.
Nonbonded WCA interactions are cut and energy-shifted at 2^(1/6) sigma.
FENE bonds use K = 30, maximum extension 1.5 sigma, and their own bonded
WCA core. Directly bonded beads are excluded from the nonbonded term;
second and third neighbors retain full weight. Initial chains follow a
nearest-neighbor path through a cubic lattice. Chain coordinates are
unwrapped through their consecutive minimum-image bonds before measuring
shape. These are short-chain melts, rather than entangled long polymers.

Water uses O/H masses 15.9994/1.008 amu, charges -0.8476/+0.4238 e,
O-O sigma = 3.166 A and epsilon = 0.1553 kcal/mol, OH = 1 A and
HOH = arccos(-1/3). RATTLE holds the three pair distances per molecule.
Density is 1 g/cm3. The model uses an energy-shifted 6 A O-O LJ cutoff,
no LJ tail, and PPPM electrostatics (alpha 0.4/A, order 4, meshes 16^3
and 20^3, analytic differentiation). Intramolecular Coulomb and LJ
interactions are excluded. Coulomb scaling is 14.3996454784255 eV A/e^2.
The constant SPC/E polarization energy is omitted. These choices define
the studied finite-cutoff Hamiltonian; its energies and pressures should
not be compared directly with unshifted, tail-corrected bulk SPC/E data.

Coordination counts O neighbors within 3.5 A. A directed hydrogen bond
requires O-O < 3.5 A and donor OH within 30 degrees of donor-to-acceptor OO.
Each directed bond is counted once, then divided by molecule count.
Water motion uses oxygen displacement. The reported final displacement
starts at the beginning of the sampling window; no diffusion coefficient
is fitted. Native coordinates are unwrapped during integration.

## Comparisons and uncertainty

Scalar observations are saved every 20 main-timestep steps. The primary
window includes its start and excludes its end. Early/late comparisons use
the two equal halves of that same window. Radial distributions count
unordered pairs and normalize by N(N-1)/2 and spherical shell volume.
The common radius within each family stays below half the smaller cell.

The independent statistical unit is the seed, rather than a frame, bead
or molecule. Four-parent means use pointwise Student t intervals with
three degrees of freedom. Temperature differences pair the parent means.
Size differences use the independent-group standard error with the same
conservative t multiplier. These exploratory intervals have no multiple
comparison correction. A window difference interval containing zero does
not establish equilibration or practical equivalence.

One seed at each larger-cell temperature is repeated with half the timestep
and the same physical windows. At each size, the lower-temperature final
state seeds two short NVE branches, at the main and half timesteps. These
are numerical diagnostics, rather than additional independent parents.
Water's final low-temperature states also undergo mesh doubling.
Matched LAMMPS checks use 20 NVE steps for Al/polymer and static energy
and atomic forces for water. A static water force comparison does not
establish matching rigid-water dynamics.

## Reproduction

The collectors require the engine's array extra; regenerating figures also
requires Matplotlib. These source-checkout tools are not installed as engine
runtime commands. Supply LAMMPS's `Al_mm.eam.fs` with SHA256
`6c9b9351a06ee7986ac54266485f5bc759c1f82f1fba5cfc860ad97caba163b5`.
The collector checks this hash. Run from the engine checkout, selecting new
output directories:

```bash
python -m benchmarks.system_studies --out build/system-expansion/production \
  --al-potential /path/to/lammps/potentials/Al_mm.eam.fs --workers 4
python -m benchmarks.system_study_controls \
  --production build/system-expansion/production \
  --out build/system-expansion/controls --lmp /path/to/lmp \
  --al-potential /path/to/lammps/potentials/Al_mm.eam.fs
python -m unittest tests.test_system_studies -v
```

The exact table is available in the
[pinned LAMMPS source](https://raw.githubusercontent.com/lammps/lammps/06428256f980b63d014d81b9ad973a6141976a1b/potentials/Al_mm.eam.fs).
The corresponding reference source revision is
`06428256f980b63d014d81b9ad973a6141976a1b`.

The original polymer chain-shape window differences motivated a separately
fixed follow-up. Its sixteen exact continuations run from 40 to 240 tau,
with primary window [160,240), without adding independent parents. The
water energy-conservation floor motivated a separately fixed comparison
of timestep, mesh and Ewald split settings. Run these into new directories
after the original campaign:

```bash
python -m benchmarks.polymer_relaxation \
  --production build/system-expansion/production \
  --out build/system-expansion/polymer-relaxation --workers 4
python -m benchmarks.water_spatial \
  --production build/system-expansion/production \
  --out build/system-expansion/water-spatial
```

Their [polymer protocol](../benchmarks/polymer-relaxation-protocol.json) and
[water protocol](../benchmarks/water-spatial-protocol.json) are preserved
alongside the original protocol. The follow-up observations are dependent
on the original parents. In particular, the later 512-bead, higher-temperature
gyration window difference still excludes zero. The refined water settings
have short NVE evidence, rather than a new thermal-ensemble study.

The local reference needs the MOLECULE and KSPACE packages. Per-case output
retains scalar CSVs, RDF CSVs, sampled full-precision coordinates, complete
final checkpoints, model/program hashes and timing. Completed output is
reused only after checking the protocol and every raw artifact checksum.
An incomplete directory is retained for diagnosis and is never overwritten.

The numerical conventions follow the LAMMPS
[FENE manual](https://docs.lammps.org/bond_fene.html) and `bond_fene.cpp`,
[SPC manual](https://docs.lammps.org/Howto_spc.html), `pair_lj_cut_coul_long.cpp`,
`pppm.cpp` and `fix_rattle.cpp`. LAMMPS's analytic PPPM self-force correction,
erfc approximation and rounded metal Coulomb constant differ slightly from
the energy-gradient mesh used here; report the residual rather than claiming
identical mesh forces. The Al table and reference provenance are described by
[NIST](https://www.ctcms.nist.gov/potentials/entry/2008--Mendelev-M-I-Kramer-M-J-Becker-C-A-Asta-M--Al/).

References: Mendelev, Kramer, Becker and Asta, *Philosophical Magazine*
88, 1723-1750 (2008), DOI: 10.1080/14786430802206482;
Kremer and Grest, *J. Chem. Phys.* 92, 5057 (1990), DOI: 10.1063/1.458541;
Berendsen, Grigera and Straatsma, *J. Phys. Chem.* 91, 6269-6271 (1987),
DOI: 10.1021/j100308a038.
