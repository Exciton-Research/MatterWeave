# Temperature response beyond copper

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
study. The [study report](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/system-expansion.pdf) develops the physical
interpretation and its limits.

## Aluminium: heating raises pressure at fixed volume

For the Mendelev 2008 Al potential, a 13-volume zero-temperature energy scan
gives lattice constant 4.0452749 A, potential energy
-3.4106831 eV/atom and fitted bulk modulus
79.8836 GPa. The maximum cubic-fit energy residual is
3.18e-05 eV/atom. NIST's displayed
model values are 4.0453 A and -3.4107 eV/atom. This is a comparison with the
same potential, rather than an independent experimental validation.

Heating the 500-atom fixed cell from 300 to 600 K raises mean pressure by
**1.5085 [1.4937, 1.5234] GPa**. The fixed reference lattice prevents thermal
expansion, so heating produces additional compressive pressure. The 256-atom
cell is retained as a size comparison. Neither run measures a zero-pressure
thermal expansion coefficient.

![Aluminium equation of state, energy and thermal pressure](../benchmarks/results/system-expansion/aluminium.png)

## Polymer melts: bond response and chain relaxation differ

The eight-bead Kremer-Grest chains have density 0.85, WCA repulsion and
FENE connectivity. The larger-cell mean bond-length increase on heating from
0.8 to 1.2 is **0.0019281 [0.0017451, 0.0021112] sigma** in the original window. The local bond
potential has its analytic minimum at
0.96089720 sigma; a finite-temperature
mean bond length need not equal that minimum.

The original 10-40 tau large-cell squared gyration radii are
2.1022 [2.0228, 2.1816] and 1.8598 [1.7755, 1.9442] sigma^2 at the two temperatures.
Their late-minus-early differences exclude zero at both temperatures. Those
short-window temperature and size differences therefore cannot be assigned
solely to equilibrium chain conformation.

The separately fixed continuation retains the original thermostat phase and
extends all sixteen polymer parents from 40 to 240 tau. All sixteen boundary
coordinate arrays match their original final positions bit for bit. In its
160-240 tau primary window the larger-cell means are
**1.6838 [1.6201, 1.7474] and 1.6661 [1.6518, 1.6803] sigma^2**. The original and longer
observations are both retained. The later size and window intervals appear
below; an interval containing zero is not proof of practical equivalence.
At 512 beads and temperature 1.2, the later window difference remains
-0.053252 [-0.094034, -0.01247] sigma^2. Complete chain-shape equilibration is therefore
not established by this follow-up.

![Longer chain relaxation and later-window comparisons](../benchmarks/results/system-expansion/polymer-relaxation/relaxation.png)

## Water: angular bonding weakens on heating

At fixed input density 1 g/cm3, the 125-molecule cell loses
**-0.09334 [-0.11313, -0.073551] directed hydrogen bonds per molecule** on heating from 300 to
350 K. Its O coordination within 3.5 A increases by **0.15028 [0.02101, 0.27955]**.
Heating thus reduces the angularly selected hydrogen-bond count while
increasing this radial neighbor count in the specified finite-cutoff model.
The 64-molecule state provides the second size. The maximum observed rigid
distance error across all primary runs is 8.165e-11 A.

These are 1-4 ps observations with energy-shifted 6 A LJ and no LJ tail.
The model omits the constant SPC/E polarization energy. Density was supplied,
and the oxygen displacements cover only three picoseconds; no equilibrium
density or long-time diffusion coefficient is claimed.

![Water hydrogen bonds, coordination, motion and radial distributions](../benchmarks/results/system-expansion/water.png)

The original water NVE excursion divided by initial kinetic energy is
0.008512 and
0.0067731 at the two sizes.
Halving the timestep or doubling only the mesh leaves a similar floor.
The registered spatial follow-up instead increases alpha from 0.4/A to
0.6/A, doubles the mesh and uses order five. At the original timestep the
excursions fall to **8.0166e-05
and 6.8363e-05**. This identifies
spatial electrostatic settings as the dominant original energy-conservation
limitation; a small timestep alone did not resolve it. The refined settings
have short NVE evidence here, rather than a new thermal-ensemble study.

## Every primary window diagnostic

These are late-minus-early parent differences. The full machine-readable
reports retain every measured observable, all size comparisons and all six
single-seed timestep repeats.

| Original system / particles | Temperature | Observable | Late minus early, 95% interval |
| --- | --- | --- | --- |
| aluminium / 256 | 300 | pressure (GPa) | 0.037275 [0.018752, 0.055799] |
| aluminium / 256 | 600 | pressure (GPa) | 0.010875 [-0.06985, 0.0916] |
| aluminium / 500 | 300 | pressure (GPa) | 0.0035294 [-0.024957, 0.032016] |
| aluminium / 500 | 600 | pressure (GPa) | 0.016905 [-0.0022392, 0.036048] |
| polymer / 64 | 0.8 | Rg^2 (sigma^2) | 0.067138 [-0.043921, 0.1782] |
| polymer / 64 | 1.2 | Rg^2 (sigma^2) | 0.04086 [-0.080772, 0.16249] |
| polymer / 512 | 0.8 | Rg^2 (sigma^2) | -0.41766 [-0.52802, -0.30731] |
| polymer / 512 | 1.2 | Rg^2 (sigma^2) | -0.25169 [-0.28683, -0.21654] |
| water / 192 | 300 | hydrogen bonds / molecule | -0.0013021 [-0.025059, 0.022455] |
| water / 192 | 350 | hydrogen bonds / molecule | 0.0061458 [-0.056104, 0.068395] |
| water / 375 | 300 | hydrogen bonds / molecule | 0.021507 [-0.012114, 0.055127] |
| water / 375 | 350 | hydrogen bonds / molecule | 0.00050667 [-0.028981, 0.029995] |

| Longer polymer / beads | Temperature | Rg^2 late minus early | Large-minus-small Rg^2 |
| --- | --- | --- | --- |
| 64 | 0.8 | -0.16556 [-0.38551, 0.054388] | 0.0093754 [-0.13822, 0.15697] |
| 64 | 1.2 | 0.06676 [-0.13685, 0.27037] | -0.011867 [-0.19314, 0.1694] |
| 512 | 0.8 | 0.055237 [-0.072158, 0.18263] | 0.0093754 [-0.13822, 0.15697] |
| 512 | 1.2 | -0.053252 [-0.094034, -0.01247] | -0.011867 [-0.19314, 0.1694] |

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
python -m benchmarks.analyze_system_studies \
  --data benchmarks/results/system-expansion --out build/system-expansion/reanalysis
python -m benchmarks.polymer_relaxation \
  --analyze benchmarks/results/system-expansion/polymer-relaxation \
  --out build/system-expansion/polymer-reanalysis
```

These finite-cell results broaden the measured model families. They do not
establish phase diagrams, arbitrary material transferability, entangled-polymer
dynamics, a bulk-water transport limit or experimental accuracy.
