# Third-generation COMB validation

Reproduce from MatterWeave with NumPy and a serial LAMMPS executable
containing MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/comb3.py --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/comb3
```

Reference: unchanged LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`. The complete unchanged
512-record `ffield.comb3` and 24299-record `lib.comb3` are retained at
this directory's root. Their SHA256 hashes and Python/NumPy versions
appear in [results.json](results.json). Every source deck retains physical
data, dump and relative coefficient paths. Relative library symlinks make
individual decks portable within the archived directory layout.

The 27 fixed-charge controls cover all eight pure elements with neutral
and charged dimers, four metal oxides, water, ammonia, methane, a nonplanar
carbon environment, oxygenated carbon, coordination-dependent titanium
core charges and carbon dispersion. Four systems provide 384 source-energy
probes for Cartesian, charge and all nine affine derivatives. Eight
independent one-dimensional source-energy searches use 544 samples and
cover neutral/charged Cu/O, Ti/O, C/H and O/H minima within the fitted
charge-shape domains. Nine NVE/NVT/NPT source trajectories provide 81
matched frames. In total, 964 portable source inputs are retained.

Source energies use independent three-point interpolation of electrostatic
and dispersion tables and a point-force shift that is absent from the
written pair energy. The benchmark independently accounts those differences
against the selected native conservative convention. Raw values and force
differences remain visible in each comparison and derivative record.

| Check | Observed maximum absolute difference |
| --- | ---: |
| Corrected source fixed-state energy | 8.55e-9 |
| Native finite-difference derivative | 7.50e-7 |
| Corrected source finite-difference derivative | 5.90e-7 |
| Source-energy minimum charge | 1.68e-8 |
| Source-energy minimum energy | 7.55e-14 |
| Matched nuclear trajectory force | 7.17e-8 |
| Matched nuclear trajectory pressure | 1.59e-12 |

The finite-step derivative comparison includes piecewise linear angular
lookups near knots. Closed-form isolated four-body torsion energies and
rotation forces agree within `7e-18`. Four adiabatic timestep refinements
approach factors of four (`3.9905..4.0599` at the recorded small drifts).
All 48 additional point/sphere/body NVE/NVT/NPT/Langevin continuations and
all nine source-control continuations are exact. Source nuclear controls
use explicit metal mass/temperature/pressure conversions, full 3N temperature,
MTK-off pressure and a fixed origin.

The 57 archived checkpoints use ZIP compression to reduce repeated library
data. Every saved NPY member was verified byte-identical before and after
compression, and compressed body/NPT and source-trajectory restarts were run.

The titanium coordination audit preserves a raw source force difference
`0.195632`, while independent corrected source-energy derivatives agree
with native forces within `5.1e-10`. The source omits parts of the
coordination-dependent core-charge chain rule. Native forces follow the
complete energy. Source library derivative interpolation and clamp/snap
conventions can also differ from direct differentiation of the energy.
No source changes were made to hide these differences.

Unit tests separately cover an analytic nonlinear atomic minimum and soft
barriers, finite Slater/core limits, library polynomial derivatives,
fixed/relaxed gradients, aliases, exclusions, fixed charge groups, all
finite-particle nuclear ensembles, ChargeDynamics, ScheduledCharges and
ReactivePolarization, and a protocol resumed after deleting both files.
These numerical controls do not establish predictive accuracy of a fitted
material or an unfinished parameter mixture. See
[equations, source differences and units](../../../docs/comb3.md).
