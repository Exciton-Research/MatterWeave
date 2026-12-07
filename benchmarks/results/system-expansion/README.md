# Additional-system scientific studies

Completed native simulations of FCC aluminium, eight-bead polymer melts and
rigid water with SPC/E parameters. See the
[scientific results](../../../docs/system-expansion-results.md),
[complete methods](../../../docs/system-expansion.md) and
[study report](../../../paper/system-expansion.pdf).

The original fixed protocol contains 48 independent parents: three families,
two sizes, two temperatures and four seeds. Six additional larger-cell runs
repeat one seed at half timestep. Every parent/timestep directory retains its
scalar CSV, RDF CSV and summary. Six selected original directories also retain
full-precision sampled coordinate arrays. All other coordinate arrays and all
final checkpoints remain in the local collection and can be regenerated.
Summary artifact hashes identify those local files as well as the published
selection; a hash entry does not imply that every raw file is distributed.

- [Protocol](protocol.json), [environment and native source hashes](environment.json).
- [Aluminium observations and contrasts](aluminium.json),
  [polymer observations and contrasts](polymer.json),
  [water observations and contrasts](water.json).
- [Original numerical controls](controls/results.json) and
  [energy-volume scan](controls/aluminium-eos.csv). Source control folders
  retain their exact input, initial data and stdout. Twelve NVE CSVs retain
  energy traces. Source dump files remain local.
- [Original analysis verification](verification.json).
- [Longer polymer protocol](polymer-relaxation/protocol.json),
  [results](polymer-relaxation/results.json) and
  [continuity and analysis verification](polymer-relaxation/verification.json).
  Sixteen exact continuations share the sixteen original polymer parents.
  Their complete scalar traces and two selected coordinate arrays are included.
- [Water spatial protocol](water-spatial/protocol.json),
  [results](water-spatial/results.json) and
  [trace verification](water-spatial/verification.json).
  Twelve diagnostic branches reuse two existing lower-temperature states.
  They compare timestep, mesh and Ewald split settings, without new thermal
  sampling or additional independent parents.
- [Current WebGL movies and GIFs](../../../docs/media/system-expansion/README.md).

## Reading the observations

Al and water scalar energy is eV per particle, with three particles per water
molecule. Their pressure is eV/A^3; multiply by 160.2176634 for GPa. Polymer
scalars use reduced epsilon, sigma, mass and time. Water hydrogen bonds count
directed donor-to-acceptor pairs once, divided by molecule count. Coordinate
arrays retain the historical `elapsed_ps` field name; polymer values are
explicitly reduced time in tau, as declared in the protocol and movie plan.

The original sampling windows are Al [2,8) ps, polymer [10,40) tau and water
[1,4) ps. The later polymer window is [160,240) tau. Replicate uncertainty
comes from four seeds, not frames or molecules. Temperature contrasts pair
the seed means. Size contrasts use independent-group standard errors and
the conservative t(3) multiplier. Every interval is exploratory and pointwise.
The complete original and later polymer window differences remain available;
the later 512-bead, higher-temperature gyration difference still excludes zero.
No chain-shape equilibration or size equivalence is asserted.

The original water NVE error floor is spatial: halving timestep or changing
only the mesh does not resolve it. Increasing alpha to 0.6/A with mesh
32^3/40^3 and order five lowers the short-run energy excursion by about two
orders of magnitude. These refined settings have NVE evidence, not a new
thermal-ensemble dataset. The shifted 6 A LJ, missing tail/polarization terms,
small cells and short windows also prevent direct bulk SPC/E certification.

## Recompute

From an engine source checkout with NumPy and Matplotlib installed:

```bash
python -m benchmarks.analyze_system_studies \
  --data benchmarks/results/system-expansion --out build/additional-reanalysis
python -m benchmarks.polymer_relaxation \
  --analyze benchmarks/results/system-expansion/polymer-relaxation \
  --out build/additional-polymer-reanalysis
```

The original analyzer recomputes every parent mean and early/late difference
from the retained scalar traces, checking their recorded hashes. The polymer
analyzer does the same for all sixteen longer traces. Fresh reanalysis
reports match the original result JSONs exactly. The methods guide provides
commands for recollecting every simulation and all numerical controls.
