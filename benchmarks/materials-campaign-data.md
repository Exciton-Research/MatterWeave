# Fresh-material campaign evidence

This dataset accompanies `docs/materials-campaign-results.md` and
`paper/materials-campaign.pdf`. It retains 92 thermal trajectories: 16
argon-scaled fluid, 16 silicon, 16 NaCl, 28 refined water and 16 fresh
eight-bead polymer trajectories. Each state has four independent seed groups.
Temperature and cutoff branches share preparations; they are not additional
independent replicas. The original system-expansion evidence is separate.

Each case directory contains its scalar trace, averaged radial distribution
and summary with source hashes. Every hot-stage trace is included. Five
selected coordinate histories support the recorded movies. Ten complete
first-seed, lower-temperature checkpoints, one for each family/size, support
direct numerical-control reruns. All checkpoints and other coordinate
histories also remain in the local production directory and can be
regenerated with the fixed collection command.
NPT coordinates are compressed LAMMPS dumps with an instantaneous cell for
every frame. Fixed-cell coordinates are NumPy arrays with positions, steps,
types, cell lengths and the compatibility field `elapsed_ps`. Polymer values
in that field are reduced tau; the case summary declares this unit explicitly.

The collection `protocol.json`, `analysis-protocol.json`, `reference.json`
and `environment.json` record settings, references, the analysis amendment,
producer hashes and all native-module hashes. The analysis amendment retains
the originally declared independent-group size interval and adds a paired-seed
sensitivity interval. The envelope of both supports each size decision.
It was fixed during collection before examining the size contrasts.

Scalar units are eV, A, ps and amu for physical models. Pressure is eV/A^3
(`1 eV/A^3 = 1602176.634 bar`); mass density is g/cm3. Argon also reports
reduced pressure and potential energy. Polymer uses unit sigma, epsilon,
mass and tau, reduced temperature and number density. Water energy is per
atom, while its directed hydrogen-bond count and O coordination are per
molecule. NaCl potential energy is per ion, not per neutral NaCl molecule;
the analytic Madelung record explicitly uses energy per ion pair.

Case means use `warm <= time < end`. Coordinate movies include the final
endpoint. MSD has one origin at the start of the primary window, with affine
cell dilation removed for NPT and oxygen centers used for water. It is not a
fitted diffusion coefficient. RDFs have finite-particle pair normalization.
All reported pointwise 95% intervals use four seed groups, not frames.

The five family JSON reports contain all states, measured temperatures,
early/late differences, paired temperature/cutoff contrasts, size sensitivity
intervals and every declared practical decision. All 22 comparisons remain:
eight argon-reference, ten water cutoff/size and four polymer window/size
checks. Their margins were fixed before collection. Outcomes can be
`within_margin`, `beyond_margin` or `inconclusive`; zero inclusion alone is
not practical equivalence. The intervals have no multiplicity correction.

`controls/` retains matched source inputs, data, console output, numerical
NVE traces, static scans and analytic controls. The matched branches reset
integration and bath states identically in both engines; they are not new
independent thermal parents. Reference dumps used to calculate the residuals
remain local; source inputs regenerate them. Each numerical report retains
the actual residuals and its guard outcome. The silicon parameter file is
identified by SHA256 and a pinned public source URL in the methods guide.
Absolute paths in original source inputs record the original local setup;
the driver creates new inputs for the supplied potential location.

All four original salt source-force checks exceed their fixed bound at
36^3/48^3 meshes. Those failures are retained. The separately registered
`controls/salt-refinement` doubles the meshes at the same endpoints and
reuses the original numerical bounds. Its short controls add no independent
parents and do not replace the original thermal salt trajectories or density
statistics. The original and refined outcomes remain separate in every
verification receipt and in the scientific report.

Recompute all seed statistics and figures from this repository root:

```bash
python -m benchmarks.analyze_materials_campaign \
  --data benchmarks/results/materials-campaign \
  --out build/materials-campaign/reanalysis
```

Use a separate output directory. Collection and numerical-control commands
are in `docs/materials-campaign.md`. Report generation is:

```bash
python paper/generate_materials_campaign.py
tectonic -X compile --keep-logs paper/materials-campaign.tex
python paper/verify_materials_campaign.py
```

The PDF verifier also requires the published movie receipts and PyMuPDF.
For direct numerical-control reruns, use
`--production benchmarks/results/materials-campaign` with a new output
directory. Supply the pinned silicon potential and a compatible local
LAMMPS executable, as in the methods guide.
The analysis verification manifest checks data integrity and recomputation;
it does not assert that every practical comparison passed. Numerical source
agreement does not establish universal force-field accuracy. Physical
references, calibration context and finite-window temperature limitations
are retained separately in the results and scientific report.
