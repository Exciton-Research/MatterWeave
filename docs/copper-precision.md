# Independent copper precision confirmation

This registered study addresses three limitations of the published copper
experiments: an inconclusive warm half-window comparison, an inconclusive and
preparation-confounded size comparison, and an unresolved full microscopic
temperature-volume interaction. Registration is a study design, not a result.
The previous observations and their uncertainty remain published unchanged.

The separately registered [native warm-state companion](copper-native-precision.md)
directly tests the package's earlier C half-window question, with sixteen
native/source pairs at 2 fs. It reuses sixteen of this study's new warm parents;
they are not additional independent parents across the combined campaigns.

The collection uses 16 new independent NPT parents per temperature and model,
64 in total. Each runs for 400 ps at 1 fs; its mean lattice length uses
[160,400) ps. Both 864-atom and 2048-atom branches receive fresh FCC
displacements and Maxwell velocities with initial center-of-mass momentum
removed without temperature rescaling. Both sizes use each parent's mean
lattice length per unit cell. This removes the earlier preparation asymmetry.
It remains a two-size sensitivity at matched density, rather than an
extrapolation to infinite size or an independently measured large-cell
equation of state.

All four temperature-volume corners are present at each size and model:
A=(300 K,V300), B=(600 K,V300), C=(600 K,V600), D=(300 K,V600).
AB share cold reference-cell parents; CD share independent warm parents.
The full interaction is I=A-B+C-D. Numeric replica indices never pair cold
and warm parents. Size differences and component differences retain their
common reference-cell parent covariance.

The 576 NVT branches run for 2400 ps at 1 fs. The primary interval is
[800,2400) ps; its equal halves are [800,1600) and [1600,2400) ps.
Potential virials are recorded every 0.05 ps and unstrained coordinates every
5 ps. Each unstrained primary interval therefore contains 32,000 virial
observations and 320 configurations. These are observations within a parent,
not independent replicas. The complete campaign represents 1408 ns of source
dynamics, including NPT preparation.

Mishin Langevin branches include both shear signs at +/-0.005 and zero shear
at every corner and size. Universal3 Langevin branches are unstrained;
their full microscopic interaction can resolve as practically small.
Mishin Nose-Hoover controls cover all four unstrained corners at 864 atoms,
allowing a full interaction comparison between samplers. There is no new
long native trajectory cohort: LAMMPS supplies production dynamics, while
MatterWeave independently evaluates saved energies, potential virials and
curvature. Eight 80-step native/source NPT and Nose-Hoover traces at 1 fs and
exact native checkpoint continuations are required before collection.

The analytic response includes regular curvature, the cutoff-shell term and
the population potential-virial variance at target temperature. Its
microscopic components are D=sum F''(rho)*(rho')^2, R=regular-D, cutoff
boundary, and fluctuation. R includes embedding and pair/geometric terms.
The registered gauge checks do not make these components unique electronic
or phonon mechanisms. Energy and virial derivative routes, Green/second-Piola
responses, finite-strain residuals and cadence diagnostics remain available.

Approximate pointwise Student t15 intervals use 16 parent clusters per
reference temperature. Independent cold/warm variances add, with full
within-parent component covariance. The original +/-0.2 GPa margin is fixed:

- A whole interval inside the margin supports agreement at that margin.
- A whole interval outside the margin resolves a material difference.
- Other comparisons remain inconclusive.
- For I, exclusion of zero resolves a nonzero interaction; an interval that
  includes zero but lies within the margin supports a practically small I.

The prospective interval halfwidth goal is 0.15 GPa. Meeting that precision
goal does not imply equivalence. The planning estimate assumes approximate
inverse-square-root scaling with physical sampling time and parent count;
it is not a guaranteed power calculation. All endpoints, seeds, numerical
increments, cutoff shells and reporting targets are fixed before new
production. Failures and inconclusive outcomes are retained. No parameter
or preferred time window is selected after examining results.

Protocols: `benchmarks/protocols/copper-precision-protocol.json`,
`benchmarks/protocols/copper-precision-analysis-protocol.json`, and
`benchmarks/protocols/copper-precision-planning.json`. The old protocols and inference
helpers are unchanged.

Run from the repository root with NumPy installed and a serial LAMMPS
executable matching the registered SHA-256 (both MANYBODY models required):

```bash
python -m unittest tests.test_copper_precision -v
python -m benchmarks.copper_precision gates --out build/copper-precision-gates \
  --lmp /path/to/registered/lmp --workers 4
python -m benchmarks.copper_precision collect --out build/copper-precision \
  --lmp /path/to/registered/lmp --gates build/copper-precision-gates/results.json \
  --workers 24
```

Commit the collector, protocols and pinned helpers before collection.
The benchmark checkout is nested inside the LAMMPS source tree, so
`../potentials` supplies the two original tables identified by their recorded
hashes. The retained collection pins its actual reference executable by hash.
An independent replication with a different compiled binary needs a separately
committed registration recording that build and the same physical design,
followed by all deterministic gates at the unchanged tolerances. A new build
is not a byte-identical continuation of the retained campaign.
`--resume` accepts only the identical registered environment and verifies
completed case hashes. An incomplete failed case is retained and blocks
silent replacement; inspect it rather than deleting evidence or substituting
a seed. Every original source input, console, checkpoint, initial state,
coordinate series and scalar series is retained locally with hashes.
Public result documentation must identify which raw arrays it distributes.

Analyze completed cases while collection proceeds, then summarize the entire
registered cohort without selecting intermediate outcomes:

```bash
python -m benchmarks.copper_precision_analysis --data build/copper-precision \
  --out build/copper-precision-analysis --workers 4 --watch
```

The analysis verifies the registered inputs and every completed case hash.
It records every configuration check and propagates the full AB/CD and
component covariance. `--resume` requires identical analysis helpers and
protocols. Operational interruptions must preserve the interrupted attempt
and repeat the same input, seed and endpoint; they never justify selecting a
different parent or deleting an unfavorable comparison.

After collection and analysis, independently decode the original printed
compute names and coordinate records, check native final checkpoints where
present, and recompute scalar window means, population variances and parent
intervals using a separate scalar implementation:

```bash
python -m benchmarks.verify_copper_precision main --data build/copper-precision \
  --analysis build/copper-precision-analysis --out build/copper-precision-verification.json \
  --workers 4
python -m benchmarks.verify_copper_precision native --data build/copper-native-precision \
  --analysis build/copper-native-precision-analysis \
  --out build/copper-native-precision-verification.json --workers 4
```

The source decoder maps printed compute names rather than reusing the
producer's column positions. The response check uses scalar sums and a
separate population-variance calculation; parent intervals use independent
Python cold/warm sums rather than the production covariance matrices.
This is independent record/statistical verification, not an independently
implemented MD force field or a calibrated confidence-coverage proof.
`--parents-only` checks just completed reference-cell preparation and cannot
certify the full production cohort.

The independent interval check covers 1,264 main-cohort state and contrast
intervals, including every registered microscopic path, signed-strain and
second-Piola path, size and sampler path, and all 132 scalar diagnostics.
The companion check covers both engines' component/total responses, paired
components and all 13 diagnostics. It does not independently reimplement the
force-field derivatives, every covariance entry or guarded delta-method
shares. Verification receipts bind the exact input environment and analysis
report by hash.
