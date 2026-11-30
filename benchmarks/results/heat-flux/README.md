# Heat-current contraction validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.heat_flux \
  --lmp /path/to/lmp --out benchmarks/results/heat-flux
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. Runtime controls use the unchanged reference with CORESHELL,
MOLECULE and KSPACE enabled; heat/flux and both stress computes are core
styles. See [definitions and references](../../../docs/heat-flux.md).

[results.json](results.json) retains 800 matched controls and 2944 source
frames, three separate numerical audits, forty independent checks and
twelve exact native ensemble continuations. Largest error divided by max(1,abs(native)) is 4.441e-16; the
100-digit checks have largest absolute error 7.106e-15. Raw source decks, full-style
data, screens, owner dumps, global currents and native particle fields
are retained.

Static controls hold two snapshots; NVE controls compare nine frames.
Models are ideal gas, shifted LJ, LJ plus harmonic bonds, and LJ plus
harmonic angles. The benchmark independently constructs native particle
potential energies and stress from evaluated interaction forces/energies:
equal pair/bond shares, equal angular shares for symmetric stress, or
individual geometric-centroid force moments for nine-component stress.
Those fields are compared directly with source per-particle output before
comparing heat current. Both automatic and explicitly supplied kinetic
energy paths, virial-only/full stress, full/partial/empty groups, boosts,
tilted/unwrapped coordinates and planar systems are checked.

Planar native trajectories remain at z=vz=0 in a height-8 cell to satisfy
the three-dimensional pair engine's cutoff guard; source dimension=2 uses
z bounds [-.5,.5]. The extensive fields and currents agree. Explicit
normalization volume 64 checks the source planar slab convention without
claiming the two cell volumes are equal. Additional metal-unit controls
use source mvv2e=1.0364269e-4 and nktv2p=1.6021765e6, with supplied kinetic
energies and explicit inverse pressure conversion. Comparisons of stress
fields are made in energy units.

Thirty-six 100-digit contractions check signed particle energies,
six/nine-component stresses, explicit/automatic kinetic energies and
scalar/cell volumes. Closed checks cover ideal-gas current, the independent
LJ two-body heat-current formula, and normalization when unscaled current
or the product of cell lengths cannot fit. Source energy/current fields
are not used as the native particle decomposition.

Three separate source audits have finite particle energy/stress inputs.
Adding KE=1.4e308 to PE=5e307 overflows before multiplying opposite owner
velocities, giving source NaNs while native total and convective current
cancel to zero. A sequential running sum over three owners overflows
although the final native current is finite. Sixteen individually
underflowed convective contributions sum to a nonzero native subnormal
current. Raw output is unchanged; nonfinite source JSON entries are
strings. These audits do not enter matched statistics.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations recompute
physical LJ/angular particle fields and extensive/normalized heat currents
exactly. Unit tests separately cover all matrix entries, fixed-field
continuation, input bounds, zero velocities, velocity reversal, shape/order
independence, signed overflow cancellation and collective subnormal sums.
The public function consumes explicit particle fields; this benchmark's
small-system decomposition helpers are not a general per-atom force-engine
interface or a thermal-conductivity estimator.
