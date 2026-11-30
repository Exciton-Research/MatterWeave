# Scalar heat-exchange validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.heat_exchange \
  --lmp /path/to/lmp --out benchmarks/results/heat-exchange
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/heat-exchange.md).

[results.json](results.json) retains 1561 matched controls and 7346 source
frames, nine separate audits, forty independent checks and twelve exact
native ensemble continuations. Largest source error divided by
max(1,abs(native)) is 3.701e-16 across velocity scales, positions and
translational velocities. Raw inputs, particle data, full-precision dumps,
screens, source scales and complete native events remain available.

The matrix covers point/sphere/body/mixed particles, orthogonal/skew and
unwrapped coordinates, whole/subset groups, no/block/sphere/moving regions,
two/three dimensions, intervals one/three, scalar heating/cooling/zero
rates and evaluated equal-style rates. Snapshot controls isolate the heat
impulse without integration. The 384 driven trajectories contain thirteen
frames each, with shifted LJ forces, center integration and repeated heat
events; finite-body rotation is outside those source comparisons. Source
planar boxes have unit height; native planar dynamics use height eight to
satisfy their pair-cutoff guard. No different-volume pressures are compared.
One matched tiny-heat control verifies exact inactivity when scale is one.

Thirty-six random 100-digit formulas have largest absolute discrepancy
7.994e-15. A closed moving reservoir starts with center (2,1,0), thermal
energy one and receives three units: its scale is exactly two, final
velocities are (4,1,0)/(0,1,0), and momentum is unchanged exactly. Complete
cooling retains the center exactly. Ten impulses at rate +/-.1, interval
three and dt .01 match the linear thermal-energy ramp within 3.109e-15.
Their archived bound follows ten rounds of velocity precision, selected
mass and maximum relative speed; measured and requested heats are recorded
separately rather than assuming exact addition after velocity rounding.

Separate audits retain source failure from laboratory-kinetic-energy
subtraction about a 2**30 velocity boost, energy-ratio overflow, total-mass
overflow, raw-square overflow and rate*interval overflow before dt. Native
finite dimensional results survive each case. Other audits retain zero
heat at zero motion producing source NaNs, an open source block matching
all owners rather than volume membership, and source rejection of empty
group/region selections even for zero heat. Native zero heat returns the
original State. Nonfinite source JSON values are strings. The total-mass
audit retains unrepresentable-rate-in.run/screen.txt from an earlier
rejected setup; the final audit uses finite rate and dt=1.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories reproduce the
same selected snapshot heat impulse and diagnostics after exact binary
continuation. Event configuration is supplied by the caller; these checks
do not install or checkpoint a trajectory heat scheduler. KOKKOS was
inspected but not executed. Atom-style heat fields and eHEX coordinate
corrections are not part of this scalar feature.
