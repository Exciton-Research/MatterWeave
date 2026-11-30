# Spatial kinetic profile validation archive

Reproduce with NumPy and serial LAMMPS containing MOLECULE and RIGID:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.profile_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/profile-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/profile-kinetics.md).

[results.json](results.json) retains 1160 matched controls, 2316 static
source frames, 35 independent checks and twelve exact native continuations.
Ordinary profiles run one step without integration and retain two frames;
four composed deformation controls use run zero and retain one frame each.
Raw data, decks, source output and full native profile metadata remain
available. Counts match exactly. Error records compare global temperatures,
six kinetic components and, for ordinary profiles, all per-bin temperatures
and the scalar from the source out-bin compute.
The largest matched error divided by max(1,abs(native)) is 1.735e-17;
the largest independent moment/temperature discrepancy is 6.94e-18.

Controls cover all eight streaming masks, one bin and every slab/pencil/
brick bin style, default and explicit zero extra degrees, selected and empty
groups, empty spatial bins, unequal masses, skew and unwrapped coordinates.
Actual source SHAKE fixes verify constraint degrees and their fractional
bin distribution. Deformation controls remove an affine field before local
flow averaging and check the resulting global scalar and tensor.

Independent checks use literal 100-digit cell fractions, per-bin mass
means, thermal tensors and global/per-bin temperature formulas. Occupied
bins check both energy and temperature normalization identities. Individual
bin energies and the global trace round independently; the energy identity
allows two ulps of the global energy, with an observed maximum of one ulp.
Independent tensor values are checked separately against the 100-digit
equations. Empty-bin global normalization follows the source's configured
bin count and can differ from a normalization using only occupied bins.

Twelve point/sphere/body trajectories in NVE, NVT, NPT and Langevin preserve
every bin assignment, field, thermal velocity, energy, degree count and
temperature exactly after midpoint continuation. Their prescribed affine
observation field does not change the integrated trajectory dynamics.
