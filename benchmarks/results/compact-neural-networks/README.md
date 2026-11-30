# Compact neural descriptor validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.compact_neural_network --lmp /path/to/hdnnp/lmp \
  --n2p2 /path/to/n2p2-2.2.0 --out /tmp/compact-neural-networks
python3 -m unittest tests.test_compact_neural_network -v
```

[results.json](results.json) records 24 controls and 72 snapshots through
unchanged serial LAMMPS HDNNP and pinned n2p2 v2.2.0. Model-file hashes
identify the published Anisole, Ethylbenzene and DMABN fits. Six-particle
configurations test numerical evaluation, without claiming physical
accuracy or transferability outside a fit's training domain.

Every published fit runs static/NVE/NVT/selected-axis NPT. Synthetic models
isolate compact types 20/21/22 and all nine subtypes, including polynomial
radial transformations and angular bounds centered at zero. The `p2a`
model also runs all three dynamics modes. Twelve native continuations are
exact; the other twelve checks are snapshot checkpoint round trips.

Maximum absolute differences are 1.43e-14 in position, 9.86e-14 in force,
2.49e-14 in energy, 2.61e-18 in kinetic energy, 3.15e-18 in pressure and
zero in cell entries. The source neighbor radius has a relative 1e-12
margin so data normalization can round-trip its cutoff upward; the
descriptor support itself is unchanged.

Tests compare against independent bump polynomials and triangle geometry,
then check every Cartesian force and six cell-work derivatives. They also
check support endpoints, invalid intervals, embedded run files and exact
selected-axis pressure continuation. Model conventions follow n2p2's
compact/base/core source and the local LAMMPS HDNNP manual/wrapper at
revision `06428256f980b63d014d81b9ad973a6141976a1b`.
[Descriptor definitions](../../../docs/neural-networks.md) and
[import conventions](../../../docs/n2p2-import.md).
