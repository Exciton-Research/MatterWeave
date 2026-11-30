# Direct trained n2p2 import validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.n2p2_import --lmp /path/to/hdnnp/lmp \
  --n2p2 /path/to/n2p2-2.2.0 --out /tmp/n2p2-import
python3 -m unittest tests.test_n2p2 -v
```

The reference is serial LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, 13 Nov 2026, built with
MOLECULE and ML-HDNNP using the standard CMake n2p2 v2.2.0 download.
The verified archive SHA256 is
`4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef`.

[results.json](results.json) records 49 controls and 121 snapshots.
Four published water fits and Cu2S run static/NVE/NVT/NPT controls; a
water alias/NULL/unit-conversion case gives six published-model setups.
There are 18 exact dynamic continuations and 31 exact snapshot round trips.
Twenty-five synthetic controls isolate all nine cutoffs, all ten
activations, five scaling modes, neuron normalization and an inner plateau.

Maximum absolute differences are 1.07e-14 in position, 2.76e-14 in force,
4.62e-14 in energy, 6.51e-19 in kinetic energy, 7.90e-19 in pressure,
and exactly zero in cell entries. This establishes numerical agreement
for those configurations, not predictive accuracy or transferability of
an isolated configuration outside a fit's training domain.

n2p2 v2.2.0's alias restriction is handled by canonical source element
types with identical physical species/masses/coordinates. A zero overlay
supplies source NULL pair coefficients. All inputs retain full 3N
temperature, and selected pressure controls disable MTK in both engines.

Published model files are identified by hashes in the results; the runner
creates their native checkpoints locally. Archived [synthetic-models](synthetic-models/)
and synthetic snapshot checkpoints contain the small explicit test models.
Tests also independently verify descriptor ordering, scaling/unit formulas,
aliases, ignored centers, weight metadata, derivatives, malformed-file
rejection and protocol continuation after deleting every original file.
[Reader conventions and model scope](../../../docs/n2p2-import.md).
