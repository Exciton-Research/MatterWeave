# Weighted neural descriptor validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.weighted_neural_network --lmp /path/to/hdnnp/lmp \
  --out /tmp/weighted-neural-networks
python3 -m unittest tests.test_weighted_neural_network -v
```

[results.json](results.json) records 21 direct HDNNP controls, 33 snapshots,
three exact dynamic continuations and eighteen snapshot round trips.
Every synthetic model contains all five weighted families (12/13/23/24/25),
H/O species, an aliased H type, a NULL type, nontrivial scaling, normalized
data, element-specific layer widths and length/energy conversion.
The controls isolate all nine global cutoffs and all nine compact subtypes.

The unchanged serial reference uses LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` and pinned n2p2 v2.2.0.
Source aliases use canonical physical species; NULL uses a zero overlay.
Source neighbor search includes the small cutoff rounding margin from the
[compact benchmark](../compact-neural-networks/README.md).

Independent tests sum atomic-number-weighted descriptors directly from
triangle geometry and bump polynomials, then apply source scaling, dense
layers and data normalization manually. All five scaling modes and neuron
normalization on/off match the converted native network. Cartesian force
and cell-work derivatives, ignored particles and deletion of the original
model before exact NVT continuation are also checked.

[Import and representation conventions](../../../docs/n2p2-import.md).
