# General triclinic custom dumps

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.general_dump --lmp /path/to/lmp --out /tmp/general-dump
python3 -m unittest tests.test_general_dump -v
```

[results.json](results.json) records 16 unchanged source dumps, including
their general data files/scripts, two nontrivial rotations, nonzero origins,
point/ellipsoid state and all four coordinate conventions. The serial
reference is revision `06428256f980b63d014d81b9ad973a6141976a1b` with ASPHERE.
Independent rotated input coordinates and vectors specify the expected
canonical state. Source native vector columns are general-frame values;
computed quaternion/shape columns remain restricted-frame values.

Maximum position difference is 3.19e-13 for source scaled-unwrapped output,
whose image-offset arithmetic loses low fractional bits. Other positions
agree within 5.33e-15. Maximum velocity, cell, basis rotation, angular
momentum and orientation-matrix differences are 1.74e-17, 3.56e-15,
4.45e-16, 2.36e-16 and 4.45e-16, respectively. Source density-to-mass
conversion differs by at most 4.45e-16.

Native energy/force/work evaluations of parsed and analytic expected states
differ by at most 1.05e-16/2.21e-16/2.59e-16. These are functional checks
on imported states, separate from source force comparisons. All 16
checkpoints continue exactly; NPZ files are included.
[Frame and quaternion conventions](../../../docs/general-dump.md).
