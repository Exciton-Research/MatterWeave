# General triclinic data input

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.general_data --lmp /path/to/lmp --out /tmp/general-data
python3 -m unittest tests.test_general_data -v
```

[results.json](results.json) records 20 unchanged source controls: eight
native atom styles and mixed point/body flags under two rotations, plus
two default-header cases. General input files, source scripts, restricted
source output and native checkpoints are included. The serial source is
revision `06428256f980b63d014d81b9ad973a6141976a1b` with ASPHERE/MOLECULE.
Native general input is compared to source-restricted data through the
established restricted reader, and analytic input positions provide another
independent reference. Molecular topology and explicit images are retained.

Maximum source position/velocity/cell differences are 1.78e-15, 8.68e-18
and 2.06e-15. Masses match exactly. Spin and orientation-matrix differences
are below 1.67e-16 and 5.56e-16; kinetic-energy difference is 1.78e-15.
Analytic position error is below 1.78e-15. Native energy/force/work
evaluations of the two imported states differ by at most
8.33e-17/1.39e-16/1.67e-16. These functional measurements are separate
from source force comparisons. All 20 continuations are exact.
[Coordinate and quaternion conventions](../../../docs/general-data.md).
