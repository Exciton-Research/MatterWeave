# Fixed-atom DCD validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.dcd_fixed \
  --lmp /path/to/lmp --out benchmarks/results/dcd-fixed
```

Reference LAMMPS revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. The fixed-row layout is additionally checked against the
[VMD reader source](https://www.ks.uiuc.edu/Research/vmd/plugins/doxygen/dcdplugin_8c-source.html),
revision 1.88. See [format rules and limits](../../../docs/dcd-fixed.md).

[results.json](results.json) retains 54 source trajectories and 306 sampled
frames: orthogonal, skew and partly periodic cells; wrapped/unwrapped
coordinates; no, selected and all physically fixed source atoms; and output
intervals 1, 2 and 4. Source emits complete frames. Each is exported through
the native writer in little and big endian, giving 108 native files with
the appropriate fixed-row compression. Source DCD files, inputs, owner
dumps and comparison records remain available.

An independent binary decoder reconstructs complete coordinates from each
native header/index/axis sequence. Package import, independent decoding,
source float32 coordinates and independent ballistic trajectories agree
exactly. Largest unit-cell record difference is 6.939e-18. For nine-frame
four-particle files, all-fixed native output is 68.07 percent of source
file size; a half-fixed output is 82.08 percent. Header/title overhead is
included, so these ratios are specific to these small files.

Eight hand-built fixtures span both byte orders, cell presence, unsorted
free indices and all-fixed rows. Their three complete reconstructed frames
agree exactly with separately constructed coordinates. Six protocol controls
import a compressed frame, remove both input DCD and JSON, and reproduce
remaining NVE/NVT positions, velocities, forces and pressure exactly from a
checkpoint. Fixed records introduce no new physical constraint. Unit tests
add changing cell records, stable yielded snapshots, metadata sorting,
finite/float32 fixed-coordinate rules, unknown IDs, invalid free lists,
truncation and unchanged valid prefixes/default bytes.

The VMD executable and other DCD extension profiles were not executed.
The initial benchmark input with an invalid native style name is retained
as before-native-style.input.json in its control directory.
