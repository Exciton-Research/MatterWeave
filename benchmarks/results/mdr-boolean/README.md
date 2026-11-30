# Boolean MDR boundary validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. [Geometry, memory and source conventions](../../../docs/mdr-boolean.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.mdr_boolean \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/mdr-boolean
```

[results.json](results.json) records 168 matched controls and 16968 frames.
Ten configurations cover two-plane intersections, exposed branches of a
two-sphere union, a curved intersection, a spherical exclusion, nested
unions/intersections, a block and a capped cylinder. Fixed and independently
translating leaves span both damping laws, both tangential laws and zero
or nonzero adhesion. All begin with a gap and develop actual contact and
radius growth. Every matched comparison uses the unchanged source binary.

The first 160 controls use the complete original Boolean operation.
Eight rotating two-plane controls use equivalent separate exposed source
planes with unit axes; native retains the original Boolean tree. These
are labeled individually. They avoid the source's redundant rotating-child
forward transform, without decomposing a union or exposing hidden faces.
All controls satisfy the 1e-8 bound for forces, positions, velocities,
spin, torques, radii, pressure and particle properties.
Maximum force and particle-property errors are 1.200e-12 and 5.008e-14.
Positions agree exactly and radius differences are at most 1.111e-16.

The separate original-Boolean rotation audit has a maximum force mismatch
of .001114703. It does not increase the matched-frame total. Native applies
the rigid pose once; the pinned source Boolean code applies a child forward
transform again after the child's Region::surface already transformed the
contact. The earlier zero-angle-keyword setup and initial rotating-Boolean
comparison are preserved under before-zero-angle-source-setup and
before-rotating-source-isolation. They are not counted as matched controls.

Six independent Simpson integrations of distributed elastic springs check
two exposed perpendicular flats and a single exposed spherical branch at
three overlaps. The largest independent force error is 7.106e-14.
Tests also check hidden-face history clearing, stable nested paths and
exact union/internal-surface exclusion. A history slot
belongs to a potential leaf face even while that face is hidden.

There are 189 exact continuations: all 168 matrix runs, twenty additional
active NVT/Langevin trajectories and a deleted-input two-stage NVE/NVT
protocol with 82 emitted frames. The protocol checkpoint precedes the
stage change and preserves forces, torques, radii, all contact memory,
pose phase and pressure. Inputs, screens, owner/property dumps and native
checkpoints are retained. No parent LAMMPS source was changed.

These controls do not claim exact closest-point contact at convex Boolean
junctions, outside Boolean MDR operations, whole-tree outer motion,
deforming surfaces or distributed execution. The scope is exposed
supported primitive faces in fully nonperiodic cells.
