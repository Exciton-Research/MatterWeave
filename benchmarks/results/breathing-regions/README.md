# Variable-radius boundary validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [radius, work and source conventions](../../../docs/breathing-regions.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.breathing_regions \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/breathing-regions
```

[results.json](results.json) records 231 unchanged-source controls and
21351 matched frames. Eleven geometries include inside/outside spheres,
inside/outside open cylinders along all three axes, and three capped
cylinders. Maximum MDR force/property differences are 4.932e-12/4.473e-12;
conservative force/energy differences are 1.777e-15/2.845e-16.
The 176 radius-only MDR controls span linear/oscillating
radius changes, both damping laws, both tangential laws and zero/nonzero
adhesion. Twenty-two further MDR controls combine breathing with rigid
translation or rotation. Each MDR path starts with a gap and develops
actual contact and particle radius growth. Thirty-three conservative
controls cover harmonic, LJ93 and Morse walls.

Source radius-only inputs explicitly include a zero-angle rotation. This
initializes the contact-coordinate array used by source shape velocity.
Source rotating cylinders turn around their own axes, avoiding the source's
global-axis component suppression after a transverse rotation. The separate
transverse-cylinder audit retains the original mismatch, 8.111e-5 in force,
and is excluded from matched counts. Earlier no-rotation pilots used
uninitialized source contact coordinates and are retained only as failed
setups. Earlier benchmark setup/axis selections remain under before-*.
None of these require a source patch.

Thirty-three exact rational radius-difference checks and sixty-six
independent integrations of distributed elastic foundation springs execute
the finished variable-radius implementation. The latter cover three
overlaps and two nonzero steps for all eleven primitive configurations.
The largest independent force error is 2.843e-13; rational velocity checks
agree exactly.
Tests additionally check conservative driving work by independent energy
differences, transformed cylindrical normals and fixed-cap velocities.

There are 254 exact continuations: all 231 matched controls, twenty-two
additional active NVT/Langevin Boolean-wall trajectories and a deleted-input
two-stage NVE/NVT protocol. The protocol emits 82 frames and retains radius
parameters, raw shape/rigid clocks, particle radii, contact history, spin,
forces and pressure across the stage transition. Inputs, source screens,
owner/property dumps, native checkpoints and aggregate results are retained.

General center/cap deformation, outside Boolean MDR operations, new convex
Boolean junction contact surfaces and distributed/accelerated execution
are outside these controls.
