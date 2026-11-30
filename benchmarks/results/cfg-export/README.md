# AtomEye CFG export validation

Reproduce from the package root with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.cfg_export --lmp build/reference-active/lmp \
  --out /tmp/cfg-export-reproduction
```

results.json records the source revision and executable hash. Source inputs,
all source/native CFG snapshots and complete checkpoints remain archived.

Sixteen matched source cases provide 208 trajectory frames. They cross
orthogonal/tilted cells, wrapped/unwrapped display coordinates, explicit or
default labels, and optional auxiliary columns. Source filenames use steps;
native filenames use output ordinals. Both are compared by snapshot index.
These controls use ballistic zero-pair dynamics so coordinate and metadata
precision can be compared directly. Masses and all auxiliary fields agree
exactly; maximum fractional-coordinate error is 5.552e-15. A separate
100-digit triangular-cell calculation checks every native configuration.

Twelve independent geometry controls include fully, doubly and singly
periodic cells and negative/multiple-cell coordinates. Nine native
NVE/NVT/NPT controls cross point, sphere and ellipsoid geometry; all exported
force, charge, shape, orientation, rotation and current-cell fields are
checked against physical frames. Two deleted-input protocols retain all
snapshots, including duplicate boundary steps, and check four checkpoint
locations each. All 33 complete physical continuations are exact.

Native printed precision exceeds source's fixed-six-decimal mass and
default cell-header precision; the selected source controls use exactly
representable printed masses/cells. The source tenfold unwrapped display
expansion is matched. Default C labels are rendering placeholders, not
inferred chemical identity. CFG does not replace a physical checkpoint.
CLI/wheel results and package-wide validation are recorded beside raw data.

The source and installed-wheel suites passed all 2,217 tests in 402.705 s
and 403.535 s. Standard-library validation passed in 71.858 s with 710
NumPy-dependent skips. Six focused tests, eleven historic checkpoints,
CLI continuations, both examples, style and parent whitespace passed.
