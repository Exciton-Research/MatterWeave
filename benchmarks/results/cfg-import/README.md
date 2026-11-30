# Extended CFG import validation

Reproduce from the package root with NumPy and the unchanged source build:

```sh
python3 -m benchmarks.cfg_import --lmp build/reference-active/lmp \
  --out /tmp/cfg-import-reproduction
```

results.json records the source revision and executable hash. This command
recreates all source CFG trajectories and native exports through the finished
implementations; it does not depend on a preexisting export archive.

Sixteen matched source cases provide 208 actual source frames and 208 native
exports. All 416 snapshots are imported through read_cfg. Source controls
cross orthogonal/tilted cells, wrapped/unwrapped display coordinates,
explicit/default labels and numeric auxiliary columns. An independent
100-digit matrix product checks every imported position. IDs, masses and
numeric reference columns match serialized values exactly. Absent fields
retain documented defaults; no lost image flags or source type distinctions
are guessed from rendering placeholders.

Four direct/run-file controls cross point/body geometry and both display
modes. Nonzero stored reference forces remain metadata while the selected
zero-pair model produces zero simulation force. The CFG and JSON inputs
are unavailable before physical runs and saved continuation. Two further
deleted-input protocols check four interior/boundary locations each.
All 32 complete physical checkpoint continuations are exact, including the
16 baseline export continuations and 16 imported controls.

Source's default cell-header and fixed-six-decimal mass precision limits
what a reader can recover. These controls preserve source output as written
and compare geometry against its actual serialized values. They do not
claim source read_dump can import CFG; this reader implements the source
extended CFG output grammar with documented restrictions.
CLI/source/wheel validation is recorded beside the raw artifacts.

All imported geometry controls agree with the 100-digit matrix oracle
within 2.221e-15. The source and installed-wheel suites each passed all
2,222 tests (397.463 s and 397.729 s). Standard-library validation passed
in 69.421 s with 711 NumPy-dependent skips. Five focused tests, eleven
historic checkpoints, deleted-input CLI continuations, examples, style
and parent whitespace passed.
