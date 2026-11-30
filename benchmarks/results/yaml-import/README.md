# Source-schema YAML import validation

Reproduce with NumPy and the unchanged EXTRA-DUMP source executable:

```sh
python3 -m benchmarks.yaml_import --lmp build/reference-extra/lmp \
  --out /tmp/yaml-import-reproduction
```

results.json records the source revision and executable hash. The command
recreates source/native trajectories through the finished exporters and
imports them through the finished reader; no prior export archive is needed.

Thirty-two matched cases provide 416 actual source frames and 416 native
counterparts, crossing cell/boundary choices, free/Morse motion and optional
thermo/time/unit observations. Nine native point/sphere/body ensemble streams
and two protocols add 99 snapshots. All 931 snapshots are independently
checked against 100-digit cell calculations and serialized physical fields.
All numeric/string reference columns and thermo observations match the file
values exactly. IDs, boundaries, box geometry and timestep metadata are checked.

Eight direct/run-file controls select initial and later point/sphere/body
frames, including nonzero stored reference force. Those forces remain
metadata while the selected zero-pair model computes fresh zero forces.
Original YAML/JSON paths are unavailable before runs and continuation. Two
further deleted-input protocols check four interior/boundary locations each.
All 73 complete physical checkpoint continuations are exact: 49 producer
controls and 24 imported controls.

The reader accepts the documented source block/flow and native JSON-flow
schema, without interpreting arbitrary YAML tags/anchors/aliases. It reuses
the established native custom-dump physical conversion. This is snapshot
initialization, not reconstruction of hidden source integrator state.
CLI and full source/wheel validation are recorded beside raw artifacts.

All selected geometry and physical-column oracle comparisons matched
exactly for these serialized controls. Source and installed-wheel suites
passed all 2,231 tests in 533.785 s and 531.875 s. Standard-library validation
passed in 76.002 s with 713 NumPy-dependent skips. Five focused tests, eleven
historic checkpoints, deleted-input CLI continuations, both examples, style
and parent whitespace passed. Scalar/NumPy CLI checks compare common
available fields; the extra array torque fields are zero in the fixture.
