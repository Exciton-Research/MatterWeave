# YAML trajectory export validation

Reproduce with NumPy and the unchanged EXTRA-DUMP source executable:

```sh
python3 -m benchmarks.yaml_export --lmp build/reference-extra/lmp \
  --out /tmp/yaml-export-reproduction
```

results.json records the source revision and executable hash. Raw source
inputs, complete YAML streams and native physical checkpoints are archived.

Thirty-two matched source cases provide 416 trajectory frames. They cross
orthogonal/tilted cells, open/periodic boundaries, ballistic/interacting
Morse dynamics, optional thermo and optional time/unit observations. Native
JSON flow documents and source block/flow documents are parsed independently;
creator differs intentionally. All numeric owner, box, time and thermo fields
are compared. Nonzero forces and energies prevent empty-column agreement.
Independent 100-digit ballistic checks cover the sixteen free-motion cases.

Nine native NVE/NVT/NPT controls cross point, sphere and ellipsoid geometry.
Physical owner fields, orientations, torques and changing cells are checked
against complete runtime frames. Two deleted-input protocols retain every
snapshot, including duplicate boundary steps, and check four checkpoint
locations each. All 49 complete physical continuations are exact.

Native output is a YAML 1.2 document stream using JSON flow mappings;
source uses its own block/flow text layout. This benchmark compares parsed
schema and physical values, not byte identity between the two producers.
CLI and source/wheel validation are recorded beside the raw artifacts.

Maximum source errors are 8.882e-16 in owner fields and 3.331e-16 in
thermo observations; box/time observations agree exactly. Scalar body
snapshots do not store torque, so CLI cross-backend comparisons check
common available columns and verify extra array torque values are zero
for the chosen central-force body fixture. Per-backend source/wheel files
are byte-identical.

Source and installed-wheel suites passed all 2,226 tests in 511.821 s
and 487.512 s. Standard-library validation passed in 81.777 s with 712
NumPy-dependent skips. Four focused tests, eleven historic checkpoints,
deleted-input CLI continuations, both examples, style and parent whitespace
passed.
