# Flow-aware deterministic temperature control validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.flow_temperature_control --lmp build/reference-active/lmp \
  --out /tmp/flow-temperature-control-reproduction
```

results.json records the revision, executable hash and measured differences.
The 768 matched controls produce 9,984 actual source trajectory frames across
scheduled rescaling/Berendsen modes, both cell/temperature orders, two initial
cells, all/selected owners, plain/partial/COM temperature, free/Morse forces,
two timesteps, constant/ramped targets and position remap x/none. Full-precision
source inputs/outputs, resolved native inputs and checkpoints are retained.
Completed source temperatures use a separate compute, avoiding the integration
temperature's cached pre-action value. General mixed axial/shear source
integration is excluded as explained in the constant-flow guide.

Forty-eight independent 100-digit action-law controls check effective
thermal temperature, factor and restored velocities. Eighty-four native
geometry/bath/protocol controls cover pressure observation on/off and deleted-
input variable-dt protocols. All 888 complete physical continuations are exact,
including every kinetic/rotational energy, cell, pressure and force phase.
Five old plain temperature-rescaling/Berendsen checkpoints and their energy,
chain and protocol metadata continue byte-for-byte with no bias provider.

The final benchmark was rerun after correcting the sphere energy-scalar
representation of the new control. Initial source/fixture probes and the
first interrupted benchmark remain in build. The finished results use direct
source length/tilt thermo fields and strict complete physical comparisons.

Source and installed-wheel suites passed all 2,279 tests in 473.353 s and
469.376 s. Standard-library tests passed in 82.015 s with 731 optional skips.
Thirty-one related checks, five focused tests, eleven historic checkpoints,
five old plain-control continuations and complete source/wheel CLI checks
passed. CLI captures both nested models and reports current cell/volume/aspect.
The final wheel hash and strict energy/clock/region checks are recorded in
validation.json.
