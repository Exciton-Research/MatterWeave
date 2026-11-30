# Flow-aware stochastic temperature validation

Reproduce with NumPy and the unchanged EXTRA-FIX source executable:

```sh
python3 -m benchmarks.flow_stochastic --lmp build/reference-extra/lmp \
  --out /tmp/flow-stochastic-reproduction
```

results.json records the revision, executable hash and measured differences.
The 320 matched zero-bath controls produce 4,160 actual source trajectory
frames across CSVR/CSLD modes, both operation orders, two cells, all/selected
owners, free/Morse forces, two timesteps and x/none remapping. CSVR supports
plain/partial/COM source controls; CSLD COM cases are audited separately.
Independent completed temperature computes avoid cached pre-action values.
Full-precision source inputs/outputs, resolved native inputs and checkpoints
are retained. Positive-temperature random paths are not compared pointwise.

Sixteen independent 100-digit controls check transition energies. Twelve
native conditional-distribution controls each use 2,048 draws across control,
flow strength and subspace. A thirteenth control compares 2,048 actual source
CSVR draws and 2,048 native draws with analytic conditional moments. Fixed
six-standard-error gates use the analytic fourth moment for variance error.

Sixteen separate actual CSLD source audits span eight seeds each for flow-
shifted noise normalization and zero-bath COM drift. Native preserves the
projected-noise energy and old unbiased COM. Source behaviors and their
specific code paths are explained in the feature guide. Audits are separate
from agreement gates and source files/executable are unchanged.

Eighty-four geometry/bath/protocol controls and source-matched cases give
440 exact complete physical continuations, including every kinetic/
rotational energy, cell, pressure and random phase. Five old plain CSVR/CSLD
checkpoints continue byte-for-byte, including chain and protocol metadata.

The source and installed wheel each pass 2,284 tests. The standard-library
run passes with 733 optional-dependency skips. Point/body CLI outputs are
byte-identical per backend; deleted-input continuation preserves the full
physical phase. Current YAML cell geometry and volume were verified.
Eleven historic checkpoints continue exactly. Build hash and checks are
recorded in [validation.json](validation.json).
