# Flow temperature and snapshot rescaling validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.flow_thermal --lmp build/reference-active/lmp \
  --out /tmp/flow-thermal-reproduction
```

results.json records the revision, executable hash and measured differences.
The 384 distinct matched controls produce 576 actual source observations,
across eight gradients, two cells, all/selected owners, primary/translated
coordinates, plain/partial/COM internal temperature and optional bias-preserving
velocity scale. True axial rates initialize source h_rate for these zero-step
measurements; no trajectory integration or finite-step source flow equivalence
is assumed. Full-precision inputs, outputs and snapshot observation records
are retained.

Ninety-six independent 100-digit controls check thermal moments and rescaled
velocities. Two numerical range controls check origin/cell-rate cancellation
and finite streaming after fractional coordinate overflow. The first includes
an actual source nonfinite-result audit with positive thermal DOF: exact
midpoint streaming is zero and native thermal observations remain finite.
This extension is separate from ordinary source agreement gates. KOKKOS/EFF
bias expressions were inspected; source files and executable are unchanged.

Twenty-one native geometry/bath/protocol controls produce 261 flow thermal
observations and 30 exact complete checkpoint continuations. They include
pressure output on/off and deleted original protocol inputs. Unit checks
cover immutable snapshot metadata, inactive axes, one-pass selections,
finite-body observations and public exports. Earlier zero-step engineering-
rate fixture probes remain in build; the finished source controls use true
axial rates as described above.

Source and installed-wheel suites passed all 2,274 tests in 402.521 s and
402.290 s. Standard-library tests passed in 71.879 s with 729 optional skips.
Thirty-six related tests, five flow thermal checks, eleven historic checkpoints,
five legacy continuations and point/body source/wheel snapshot preparation
and complete CLI round trips passed. Current cell/volume/aspect, preserved
metadata, public cell/helper exports and legacy callables were verified.
validation.json records the shared installed wheel hash.
