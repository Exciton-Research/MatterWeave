# Constant velocity-gradient flow validation

Reproduce with NumPy and the unchanged source executable:

```sh
python3 -m benchmarks.cell_flow --lmp build/reference-active/lmp \
  --out /tmp/cell-flow-reproduction
```

results.json records the revision, executable hash and measured differences.
The 192 distinct ordinary controls provide 2,496 actual source frames across
six flow choices, two initial geometries, x/none remapping, all/selected owners,
free/Morse forces and two timesteps. These source-compatible subfamilies use
pure shear, pure axial stretching with initial yz=0, and compatible mixed
flows. General mixed-flow source split integration is not a finite-step
reference for native exact matrix propagation.

Thirty-two independent closed-form 100-digit cell/affine maps and an extreme
small-increment control check the law. Unit checks cover equal/repeated/
distinct axial rates, finite large shear, large compensated exponentials and
exact cancellation of otherwise overflowing terms. Eighteen geometry/bath/
pressure controls and three deleted-input variable-dt protocols provide 222
exact complete physical continuations.

Ten additional actual source equation audits use five decreasing timesteps
with initial yz=0/.1. Source first-half use of h_rate[5] includes an unwanted
axial-stretch contribution to xz when yz is nonzero. Native matches the
independent analytic flow exactly after final floating conversion; source
xz error per time approaches the predicted nonzero cross term. Full cell
errors also record ordinary source split-integration error. The feature guide
explains the equation and inspected KOKKOS/deform-pressure delegates. Source
files and executable are unchanged. Audits remain separate from agreement
gates; all actual source inputs and full-precision outputs are retained.

Source and installed-wheel suites passed all 2,269 tests in 414.523 s and
413.657 s. Standard-library tests passed in 71.718 s with 728 optional skips.
Thirty-three deformation checks, the five final flow tests, eleven historic
checkpoints, five legacy continuations and complete source/wheel CLI checks
passed. validation.json records the installed wheel hash.
