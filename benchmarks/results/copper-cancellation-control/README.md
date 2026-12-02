# Tiny-increment cancellation on earlier configurations

This control reexamines all four configurations selected by the earlier
`copper-curvature-diagnostic` study, at all seven of its original increments.
It uses the new termwise-energy and conjugate-virial derivatives and regular
analytic EAM curvature. Every result and original configuration hash is in
`results.json`. The earlier native and source bulk-energy values are retained.

At h=1e-6 all four configurations have zero cutoff crossings. Conjugate-virial
curvature agrees with regular analytic curvature, while the earlier
bulk-energy differences can remain inaccurate. For the warm initial state,
regular and virial estimates are 66.551349 GPa, compared with earlier native
65.773214 and source 65.863267 GPa. Agreement between two energy calculations
does not certify a tiny second difference. Per-term accumulation reduces,
but does not eliminate, cancellation in double-precision energy terms.

The complete control includes all four selected states, not only this example.
Their original selection was post hoc; this calculation is a numerical
diagnosis, not a new independent material ensemble or a calibrated error bound.
It adds no MD or source energy evaluations and does not add tiny increments to
the fresh cohort's prospective derivative set.

Reproduce into a new output directory with NumPy and the identified original
potential files available beside the checkout:

```bash
python -m benchmarks.copper_cancellation_control \
  --out build/copper-cancellation-reanalysis
```

The original scalar source energies and selection remain unchanged under
`../copper-curvature-diagnostic/` and `../copper-response/`.
