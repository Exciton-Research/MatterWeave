# State-constant conditioning controls

The same MBAR equations are solved after subtracting BAR-derived state
constants and restoring the offsets afterward. This is computational
conditioning, introduced after sampling began, with unchanged estimators,
selected frames, counts, tolerances and statistical definitions.

All 32 original pilot profiles agree within 2.6e-12 per particle. The first
two completed unconditioned N256 refined roots agree within 1.9e-13 per
particle. They completed before the sequential analysis was replaced; no
physical replica or outcome was selected or replaced.

`results.json` records the comparisons, solver call diagnostics, input/code
digests and two earlier direct results. `benchmarks/check_fluid_conditioning.py`
contains the same executed pilot-control body, with a shebang and description
added for reproduction:

```sh
python3 -m benchmarks.check_fluid_conditioning > build/conditioning-control.json
```

Analytic nonzero constant-state and unsampled-target controls are in
`devtools/test_scientific_tools.py`. Independent PyMBAR checks always use
unshifted input energies; initialization mismatches in weakly connected
large-system controls are preserved, not made to pass by changing tolerances.
