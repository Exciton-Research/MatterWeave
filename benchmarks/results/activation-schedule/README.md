# Activation path validation

Reproduce from the package root with NumPy installed:

```sh
PYTHONPATH=. python3 -m benchmarks.activation_schedule \
  --lmp build/reference-fep/lmp --out /tmp/activation-schedule-results
```

The unchanged FEP/MOLECULE/KSPACE executable uses source revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Its hash, Python/NumPy versions,
all case results and original inputs are in [results.json](results.json).
Observed errors and counts are in [summary.json](summary.json).

There are 234 matched source controls and 3,042 frames, split equally between
orthogonal and tilted cells. All nine supported soft-core/Gapsys kernels
follow an explicit nonmonotonic path and a zero-to-one linear path, sampled
once, every step, or every three steps, with and without delayed updates.
Eighteen additional explicit typed-table trajectories preserve their
coefficients while sharing the activation path. Source screened real-space
Coulomb uses its polynomial erfc approximation; those small differences
are retained in the raw error metrics.

An actual split-source-run audit saves both step-five energies. Source
setup resamples its variable between scheduled updates; native retains the
uninterrupted absolute update grid. Ninety-six independent exact rational
controls include integer steps beyond float's exact-integer range.

Forty-two native controls exercise points, spheres and bodies, deterministic
and stochastic baths, pressure options and saved protocol phases. All
294 physical checkpoint comparisons are exact. Unit checks additionally
cover projected TIP4P kernels, image/table wrappers, independent pair laws,
spatial derivatives and deleted-input protocols. Original models are never
mutated, and saved checkpoints embed the full future activation path.

Source and installed wheel each pass all 2,379 tests. The standard-library
run passes with 757 optional-dependency skips. Ten older Morse/TIP4P checkpoints
and eleven historic checkpoints continue exactly. Point/body CLI output
preserves deleted-input continuation and exact source/installed bytes per
backend. All 307 package modules match source, wheel and installation.
Artifact hashes and final checks are in [validation.json](validation.json).

Image and implicit-water CLI compositions also preserve exact deleted-input
continuation and source/installed output bytes. Five older Morse and five
older TIP4P checkpoints remain byte-exact in all physical arrays, energies,
pressure and settings. The [enumerable workflow](workflow/source.json)
matches weighted FEP to the exact partition sum within about 1.1e-16; its
source and installed output is identical. Logs are saved in
[validation-logs](validation-logs).
