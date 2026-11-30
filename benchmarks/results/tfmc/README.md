# Force-biased Monte Carlo validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.tfmc --lmp /path/to/lmp \
  --out /tmp/tfmc-reproduction
```

reference.json records the parent revision, executable hash and required MC
and MOLECULE packages. Parent source was unchanged. Raw inputs, full-precision
source dumps, screen output, native input archives and complete checkpoints
are retained beside results.json.

Eight stochastic source/native controls use 4096 owners each, crossing two
displacement bounds, two temperatures and two sets of nonzero force biases.
Each control contains four masses and three coordinate samples. Source and
native have different random generators; individual trajectories are not
compared pointwise. Analytic mean, second and fourth moments determine
predefined six-standard-error bounds. The empirical CDF is checked against
the analytic CDF using the Dvoretzky-Kiefer-Wolfowitz bound with failure
probability 1e-6 per sample control. Reused seeds across parameter controls
are not independent replications. These checks validate the component proposal
law, not arbitrary finite-displacement ensemble accuracy.

Twenty-four geometric corrections cross two cells, full/partial groups,
three COM axis selections and rotation on/off. Each source/native correction
is checked against a separate 100-digit mass center/inertia calculation using
that backend's own raw proposal. Largest absolute position discrepancies are
1.333e-15 for source and 8.882e-16 for native. The full-rank controls avoid the
intentional difference in rank-deficient inertia thresholds. Twenty-four
additional eight-iteration independent Decimal recurrences cross zero,
moderate and strong force bias, mass scales, COM correction and rotation.
They check both positions and the complete rejection/draw count. Imposed-force
projection cases test geometry only; they do not claim detailed balance for
externally forced projected ensembles.

Ten native controls exercise springs, Morse interactions, velocity-dependent
active forces, static charge minimization with recentering, and deleted-input
carry/reseed protocols. Four 500-digit controls cover zero bias, tiny bias,
bias beyond floating-point range and extreme mass scaling.

Four actual source numerical audits remain separate from ordinary agreement
controls. Zero and tiny force bias produce 0/0 acceptance in source; the
first unbiased uniform proposal is accepted instead of the triangular
zero-bias law. Overflowing positive exponentials likewise accept unbiased
uniform proposals instead of the one-sided high-bias limit. A mass ratio
that underflows before the fourth root freezes a heavy source owner; native
retains its representable displacement. Source dumps and predefined moment
and CDF checks document the actual behavior rather than inferring it solely
from source expressions.

All fifty complete native physical/random/attempt checkpoint continuations
are exact. The consulted source tfMC fix does not save its random state;
portable exact continuation is a native extension. Velocities remain stored
and unchanged, and dt does not enter proposals. Iterations do not represent
molecular-dynamics time. CLI verification and package-wide results are recorded
in cli/verification.json and validation.json.

All 2159 source tests passed in 445.446 seconds and all 2159 installed-wheel
tests passed in 470.399 seconds. The standard-library suite passed in
68.996 seconds with 693 NumPy-dependent skips. All 168 focused tests,
eleven historical checkpoint cases, example execution, scoped style and
parent repository whitespace checks passed. CLI automatic/explicit NumPy
and installed-wheel CSV/extended XYZ bytes agree exactly. Iteration 13
continues to iteration 16 with exact complete proposal/random/physical state.
