# Absolute-step activation schedules

`ActivationSchedule` gives an immutable soft-core or Gapsys model a saved,
piecewise linear activation path. It covers the pair-activation part of
source `fix adapt/fep` with absolute values (`scale no`), persistent settings
(`reset no`), and optional delayed updates (`after yes`).

```python
from matterweave import ActivationSchedule, SoftCoreLennardJones

pair = SoftCoreLennardJones(epsilon=.2, sigma=1.1, cutoff=3.5)
path = ActivationSchedule(pair,
    points=((0,.2), (4,.8), (7,.4), (12,1.)), every=3, after=False)
activation = path.activation_at(5)  # held value sampled at step 3
current_pair = path.model_at(5)
potentials = [path]
```

Points are `(absolute_step, activation)` rows, beginning at step zero.
Steps increase strictly and fit nonnegative signed 64-bit integers;
activations are finite values in `[0,1]`. One point gives a constant path.
There are at most 65,536 points. Interpolation contracts exact integer and
binary-input rational values before rounding the final activation, retaining
step resolution beyond the exact-integer range of a float.

For `every=N>0`, ordinary updates sample the path at `floor(step/N)*N`.
The sampled activation is held until the next update. With `after=True`
and `N>1`, updates occur at `N+1`, `2*N+1`, and so on, with the initial
value held through step N. For N=1, both choices update every step.
`every=0` holds the path's step-zero value forever. After the final point,
the path holds its final value at subsequent sampling steps. `step_offset`
adds a nonnegative absolute offset to the observation/integration step.

Supported leaves are Beutler LJ 12-6 and class-2 9-6, CHARMM-switched LJ,
cut or screened real-space Coulomb, soft-core Morse, and the three Gapsys
LJ/class-2/Coulomb models. The path's endpoint meaning belongs to its leaf:
Beutler activation zero disables that component; Gapsys activation zero
restores its ordinary interaction. Charges and separate reciprocal terms
retain their configured values.

`RadialMixture`, `PeriodicImages` and `TIP4PCharges` compositions are
supported when their leaves are supported activation models. Every row of
a scheduled typed table receives the same current activation, preserving
all other explicit coefficients, cutoffs and molecular/image graphs.
A projected TIP4P charge component changes its charge kernel; separate LJ
components remain centered at the atoms. This wrapper does not schedule
reciprocal scaling or physical charges, infer coefficient mixing, or select
a subset of type rows. Use the existing explicit charge/perturbation APIs
for those independently configured paths.

Energy, force and cell work use the sampled model at the same current
step. A time-dependent path supplies external parameter work, so its
ordinary mechanical energy generally changes. `energy_perturbation` can
measure a chosen fixed-coordinate parameter change using `model_at` at
the two desired steps. No automatic cumulative work ledger is inferred.
The original model object is never mutated.

Run-file style is `activation_schedule`, with nested `model`, `points`,
`every`, `after` and `step_offset`. Both potential-list and mapping forms
are supported. Put molecular exclusions inside the nested model; top-level
molecular exclusions are rejected for this wrapper. Complete paths are
embedded in checkpoints, including held update phase and unchanged model
coefficients. Protocol stages retain the absolute path clock when changing
timestep or bath, and input files can be deleted before continuation.

## Source references and validation

Manual and implementation were checked at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[fix_adapt_fep.rst](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_adapt_fep.rst),
[fix_adapt_fep.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/fix_adapt_fep.cpp),
and the [FEP pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst).
The sampled pair-activation timing and delayed-update rules match an
uninterrupted source run beginning at step zero. Source mutates and
reinitializes its pair coefficients; native reconstructs a validated model
for the sampled activation.

Source setup resamples its variable at the beginning of each `run`, even
between scheduled update steps. Native keeps the original absolute update
grid across protocols and checkpoints, preserving uninterrupted physical
continuation. An actual split-source-run audit records this distinction.
Coefficient scale factors, reset-at-end behavior, atom diameter/charge
updates, general expressions and K-space scaling are outside this wrapper's
pair-activation scope.

Examples cover [points](../examples/activation_schedule.json),
[bodies](../examples/activation_schedule_body.json),
[primitive images](../examples/activation_schedule_images.json), and
[implicit water with reciprocal composition](../examples/activation_schedule_tip4p.json).
With NumPy installed, run [the example script](../examples/activation_schedule.py)
with `--input` and a new `--out` trajectory path.

```sh
PYTHONPATH=. python3 -m benchmarks.activation_schedule \
  --lmp build/reference-fep/lmp --out /tmp/activation-schedule-results
```

The [saved benchmark](../benchmarks/results/activation-schedule/README.md)
retains actual source trajectories for all nine activation kernels, explicit
typed tables, both cell shapes, constant and nonmonotonic paths, delayed
updates, the split-source setup audit, exact rational interpolation and
complete physical continuation.
