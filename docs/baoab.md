# BAOAB Langevin integration

BAOABIntegrator advances fixed-cell point particles with a half force kick
(B), half coordinate drift (A), full Ornstein-Uhlenbeck bath (O), second half
drift (A), new force evaluation and final half kick (B). This differs from
the two half baths surrounding Verlet in the FFL and GLE algorithms.

```python
from matterweave import BAOABIntegrator

integrator = BAOABIntegrator(
    temperature=.1, damping_time=.03, seed=271828, zero=True)
```

Pass it as integrator to array_md.periodic_md. Run-file integrator style
baoab selects NumPy automatically. It performs complete integration, so
no separate NVE integrator or second bath is needed. particles selects
zero-based owner rows for both physical integration and the bath; unselected
coordinates and velocities remain fixed. An empty selection skips unused
target and noise calculations. Missing selected rows fail at step zero.

## Bath and momentum projection

For a selected particle with mass m, the bath first samples

    c = exp(-dt/damping_time)
    noise = sqrt((1-c*c)*T/m)*Normal(0,I)
    candidate = c*v + noise

Temperature T is native thermal energy with k_B=1. It must be nonnegative;
damping_time and integer seed must be positive. The three Gaussian components
are independent before momentum projection. The force kicks use dt*F/(2*m)
and the two drifts each use dt*v/2. Native post-drift coordinate operations
run after the second drift and before the new force evaluation. Scheduled
end operations retain their normal placement after the final kick.

With zero=True, the bath subtracts the mass-weighted noise mean from every
selected candidate:

    correction = sum(m_i*noise_i)/sum(m_i)
    v_i' = c*v_i + noise_i - correction

This removes net injected random momentum. Existing momentum still damps by
c, and physical forces can change it. Unequal masses require the mass-weighted
mean above. The noise covariance between owners i,j in one Cartesian axis is
T*(1-c*c)*(delta_ij/m_i-1/M), where M is the selected total mass. Consequently
projected noise is correlated and has three fewer independent components.
No extra temperature correction is applied. A single selected owner with
zero=True receives no noise, but still damps and draws its three Gaussians.
The native single-owner calculation avoids forming a canceled amplitude.

## Target clocks and portable random state

Both the source and native BAOAB bath use the target at the destination step
n. This is distinct from the n-1 clock in FFL and GLE. Fixed targets,
final_temperature/ramp_steps ramps and native step expressions with parameters
are supported. start_step sets the target origin; step_offset translates the
engine clock. Protocols maintain the absolute clock across stages and use
the current stage's dt for all coefficients.

Native draws three Gaussians per selected row per MD step in row/component
order, including at zero T and for the single-owner projection. Python Random
state, cached Gaussian, completed-step count and heat are retained in the
portable phase matterweave.baoab-v1. A completed state has half=0; an internal
midpoint has half=1 and cannot be used as a restart. Same-seed BAOAB stages
carry the stream and heat while parameters change. A new seed resets the
stream, step count and heat. Leaving and later re-entering BAOAB begins a
new integration segment. Empty groups leave the random stream unchanged.

Native checkpoints reconstruct this integrator without the input file and
retain velocity-dependent force caches and embedded protocol progress.
Ordinary coordinate output does not save the random phase. Generic user
CustomIntegrator callbacks still require their original functions.

## Physical heat and numerical scope

baoab_heat(frame) returns cumulative physical kinetic energy removed by the
O step, after any momentum projection. Heating gives a negative value. It
uses actual stored velocities before and after the bath and excludes physical
kicks, charge baths and explicit end operations. For free particles K+heat is
constant to rounding; conservative forces retain the usual splitting error.
External work needs separate accounting. No automatic extended-energy column
is supplied for this integration method.

The consulted source tallies kinetic energy before its momentum correction.
With zero=True this can disagree with the actual bath energy change. The
native heat deliberately includes the correction. The benchmark isolates
this difference with one initially resting owner: corrected motion stays zero,
but source heat reports a nonzero energy transfer. Native motion and heat
both remain zero.

Exponential complements retain small dt/damping_time, and dimensional
products combine before rounding. Noise projection, kick/drift products and
heat differences use exact component products. Required noise amplitudes,
output coordinates/velocities and cumulative heat must fit the finite range.
max_atoms defaults to one million. This is a fixed-cell point path: radii,
quaternion bodies, RATTLE and simultaneous NVT/NPT or another Langevin bath
are rejected. Dynamic source groups, rRESPA and distributed execution are not
represented. Selected rows have fixed membership in native runs.

## Input, references and validation

```json
{"integrator": {"style": "baoab", "temperature": 0.01,
                "damping_time": 0.03, "seed": 271828, "zero": true}}
```

See the [input](../examples/baoab.json) and
[trajectory/heat runner](../examples/baoab.py). Its three owners give an odd
number of Gaussian draws per step; odd completed steps retain a cached
Gaussian that must survive a checkpoint.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_baoab.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_baoab.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_baoab.h). Splitting order, mass-weighted
noise projection, selected integration and destination-step target follow
source. Source uses Marsaglia while native uses Python Random, so warm paths
are checked by their probability laws. Native restart additionally saves
the complete random phase; source saves its cumulative energy tally.

The [benchmark](../benchmarks/baoab.py) and
[raw results](../benchmarks/results/baoab/results.json) include 128 matched
cold trajectories (1152 frames), twenty-four independent 100-digit recurrence
and closed-solution checks, eight 2048-owner Gaussian controls, native force/
charge/coordinate controls and deleted-input protocols. Gaussian moment bounds
account for correlations from momentum projection. A separate source/native
ramp comparison isolates the target clock using shared random numbers within
each backend. Actual source heat and dimensional-underflow audits are reported
separately from matched trajectories. Complete random/heat/physical checkpoints
are checked throughout.
