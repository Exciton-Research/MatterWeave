# Prony-series Langevin dynamics

PronyLangevinIntegrator implements the auxiliary-force GLD scheme of source
fix gld. A positive Prony series represents a memory kernel without retaining
the full velocity trajectory:

    Gamma(t) = sum(c_k/tau_k * exp(-t/tau_k))

```python
from matterweave import PronyLangevinIntegrator

integrator = PronyLangevinIntegrator(
    temperature=.1, terms=((.5,.3), (1.2,.7)), seed=271828,
    frozen=False, zero=True)
```

Pass it as integrator to array_md.periodic_md. Run-file style prony_langevin
selects NumPy automatically. It performs complete integration; no additional
NVE integrator or heat bath is needed. Weight c_k is nonnegative and has
native mass/time units; tau_k is a positive native time. Temperature is
nonnegative native thermal energy with k_B=1, and seed is a positive integer.

## Auxiliary force and update

Each owner stores one three-component auxiliary force S_k per term. With
h=dt/2 and held physical force F, the scheme applies

    v_half = v + h*(F_old + sum(S_k))/m
    x_new = x + dt*v_half
    theta_k = exp(-dt/tau_k)
    S_k_new = theta_k*S_k - (1-theta_k)*c_k*v_half + eta_k*xi_k
    eta_k = sqrt(2*T*c_k/dt)*(1-theta_k)
    v_new = v_half + h*(F_new + sum(S_k_new))/m

Native coordinate operations run after drift and before fresh physical force
evaluation. Auxiliary forces are advanced using the drift velocity. Scheduled
end operations retain their normal placement after the final kick. Saved
velocity-dependent physical forces retain their actual integration-phase
meaning.

Frame.forces contains the physical force evaluation, excluding the separately
integrated memory force, matching source output. prony_auxiliary(frame)
returns a read-only copy with shape (owners,terms,3); prony_force(frame)
returns the stored per-owner sum as a read-only (owners,3) array. The bath
does not add a separate force virial. No automatic extended-energy or heat
ledger is exposed. This finite-step scheme is distinct from the matrix
OU propagator in [GLE integration](generalized-langevin.md).

particles selects zero-based rows for both physical integration and memory
updates. The integrator leaves unselected rows untouched; other scheduled
operations keep their own groups. Default unselected auxiliaries are zero.
Explicit unselected auxiliary values are retained but do not act on velocity.

## Noise, initialization and projection

The consulted source defines GLD_UNIFORM_DISTRO. Native therefore defaults
to distribution='uniform', with xi=sqrt(12)*(U-.5), U uniform on [0,1).
Optional distribution='gaussian' uses a standard Gaussian. Both have zero
mean and unit variance, but their finite-step distributions differ. The
manual's description of Gaussian colored noise does not change the actual
source compile-time choice. Source comparisons here use its uniform default;
native Gaussian behavior has separate independent checks.

By default initial S_k has variance T*c_k/tau_k and the selected distribution,
independently for each owner/term/component. Uniform initialization matches
this variance but is not a Gaussian joint equilibrium draw. frozen=True
sets initial S to zero while still consuming the source-order initialization
draws. initial_auxiliary can instead supply a complete finite tensor with
shape (owners,terms,3); this skips initialization draws. Explicit values and
frozen initialization are separate choices and cannot be combined.

zero=True subtracts the mean newly sampled noise vector across all selected
owners and all terms from each auxiliary update. This is an equal force
correction, not a mass-weighted velocity correction or a separate mean for
each term. It can place nonzero auxiliary noise into a zero-weight term.
It projects the current noise increment; it does not erase an initial net
auxiliary force or undo subsequent unequal memory decay. Do not infer exact
group momentum conservation from this option alone.

All three components are drawn in owner/term/component order, including at
zero T and zero weight. Frozen initialization also advances the stream.
Empty groups skip unused targets and noise calculations. A single selected
owner with one term and zero=True has its entire new noise projected out;
native consumes its draws without forming an unused amplitude. Zero-weight
kernels likewise skip unused target evaluation when no amplitude needs it.

## Target clock and continuation

Both physical half kicks of destination step n use the memory update whose
noise target is T(n-1). Fixed targets, final_temperature/ramp_steps ramps
and native step expressions with parameters are supported. start_step sets
the target origin. Protocols rebase step_offset to maintain the absolute
clock and use each stage's actual dt in memory and noise coefficients.

The initial frame already contains its realized auxiliary forces and advanced
Python Random stream, including any cached Gaussian. The portable phase
matterweave.prony-langevin-v1 stores parameters, all owner/term forces,
owner count, completed-step count, RNG state and half-step flag. Only a
completed half=0 phase can be restarted; internal midpoints have half=1.

A same-seed stage carries its memory and random stream while coefficients,
timestep, targets, projection or distribution change. Initialization settings
affect fresh segments, not carried memory. Changing the number of terms
requires a new seed. A changed seed resets the stream, auxiliaries and step
count; leaving and later re-entering this algorithm starts a new segment.
Native checkpoints retain embedded protocols and cached physical force phase
without original inputs. A coordinate trajectory starts fresh memory and
noise. Generic user CustomIntegrator callbacks retain their original needs.

## Range and scope

Dimensional noise products combine before the square root. Exponential
complements retain small dt/tau, and exact component products avoid losing
finite kicks to intermediate overflow or cancellation. Required propagation
and noise coefficients, output forces, centers and velocities must remain
representable; this is a bounded floating-point integrator. The discrete
noise variance is 2*T*c_k/dt*(1-theta_k)^2, as in source, rather than an
independent exact-OU variance. Sampling and stability still depend on timestep
and the physical force model.

terms must contain at least one pair. max_terms defaults to sixteen and
cannot exceed sixteen. max_atoms and max_auxiliary_values default to one
million; the latter counts every owner/term/component, including unselected
rows. A missing selected row fails at step zero. Empty groups are accepted
as identity integration, including zero=True, extending source behavior.

This is a fixed-cell point path with native forces, including dynamic charges.
Radii, quaternion bodies, RATTLE and simultaneous NVT/NPT or another Langevin
bath are rejected. Membership is fixed per configured stage. Source rRESPA,
dynamic groups and distributed execution are not represented.

## Input, examples and references

```json
{"integrator": {"style": "prony_langevin", "temperature": 0.01,
                "terms": [[0.5,0.3],[1.2,0.7]], "seed": 271828,
                "frozen": false, "zero": true, "distribution": "uniform"}}
```

See the [input](../examples/prony_langevin.json) and
[trajectory/auxiliary runner](../examples/prony_langevin.py). Coefficients,
initialization, stream and memory are embedded in native checkpoints; no
original input is required for continuation.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_gld.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gld.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gld.h). Native follows the source memory
units, splitting, uniform default, draw order, combined noise projection and
lagged target. Native adds explicit auxiliaries, Gaussian choice, expression
targets and portable parameters. The consulted source saves per-owner memory
and per-rank Marsaglia state, despite its older manual restart paragraph;
both implementations preserve their own complete random phase. Source exact
restart tests keep the rank count unchanged.

The [benchmark](../benchmarks/prony_langevin.py) and
[raw results](../benchmarks/results/prony-langevin/results.json) include
384 matched cold source trajectories (3456 frames), 48 separate 100-digit
uniform/Gaussian recurrences, eight closed zero-kernel Newtonian controls,
and 24 source/native uniform-noise moment controls with 1024 owners each.
Moment bounds account for correlations from projection and use conservative
Gaussian fourth-moment bounds for linear combinations of uniform inputs.
Additional native force/charge/coordinate controls, 500-digit range checks,
actual source range audits and two-stage target-clock checks exercise complete
physical, memory and RNG continuation. Four warm actual source binary restart
controls verify position, velocity and force recovery for both frozen and
sampled initialization.
