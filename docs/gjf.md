# Gronbech-Jensen integration

GJFIntegrator implements all eight public GJ coefficient families for
fixed-cell point dynamics. It advances the on-site integration velocity
while optionally reporting the 2GJ half-step velocity. The two choices
produce the same coordinate trajectory for the same noise stream:

```python
from matterweave import GJFIntegrator

integrator = GJFIntegrator(
    temperature=.1, damping_time=.03, seed=271828,
    method=1, velocity='vhalf')
```

Pass this object as integrator to array_md.periodic_md. Run-file integrator
style gjf selects NumPy automatically. It performs complete integration;
no separate NVE integrator or additional bath is needed. particles selects
zero-based owner rows for both the integration and bath. Unselected centers
and velocities remain fixed. Empty selections skip unused temperature and
coefficient calculations; missing selected rows fail at step zero.

## Coefficients and update

Let r=dt/damping_time and a=c2. The eight choices are:

| method | c2 |
| --- | --- |
| 1 | (1-r/2)/(1+r/2) |
| 2 | exp(-r) |
| 3 | 1-r |
| 4 | 2/(sqrt(1+4*r)+1) |
| 5 | 1/(1+r) |
| 6 | 1/(1+r/2)^2 |
| 7 | explicit c2 strictly between zero and one |
| 8 | 1/(sqrt(1+r*r)+r) |

Define b=c1=(1+a)/2, c=c3=(1-a)/r, q=sqrt(c/b) and
sigma=sqrt(c*dt*T/(2*damping_time*m)). For each selected Cartesian component,
a single standard Gaussian G drives both appearances of noise:

    u = v_onsite + q*dt*F_old/(2*m)
    x_half = x + q*dt*u/2
    v_half = sqrt(b)*u + sigma*G
    w = a*u + 2*sqrt(b)*sigma*G
    x_new = x_half + q*dt*w/2
    v_onsite_new = w + q*dt*F_new/(2*m)

Native evaluates the algebraically expanded w without subtracting two large
terms through a rounded v_half. This retains the source equations while
avoiding that extra cancellation. The stored half velocity remains rounded
independently. Forces are refreshed after the second drift and native
coordinate operations. Saved velocity-dependent forces keep their original
integration-phase meaning.

Temperature T is native thermal energy with k_B=1. It must be nonnegative;
damping_time and integer seed must be positive. Coefficients c1 and c3 must
be positive. Method three therefore requires dt/damping_time<2; force-driven
stability also depends on the physical system and timestep.

Method seven determines its timestep from c2:

```python
from matterweave import gjf_timestep

dt = gjf_timestep(damping_time=.03, c2=.7)
integrator = GJFIntegrator(.1, .03, 271828, method=7, c2=.7)
```

Unlike source, native does not silently change the engine timestep. Supply
the derived positive finite dt explicitly; mismatches fail when integrating.
The formula is damping_time*(1+c2)*log(c2)^2/(2*(1-c2)). c2 is accepted only
for method seven. The singular endpoints zero and one are rejected. The
undocumented source method zero is not a public native method.

## Reported and integration velocities

velocity='vhalf' is the default and stores v_half in Frame.velocities.
velocity='vfull' stores v_onsite_new instead. Frame.kinetic_energy and kinetic
pressure use the reported velocities. Half-step velocity is associated with
the middle of the completed step, not a second independent particle state.
gjf_onsite(frame) returns a read-only copy of the on-site velocities for
additional diagnostics.

At the initial frame, supplied velocities are interpreted as on-site values
for either output choice. After each step, a half-output run saves the separate
on-site values needed by the next integration step. They must survive restart;
substituting reported half velocities into the next kick changes the dynamics.
Native force callbacks and scheduled end operations see the phase at which
they execute. An end operation that changes a reported half velocity does not
change the separately saved on-site velocity, matching the source restoration
at the next step. Choose vfull when an end operation should act directly on
the next step's integration velocity.

For a stable one-dimensional harmonic mode with spring k, define h=q*dt.
The discrete Gaussian invariant has Var(x)=T/k and
Var(v_onsite)=T/m*(1-h*h*k/(4*m)). Half velocity has Var(v_half)=T/m.
Its covariance with the new position is sqrt(b)*h*T/(2*m); full on-site
velocity has zero covariance with its simultaneous position. These are
linear-mode identities, not statements about arbitrary nonlinear systems.
No automatic extended-energy or cumulative bath-heat diagnostic is supplied.

## Temperature clock and continuation

The bath uses the target at destination step n. Fixed targets,
final_temperature/ramp_steps ramps and native step expressions with parameters
are supported. start_step sets the target origin; step_offset translates
the clock. Protocols maintain the absolute clock and use the current stage dt.
Per-atom source temperature variables and biased temperature computes are not
implemented by this interface.

Native draws three Gaussians per selected row per step, in row/component order,
including at zero T. The portable phase matterweave.gjf-v1 retains all method
and target settings, complete Python Random state and cached Gaussian,
completed-step count, owner count and saved on-site velocities. Internal
half=1 states cannot be restarted; completed states have half=0.

A same-seed GJF stage carries the stream and the actual integration velocity
while method, timestep or reported velocity convention changes. Its initial
boundary frame retains the previously reported velocities; the saved phase
identifies the on-site values, and subsequent steps report the new choice.
A changed seed starts a fresh segment using the supplied boundary velocities
as its initial on-site values. Leaving and later returning to GJF also starts
a new segment. Native checkpoints reconstruct the callbacks and embedded
protocol without the input file and preserve cached velocity-dependent forces.
Generic user CustomIntegrator callbacks retain their original callback needs.

## Range, input and references

Rational identities and exponential complements avoid losing c3 at small r
or c2 in the method-four/eight subtractions. Noise dimensional products,
kicks and drifts combine before rounding. Required square-root coefficients,
output centers/velocities and saved phase must remain representable.
max_atoms defaults to one million. This path supports fixed-cell points;
radii, quaternion bodies, RATTLE and simultaneous NVT/NPT or another Langevin
bath are rejected. Dynamic groups, biased temperature computes, rRESPA and
distributed execution are not represented.

```json
{"integrator": {"style": "gjf", "temperature": 0.01,
                "damping_time": 0.03, "seed": 271828,
                "method": 1, "velocity": "vhalf"}}
```

See the [input](../examples/gjf.json) and
[trajectory/on-site velocity runner](../examples/gjf.py). The three-owner
example retains a nonempty Gaussian cache at odd completed steps. An ordinary
coordinate trajectory omits the hidden integration velocity and random state;
use a native checkpoint for complete continuation.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_gjf.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gjf.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gjf.h). Native follows the source coefficient
families, shared-noise splitting, velocity definitions and target clock.
Native uses Python Random while source uses Marsaglia. Warm paths are compared
through analytic laws; their individual random trajectories differ. Native
and source both preserve their complete random phase. The consulted source
also writes its per-owner on-site velocity and per-rank Marsaglia state,
despite the older manual restart paragraph; exact source continuation
requires the same rank count. Explicit method-seven timesteps and stable
coefficient evaluation are intentional native differences.

The [benchmark](../benchmarks/gjf.py) and
[raw results](../benchmarks/results/gjf/results.json) include 512 matched cold
trajectories (4608 frames), 32 independent 100-digit coupled recurrences and
sixteen 512-owner harmonic Gaussian controls spanning all methods and both
reported velocities. Stable harmonic timesteps make the on-site variance
23.6 to 64.8 percent below T/m, resolving its difference from half velocity.
Gaussian bounds use analytic second/fourth moments.
Native controls also exercise charges, active forces, recentering and
same-seed/reseeded protocols. Two actual source small-step audits, four
500-digit dimensional noise checks and a shared-random-number source/native
ramp check are reported separately. Complete saved on-site, random and
physical phases are checked across restart throughout. Four additional warm
source restart controls verify the actual same-rank source restart behavior.
