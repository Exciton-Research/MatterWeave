# Force-biased Monte Carlo

TFMCIntegrator implements the uniform-acceptance force-biased Monte Carlo
scheme of source fix tfmc. It advances configurations by sampling a bounded
force-biased displacement independently for each selected coordinate.

```python
from matterweave import TFMCIntegrator, tfmc_attempts

sampler = TFMCIntegrator(delta=.03, temperature=.2, seed=271828)
```

Pass sampler as integrator to array_md.periodic_md. Run-file style tfmc
selects NumPy automatically. Each step is one Monte Carlo iteration; dt does
not enter the proposal. Stored velocities remain unchanged. Their kinetic
energy, kinetic pressure and kinetic temperature retain their usual stored
velocity meaning and do not measure the sampling temperature. Iterations
have no molecular-dynamics time interpretation or calibrated diffusion rate.

## Proposal and force bias

Temperature is positive native thermal energy with k_B=1. delta is positive
native length. For selected owner i, let m_min be the smallest selected mass:

    d_i = delta * (m_min/m_i)**(1/4)
    gamma_i,a = F_i,a * d_i / (2*T)
    dx_i,a = d_i * xi

The selected group's minimum mass follows the implementation. Unselected
masses do not change it. delta bounds each component before geometric
corrections, giving an initial vector bound sqrt(3)*d_i. COM and rotation
corrections can change this bound.

For each component the sampler draws xi uniformly in [-1,1) and U in [0,1)
until U <= p(xi,gamma). The acceptance density integrates to one on [-1,1]:

    p(xi,gamma) = (exp(gamma*(1+2*xi))-exp(-gamma)) /
                  (exp(gamma)-exp(-gamma))                 for xi < 0
    p(xi,gamma) = (exp(gamma)-exp(gamma*(2*xi-1))) /
                  (exp(gamma)-exp(-gamma))                 for xi >= 0

Native evaluates bounded negative exponentials and their complements. The
zero-bias limit is p=1-abs(xi), with mean zero and variance 1/6. Large positive
bias tends to a uniform displacement on [0,d_i]; negative bias reverses it.
Dimensional force, displacement and temperature products combine before
division. Mass scaling retains representable fourth roots even when the
intermediate mass ratio would underflow.

The physical force at the old configuration sets the proposal. Coordinate
operations then run at their usual location, followed by fresh physical
forces and scheduled end operations. No Newtonian force kick is performed.
This finite-displacement sampling approximation requires a suitably small
delta for the chosen force field; changing it changes the sampled finite-step
behavior. The benchmark verifies the proposal law and geometric corrections,
not universal canonical accuracy for arbitrary delta or force models.

## Optional geometric corrections

particles selects fixed zero-based owner rows. Other owners remain unchanged.
com_axes=(True,False,True), for example, subtracts the mass-weighted mean raw
displacement along x and z. remove_rotation=True then computes the group's
center and inertia at the proposed, COM-corrected positions. It obtains
omega from that inertia and the angular moment of the original raw proposal,
and subtracts omega cross (x_new-center) from the proposed coordinates.
This follows source order and is a linear projection, not an exact rigid
rotation. It does not guarantee zero angular displacement about the final
corrected coordinates.

The inertia solve uses the existing native minimum-norm group rotation
solver. eigen_tolerance defaults to 1e-12 relative to the largest inertia
eigenvalue. This retains a consistent relative convention across length and
mass units. The source instead switches between a direct inverse and a
Jacobi solve using an absolute determinant threshold, then a relative 1e-6
cutoff. Rank-deficient groups therefore can differ deliberately. A single
owner has no rotational correction.

As the source manual explains, projecting COM or rotation can violate detailed
balance with external forces or forces coupling the group to outside owners.
Choose these options when removing those modes is appropriate for the
intended sampling ensemble. The geometric benchmark includes imposed-force
controls solely to check the projection calculation.

## Random state and continuation

A private Python Random stream consumes two draws per trial in selected
owner/component order. tfmc_attempts(frame) returns the cumulative number
of component trials, including rejected proposals. The portable completed
phase matterweave.tfmc-v1 stores all settings, owner count, RNG state,
completed iterations and proposal count. Initial frames already record the
owner count. Only completed phases can be restarted.

Same-seed protocol stages retain their stream and counters while delta,
temperature, selection or projection changes. A changed seed starts a new
segment. Leaving and re-entering tfMC also starts a new segment. Checkpoints
embed complete protocols and physical force phase and can resume without
original inputs. Coordinate trajectories start fresh sampling streams.
The consulted source fix does not save its random state in binary restarts;
portable exact sampling continuation is a native extension.

max_trials defaults to one million per component and fails explicitly if
exceeded. max_atoms defaults to one million. Empty selections are accepted
as identity sampling. Invalid selections fail at the initial frame. Delta,
temperature and seed are fixed settings; ramps and expressions are unsupported.
The sampler supports fixed-cell point configurations and static charge
minimization. Fictitious charge dynamics, bodies, RATTLE, simultaneous
thermostats and pressure dynamics are rejected. Force, coordinate and
projection outputs must remain finite and representable.

## Input, references and verification

```json
{"integrator": {"style": "tfmc", "delta": 0.03,
                "temperature": 0.2, "seed": 271828}}
```

See the [input](../examples/tfmc.json) and
[configuration/attempt runner](../examples/tfmc.py).

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_tfmc.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MC/fix_tfmc.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MC/fix_tfmc.h). Native follows selected mass scaling,
force bias, component order, retained velocities and geometric correction
order. It adds portable state, bounded arithmetic, explicit resource limits
and the relative inertia convention described above.

The [benchmark](../benchmarks/tfmc.py) and
[raw results](../benchmarks/results/tfmc/results.json) contain eight
4096-owner source/native distribution controls across two delta values,
two temperatures and heterogeneous masses. Means and second moments use
predefined six-standard-error bounds from independent analytic moments.
CDF distances use a predefined Dvoretzky-Kiefer-Wolfowitz bound with failure
probability 1e-6 per recorded sample control. Reused seeds across parameter
controls are not independent replications. Source and native random streams
differ, so stochastic paths are compared by law, not pointwise.

Twenty-four source geometric controls and their native counterparts are
checked independently against 100-digit COM/inertia projections of each
backend's own raw proposal. Twenty-four separate eight-iteration recurrences
use direct 100-digit acceptance and projection calculations. Ten native
controls exercise conservative and velocity-dependent forces, static charges,
coordinate operations and deleted-input carry/reseed protocols. Four
500-digit range controls cover zero/tiny/extreme bias and mass ratios.
All fifty complete random/attempt/physical checkpoint continuations are exact.

Four actual source audits record intentional numerical differences. At zero
or tiny bias, source exponential differences both round to zero and NaN
acceptance accepts the first uniform proposal, rather than the triangular
limit. Overflowing exponentials likewise produce an unbiased first proposal
instead of the correct one-sided high-bias limit. An extreme mass ratio
freezes the heavy source owner after an intermediate ratio underflows;
native retains a nonzero representable proposal. Raw inputs and dumps are
preserved separately from ordinary source agreement controls.
