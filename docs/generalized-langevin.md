# Generalized Langevin integration

GeneralizedLangevinIntegrator adds auxiliary momenta to fixed-cell point
particle dynamics. Each Cartesian component evolves a vector containing
physical momentum p=sqrt(m)*v followed by zero or more auxiliary momenta s.
The matrix drift couples these components, allowing colored friction and
noise. An OU half bath, velocity Verlet, and a second OU half bath advance
the selected particles:

```python
from matterweave import GeneralizedLangevinIntegrator

integrator = GeneralizedLangevinIntegrator(
    drift=((1., -2.), (2., 1.)), temperature=.1, seed=271828,
    every=3)
```

Pass this object as integrator to array_md.periodic_md. Run-file integrator
style gle selects NumPy automatically. No separate NVE integrator is needed.
particles selects zero-based owner rows for both Hamiltonian integration and
the bath. Unselected coordinates, velocities and auxiliary rows remain fixed.
An empty selection skips unused target and matrix propagation calculations.

## Matrices, units and cadence

For a bath duration h and stationary augmented covariance C, each half bath is

    E = exp(-A*h)
    Q = C - E*C*E.T
    (p,s)' = E*(p,s) + sqrt(Q)*Normal(0,I)

Here drift supplies A in inverse native time units. The symmetric square root
of Q fixes the native random convention. The default C is T*I, where T is a
nonnegative native thermal energy with k_B=1. Both p and s have units of the
square root of energy. A one-by-one drift gives ordinary inertial Langevin
splitting without auxiliary momenta.

An explicit covariance supplies a fixed C in energy units. It must be
symmetric positive semidefinite, as must A*C+C*A.T. The numeric temperature
argument remains nonnegative but does not affect fixed-C motion. Temperature
expressions and ramps are rejected when covariance is supplied. The same
positive semidefinite diffusion requirement applies to canonical C=I.
Invalid diffusion matrices are rejected rather than repairing their negative
noise variances. Roundoff-size negative eigenvalues are clipped to zero.

The positive integer every defaults to one. Bath sweeps occur on destination
steps 1, 1+every, 1+2*every, and so on. Each active half bath uses
h=every*dt/2; the Hamiltonian kicks and drift still occur on every MD step.
Forces are refreshed after the drift and native coordinate operations. The
saved force retains its integration-phase meaning for velocity-dependent
models, even when the final bath changes velocity afterward.

Inline matrices are finite square arrays with a default and maximum dimension
of sixteen, including the physical momentum. read_gle_matrix(path) reads a
bounded ASCII whitespace matrix with optional # comments; use its returned
rows as drift or covariance. Its default file limit is 65536 bytes. Run files
embed matrix values directly, so restart does not need a matrix file.

## Initial conditions and continuation

By default each selected auxiliary row is sampled independently from its
C_ss marginal, independently of the supplied physical velocity. This does
not create the full stationary joint distribution when C has physical/auxiliary
cross correlations; those correlations develop through subsequent dynamics.
initial_auxiliary can instead supply all owner rows with shape
(number_of_owners, 3, matrix_dimension-1). These values are auxiliary momenta,
not auxiliary velocities. Unselected supplied values are retained.

The initial frame at step zero already contains the realized auxiliary state
and its advanced random stream. Consequently saving that frame and restarting
neither resamples auxiliaries nor loses a cached Gaussian. gle_auxiliary(frame)
returns a read-only copy of the complete tensor; a one-dimensional drift
returns shape (number_of_owners,3,0).

Both half baths of destination step n use the temperature target at n-1.
Fixed targets, final_temperature/ramp_steps ramps and native step expressions
with parameters are supported for canonical C. start_step sets the target's
origin. Protocols rebase step_offset to keep the absolute clock across stages.
The current stage's dt controls its propagation coefficients.

The portable phase named matterweave.gle-v1 retains all matrix parameters,
auxiliary rows, owner count, complete Python Random state including its cached
Gaussian, completed-step count, stride countdown and cumulative heat. A saved
state must be a completed half=0 state. A same-seed GLE stage carries this
phase while settings change. Changing every clamps the carried countdown to
every-1; changing auxiliary dimension requires a new seed. A changed seed
starts fresh auxiliaries, random stream, heat and cadence. Leaving GLE and
later entering it starts a new segment. Checkpoints preserve the embedded
protocol and cached velocity-dependent force phase without original inputs.
Generic user CustomIntegrator callbacks retain their existing callback needs.

## Heat, range and scope

gle_heat(frame) returns cumulative physical nuclear kinetic energy removed
by the OU sweeps. Heating gives a negative value. It uses actual stored
pre/post-bath velocities. Auxiliary kinetic energy, physical force kicks,
charge baths and explicit end operations are excluded. For force-free motion
K_physical+heat is constant to rounding; with conservative forces the usual
Verlet error remains. External work requires its own accounting. No automatic
extended-energy column is exposed for this integration method.

Native computes the general noise covariance by a scaled Lyapunov series
and composes shorter Gaussian steps. This avoids directly subtracting nearly
equal covariance matrices. Diagonal nonnegative drift with diagonal covariance
uses exponential complements that retain small dimensional noise products.
General matrix coefficients must remain representable, including nonzero
scaled drift entries, and must pass a covariance residual check. This is a
bounded floating-point matrix implementation, not unlimited numerical range.
Output momenta, coordinates, velocities and cumulative heat must be finite.
max_atoms and max_auxiliary_values default to one million; the latter bounds
all owner/Cartesian/auxiliary values, including unselected rows.

This integration path supports fixed-cell points and native force models.
Radii, quaternion bodies, RATTLE and simultaneous NVT/NPT or another Langevin
bath are rejected. It implements the source single-step Verlet arrangement;
rRESPA and distributed execution are not represented. Supplying a GLE matrix
does not establish that it models a particular material or quantum ensemble.

## Input and example

```json
{"integrator": {"style": "gle", "drift": [[1,-2],[2,1]],
                "temperature": 0.01, "seed": 271828, "every": 3}}
```

See the [input](../examples/generalized_langevin.json) and
[trajectory, heat and auxiliary runner](../examples/generalized_langevin.py).
The example has three owners and one auxiliary per Cartesian component,
so its initialized and completed frames retain a nonempty cached Gaussian.
A coordinate trajectory does not retain auxiliary or random phase; use a
native checkpoint for complete continuation.

## Source conventions and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_gle.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gle.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_gle.h). Bath order, matrix units, stride
placement, selected integration and lagged target clock follow this source.
Native uses Python Random and symmetric covariance roots; source uses
Marsaglia and its stabilized triangular factorization. Positive-temperature
paths are compared by their distributions rather than matching random draws.
Native checkpoints additionally retain the complete random phase.

Two measured source differences are archived separately. At very small dt,
source C-E*C*E.T can cancel to zero; native retains positive noise. Source
auxiliary startup copies contiguous values from a full-C Gaussian buffer
without skipping its physical column. Unequal fixed-C variances can therefore
alternate between Cartesian auxiliary rows. Native samples the requested
C_ss marginal for every row. The equal diagonal canonical covariance has
identical component laws and is unaffected by that variance mismatch.
Finally, the consulted source does not set its scalar-output flag, although
the manual describes f_fix output; comparisons use ecouple to read its heat.

The [benchmark](../benchmarks/generalized_langevin.py) and its
[raw results](../benchmarks/results/generalized-langevin/results.json) include
320 zero-temperature source trajectories (2880 frames), five drift families,
four force families, two cells, groups, timesteps and strides. Twenty separate
100-digit checks cover coupled noisy OU/Verlet recurrences and auxiliary
covariance roots. Eight 512-owner distribution controls check Gaussian means
and covariances against analytic matrix evolution with predefined six-standard-
error bounds. Shared fixed seeds do not make these independent replications.
Additional native force/charge/coordinate controls, both actual source audits,
a 500-digit small-step check and two-stage source/native ramp-clock checks
exercise complete auxiliary, random, heat and protocol continuation.
