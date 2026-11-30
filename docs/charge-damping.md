# Independent cooling of fictitious charge motion

ChargeDynamics(model, damping_time=tau) adds a zero-temperature bath to
its selected charge velocities. Nuclear translation, rotation and their
ensemble remain independently controlled:

```python
from matterweave import ChargeDynamics

motion = ChargeDynamics(charge_model, mass=.05, damping_time=.3)
print(motion.temperature(state), motion.damping_power(state))
```

The default damping_time=None retains the Hamiltonian charge integrator.
A damping time must be positive and finite. One shared time applies to
all selected charge sites, including unequal fictitious masses. This bath
removes charge kinetic energy and introduces no random force.
[Positive bath temperatures](charge-bath.md) add a separate constrained
Gaussian bath. Cold damping does not directly rescale nuclear motion.
Nuclear forces can still exchange energy with the evolving charge state.

## Equations and integration

For selected fictitious masses M_i, charge rates v_i and charge-energy
gradients g_i, define lambda as sum(g_i/M_i)/sum(1/M_i). The equations are

```text
dq_i/dt = v_i
dv_i/dt = (lambda-g_i)/M_i - v_i/tau
sum(q_i) = total_charge, sum(v_i) = 0
```

The shared friction time preserves the zero rate sum. Fixed sites retain
their charges and zero rates. Initial projection and the treatment of
ignored types follow [charge dynamics](charge-dynamics.md). One selected
site has no free charge mode.

Each charge half-kick integrates the current fixed-gradient acceleration
and friction together:

```text
c = exp(-h/tau)
v_i' = c*v_i + tau*(1-c)*(lambda-g_i)/M_i
```

Charge drift lies between these half-kicks, giving a second-order split
integrator. The implementation uses expm1 for a small response and handles
vanishing h/tau and saturated decay. Weighted gradients, coefficient
products and velocity sums use rational arithmetic over their floating
inputs before final rounding. Exponential coefficients retain ordinary
floating precision. The undamped branch retains its established arithmetic.
A short tau does not remove the need to resolve charge-energy curvature
and coupled nuclear motion.

## Temperature, power and energy reporting

motion.temperature(state, boltzmann=1) reports
sum(M_i*v_i*v_i)/((N_selected-1)*boltzmann). It counts the one selected
charge-sum constraint and is separate from physical nuclear temperature.
A zero-dimensional charge space reports zero when its kinetic energy is
zero; nonzero energy without a free charge mode raises ValueError.

motion.damping_power(state) reports sum(M_i*v_i*v_i)/tau, the instantaneous
positive removed power. It returns zero without a bath or charge rates.
Neither diagnostic forms a bare floating velocity square; a final finite
temperature or power can survive an intermediate kinetic square outside
floating range. Unrepresentable requested results raise ValueError.
These are diagnostic quantities; no accumulated bath heat is stored.

Frames retain charge_kinetic_energy. Damped charge runs set extended_energy
to None for all nuclear ensembles, since the omitted bath heat prevents
that quantity from being a conserved extended energy. Potential and nuclear
kinetic energies, charge rates, forces and pressure remain available.

## Inputs and continuation

In the existing charge_dynamics potential, add damping_time:

```json
{"style":"charge_dynamics", "mass":0.05, "damping_time":0.3,
 "model":{"style":"qeq", "coefficients":[[1,-0.4,3],[2,0.2,4]], "cutoff":3}}
```

The [complete input](../examples/charge_damping.json) specifies charges,
rates, nuclear state and a separate NVT bath. The
[Python example](../examples/charge_damping.py) reports both temperatures:

```sh
PYTHONPATH=. python3 examples/charge_damping.py
PYTHONPATH=. python3 -m matterweave --input examples/charge_damping.json \
  --backend numpy --pressure --checkpoint cooling.npz
```

Checkpoints embed tau with the complete parent charge model and existing
charge phase. No new restart format or random state is needed. NVE, NVT,
all existing NPT cell modes and nuclear Langevin support point, sphere and
body charge cooling. Protocols retain tau after their source input is
removed. Changing tau between stages explicitly changes the bath.
The parent energy families and companion-potential restrictions remain
those of ChargeDynamics. Auxiliary XLMD guesses, ACKS2 component dynamics
remain separate extensions.

## References and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [viscous manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_viscous.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_viscous.cpp), force=-gamma*velocity
- [QEq manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qeq.rst) and
  [dynamic inner solver](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/QEQ/fix_qeq_dynamic.cpp)
- Complete native [charge-energy conventions](dynamic-charge-families.md)

LAMMPS qeq/dynamic damps an inner iterative minimization, rather than
propagating the physical fictitious-charge phase here. The source benchmark
instead maps each constrained charge dimer to a one-dimensional spring
with inertia M1+M2 and viscous coefficient (M1+M2)/tau. Source viscous forces
use velocity-Verlet force staging; native uses an exponential charge kick.
Their finite-timestep trajectories consequently differ. Both are checked
against the same analytic damped oscillator, including critical and
overdamped motion; no discrete trajectory equivalence is asserted.

The [archive](../benchmarks/results/charge-damping/README.md) retains 48
source controls with 11248 matched-time frames, 36 independent 100-digit
kick checks and 69 exact continuations. Native charge/rate errors and
integrated power-balance errors refine by approximately four on halving
the timestep. Source errors refine by approximately two for its viscous
force staging. The finest native charge/rate error is at most 3.268e-6.
