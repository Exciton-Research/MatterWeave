# Stochastic temperature control relative to flow

FlowTemperatureControl also accepts CanonicalVelocityRescale (CSVR) and
CSLDTemperature controls. Their stochastic transitions act on motion relative
to the current CellFlow field, then restore that field and optional COM bias.

```python
from matterweave import CellFlow, CanonicalVelocityRescale, FlowTemperatureControl

flow = CellFlow(shear_rates=(.015,-.007,.011), remap='none')
bath = FlowTemperatureControl(
    CanonicalVelocityRescale(.03,.1,719,remove_com=True), flow)
```

Include flow and bath separately in potentials to actuate both operations.
An embedded flow only supplies the streaming field. Cell/temperature order,
wrapped or continuous coordinates, origin override and independent thermostat
selection follow [flow temperature control](flow-temperature-control.md).

## Transition and noise conventions

CSVR uses the [canonical kinetic-energy law](canonical-rescale.md) after
removing flow. Its common nonnegative velocity factor scales thermal
velocities together. CSLD uses [normalized Gaussian mixing](csld.md), with
old thermal velocity u and projected mass-metric noise g:

```text
c = exp(-dt/damping_time)
Q = (1-c*c)*nu*k_B*T/2
u_new = c*u + sqrt(Q/K_g)*g
v_new = flow + optional_old_COM + u_new
```

The random noise is projected into the selected axes/COM subspace without
subtracting the prescribed flow from that random field. Thus noise
normalization concerns thermal noise, independent of streaming strength.
Inactive components and unselected owners retain their original velocities.
COM removal retains the old unbiased mass-weighted COM. CSLD can heat an
initially zero thermal field; CSVR requires nonzero initial thermal energy.
Finite-particle spin and all other physical State metadata remain unchanged.

Both controls use their existing seeds and absolute-step keyed streams.
Targets, region time and random step include the control's offset plus the
wrapper's rebased offset. The current executed dt sets the stochastic
transition. Ordinary and protocol checkpoints embed all required parameters
and physical force phase; no original file or hidden random stream is needed.
Repeated response calls at the same state/step give the same draw. The
underlying response type is retained: CanonicalRescaleResponse reports its
Gaussian/chi-square draws, and CSLDResponse reports carry/noise factors and
noise energy. Both report before/after thermal observations and per-action
removed thermal energy rather than a cumulative heat ledger.

Selection and corrected DOF follow the embedded control. Native CSVR retains
fractional corrected degrees; source uses its documented integer noise-sum
implementation. Native CSLD distinguishes actual noise-space dimension from
corrected temperature DOF, as described in its guide. Required sampled
velocities, coefficients and final state must remain finite. This wrapper
does not add mechanical forces, potential energy, cell actuation, rotational
thermostatting or SLLOD. Existing end-operation/RATTLE restrictions remain.

## Source comparisons and audits

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[CSVR/CSLD manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_csvr.rst),
[fix_temp_csvr.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_temp_csvr.cpp),
[fix_temp_csld.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_temp_csld.cpp),
[temp/deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_deform.rst) and
[compute_temp_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_deform.cpp).

The [benchmark](../benchmarks/flow_stochastic.py) and
[raw controls](../benchmarks/results/flow-stochastic/README.md) contain
320 matched zero-bath source controls and 4,160 actual trajectory frames.
Zero bath removes dependence on differing source/native random generators.
They span both control kinds, both operation orders, two cells, all/selected
owners, free/Morse forces, two timesteps and x/none remapping. CSVR comparisons
include plain/partial/COM temperature; CSLD comparisons include plain/partial.
Independent completed source temperature computes avoid the integration
compute's cached pre-action temperature.

Sixteen independent 100-digit checks verify transition energies. Twelve
native conditional-distribution controls cover weak/strong flow, both control
types and plain/partial/COM subspaces, with 2,048 samples each. Another
conditional CSVR control compares 2,048 actual source draws and 2,048 native
draws with the analytic conditional mean and variance. Gates use predefined
six-standard-error bounds, including the analytic fourth moment. Random
paths are not claimed equal at positive temperature.

Sixteen separate actual source CSLD audits use eight seeds for each case.
With zero initial thermal velocity and positive bath, source normalizes its
random velocity after subtracting the flow, then mixes unshifted random
velocity. Its injected thermal energy therefore differs from Q. Native
normalizes only the projected thermal noise and retains Q to rounding.
With a zero bath and COM removal, source uses a COM obtained from the new
random field before removing bias from held old velocity. The source COM
changes by more than .33 in these controls; native retains the old unbiased
COM to floating precision. These extend the prior CSLD bias audits and remain
separate from ordinary agreement gates. Source files/build are unchanged.

Eighty-four native geometry/bath/protocol controls and the matched source
cases provide 440 exact complete checkpoint continuations, including all
kinetic/rotational energies, pressure output on/off and deleted-input variable-
dt protocols. Five older plain CSVR/CSLD checkpoints continue byte-for-byte
with no bias provider. Maximum matched source position error is 5.78e-15,
velocity error 6.51e-17, force error 4.45e-16, cell error 8.05e-15 and thermal
observation error 1.05e-17. Independent energy error is below 1.74e-18.
