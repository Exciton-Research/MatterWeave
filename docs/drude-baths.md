# Separate Drude Langevin baths and temperatures

`DrudeLangevin` controls explicit core/Drude pairs in center-of-mass
and relative coordinates. Nonpolar centers use the center bath.

```python
from matterweave import DrudeLangevin

bath = DrudeLangevin(temperature=.3, damp=.05, seed=7101,
    pairs=((0,1),(2,3)), drude_temperature=.01, drude_damp=.01,
    drude_seed=7102)
```

Pass `thermostat=bath` to serial `velocity_verlet` or array `periodic_md`.
Particles, charges, masses, springs and [Thole/Coulomb terms](drude-thole.md)
remain explicit. Run files use `thermostat.style="langevin_drude"` with
the same fields; [complete example](../examples/drude-baths.json).
This force thermostat does not combine with another NVT/NPT thermostat.
Rotational thermostat options are rejected.

For core mass `M`, Drude mass `m`, velocities `V,v`, total `S=M+m` and
reduced mass `mu=M*m/S`, define `Vc=(M*V+m*v)/S` and `vr=v-V`. It adds

```text
Fc = -S*Vc/damp + sqrt(2*S*Tcom/(dt*damp))*normal_com
Fr = -mu*vr/drude_damp
     + sqrt(2*mu*Tdrude/(dt*drude_damp))*normal_internal
F_core += (M/S)*Fc - Fr
F_Drude += (m/S)*Fc + Fr
```

Gaussian draws are independent across components, centers, pairs and
baths. Native streams use separate namespaces keyed by absolute timestep;
even equal seed integers give independent baths. Exact restart preserves
bath settings and noisy integration forces without hidden random state.
Source Marsaglia streams differ, so thermal comparisons are statistical.
Native runs apply the bath at the initial frame. Source setup skips
initial drag, an explicitly aligned startup in deterministic controls.
The velocity-dependent force splitting has timestep bias. Converge
timestep relative to both damping times and the oscillator period.

`particles` selects core/nonpolar IDs, or zero-based array rows. A selected
core includes its partner even when the Drude is outside the selection.
Selecting a Drude alone has no bath effect. Every configured partner must
exist. Nonpolar centers use their own mass and velocity.

`zero=True` removes the complete mean center bath force over selected
cores/nonpolar centers, including drag, distributed by pair mass fractions.
Internal forces remain unchanged. This matches the source implementation;
source manual prose describes only random-force removal. Ordinary native
`Langevin.zero` retains its existing random-force convention. Empty active
selections produce no bath force.

Inherited `final_temperature` and `ramp_steps` ramp the center target from
absolute step zero. Optional `final_drude_temperature` ramps the internal
target over the same interval; otherwise it remains constant. For an
internal-only ramp, give equal starting/final center temperatures.
Temperatures are nonnegative; damping times and integer seeds are positive.

`drude_kinetics(state_or_frame, pairs, particles=None, extra_com_dof=0)`
returns `DrudeKinetics(com_temperature, internal_temperature, com_dof,
internal_dof, com_kinetic, internal_kinetic)`. `bath.kinetics(...)` uses its
pair/group selection. Each pair supplies three center and three internal
degrees of freedom; each nonpolar center supplies three center degrees.
Kinetic energy splits into `S*|Vc|^2/2 + mu*|vr|^2/2`. Rotation is excluded.
No bulk velocity or constraint count is removed automatically.
`extra_com_dof` changes only the center temperature denominator.
Ordinary global kinetic temperature still measures all explicit motion.

Energy, pressure and work retain conservative interaction contributions;
bath forces have no conservative energy or added virial. Protocols may
change/ramp baths and resume after input deletion. Automatic mass/charge
splitting, rigid Drude transforms, adiabatic minimization, fitted parameter
import and extended charge dynamics remain separate features.

The [benchmark](../benchmarks/drude_baths.py) has 12 source drag controls,
252 matched frames, independent analytic cooling and a 512-pair plus
256-nonpolar thermal comparison. Both reduced Gaussian distributions meet
the sampling bounds. Source `temp/drude` independently checks the kinetic
transform. All 13 continuations are exact.
[Measurements](../benchmarks/results/drude-baths/README.md).

References consulted: local `doc/src/fix_langevin_drude.rst`,
`compute_temp_drude.rst`, `src/DRUDE/fix_langevin_drude.cpp` and
`compute_temp_drude.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Force equations and selection
match the source; streams, initial-frame application, explicit degree
counts and exact restart are native conventions.
