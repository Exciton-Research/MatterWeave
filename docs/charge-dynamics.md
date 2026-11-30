# Fictitious-mass charge dynamics

`ChargeDynamics` / `charge_dynamics` advances supplied atomic charges
and charge velocities alongside nuclear motion. A complete native
charge-energy model supplies instantaneous nuclear forces and charge
gradients. The Hamiltonian includes a separate fictitious charge kinetic
energy, with one selected total-charge constraint.

```python
from matterweave import ChargeDynamics, ChargeEquilibration, velocity_verlet

energy = ChargeEquilibration(((1,-0.4,3), (2,0.2,4)), cutoff=3)
potential = ChargeDynamics(energy, mass_by_type=((1,0.3), (2,0.7)))
for state, result in velocity_verlet(initial_state, [potential], 0.001, 100):
    total = result.energy + state.kinetic_energy + potential.kinetic_energy(state)
    print(state.charges, state.charge_velocities, total)
```

Run files nest the complete energy specification under `model` and can
set top-level `charges` and `charge_velocities`. The
[example](../examples/charge-dynamics.json) includes an explicit initial
charge displacement and velocity. Nuclear coordinates, types and
fictitious masses are user inputs; units and fitted charge parameters
are retained explicitly.

## Hamiltonian and constraints

For selected charge coordinates with masses M_i, the charge part is

```text
Kq = 0.5*sum(M_i*qdot_i^2)
sum(q_i) = total_charge
sum(qdot_i) = 0
g_i = dU/dq_i
lambda = sum(g_i/M_i) / sum(1/M_i)
qddot_i = (lambda-g_i)/M_i
```

The shared velocity-Verlet splitting kicks both nuclear and charge
velocities, drifts both coordinates, evaluates the same complete energy,
then completes both kicks. Positions and charge rates are projected in
the corresponding inverse-mass metric to remove constraint roundoff.
Uniform `mass` defaults to 1; `mass_by_type` supplies explicit positive
type/mass rows instead. A supplied table must cover every active type.
Mass has units `energy*time^2/charge^2`, while `charge_velocities` has
units `charge/time`. Resolve the resulting charge frequencies when
choosing the common timestep.

`particles` selects particle IDs. It defaults to the nested model's
selection, or all included sites when none is specified. Other charges
remain fixed and require zero charge velocity. Ignored reactive types
remain outside the propagated charge group. `total_charge` defaults to
the nested model's selected sum. One selected site has no free charge
degree of freedom and retains zero charge velocity.

Initial charges and velocities are projected if they do not satisfy the
constraints. Already constrained saved phase values, including their
roundoff-sized sum defects, are retained exactly. Missing charge
velocities start at zero. Charges start from the supplied state rather
than being equilibrated automatically. To start near the adiabatic
minimum, obtain charges with the parent model's equilibrium solver
before creating the desired displacement or initial charge velocity.

## Complete energies and mechanical observables

Supported nested models are `ChargeEquilibration`, `LongRangeQEq`,
`QTPIE`, `RelativeQEq`, `StreitzMintmire`, `SlaterQEq`, `CTIP`, `COMB`, `COMB3`,
`ReaxFF`, `PolarizableQEq` and `ReactivePolarization`.
[Additional charge-energy conventions](dynamic-charge-families.md)
cover overlap fields, Slater/core terms, soft bounds and lattice response.
ReaxFF supports its `qeq`,
`qtpie` and `qeq_relative` energies. ACKS2 kinetic-component constraints
require a separate propagation scheme and are rejected. Additional
charge-dependent companion potentials are rejected because they would
omit their feedback from this complete charge equation.

The parent's coefficients, cutoffs, exclusions and field conventions
are retained. Its ordinary charge solver is bypassed during propagation.
Polarizable parents still minimize their induced dipoles at each
instantaneous charge vector, including supported Ewald/analytic FFT and
slab functionals. Parent short-range/reactive image restrictions remain
in force. Isotropic induced response can also be used with spheres;
anisotropic or permanent body moments retain their orientation
requirements.

The standard-library engine advances point and finite-body states.
The NumPy engine additionally supports nuclear NVT, all four pressure
modes and selected-axis pressure control, fixed-cell nuclear Langevin,
constraints and staged protocols through the existing integrators.
Ordinary nuclear integration is required; custom integration hooks do
not receive this evolving charge phase. Nuclear constraints retain their
existing fixed-cell restrictions.

Physical `kinetic_energy`, temperature and pressure include nuclear
translation and the requested body rotation. Fictitious charge kinetic
energy is kept separate. It supplies no spatial kinetic pressure tensor
and is not counted in the nuclear thermostat degrees of freedom.
`Frame.charge_kinetic_energy` and `ChargeDynamics.kinetic_energy(state)`
measure it. For NVE, `Frame.extended_energy` adds Kq to the complete
nuclear energy. NVT/NPT add it to their existing extended energy.
Stochastic nuclear baths and driven temperature/pressure targets retain
their existing absence of a conserved extended-energy output.
The CLI can report the charge Hamiltonian with
`--extended-energy` in both reference engines.

This feature propagates finite-inertia physical charge coordinates.
Source `qeq/dynamic` damps an inner charge iteration to a minimum inside
each MD force evaluation and discards that inner velocity history.
Source `qeq/*/xlmd` instead propagates auxiliary guesses for truncated
self-consistent solves. Those solve schedules differ from the present
Hamiltonian. [Independent cold charge damping](charge-damping.md) is available through
damping_time; [finite-temperature charge baths](charge-bath.md) add
constrained fluctuations. Auxiliary/truncated-solve propagation, additional
charge-energy families and distributed charge dynamics remain separate
extensions.

## Checkpoints and continuation

Checkpoint version 26 stores all charge velocities and charge kinetic
energy together with the underlying point/sphere/ellipsoid and ensemble
format. Both functionals and fictitious masses are embedded. Reading
older formats retains their existing behavior; they do not create a
charge phase. Missing charge velocities, invalid constraints, mismatched
masses/kinetic energy, a detached model or malformed format metadata
are rejected.

The phase survives changes of nuclear ensemble and subsequent protocol
stages. Restart does not reset charges to equilibrium or reopen original
coefficient files. Physical nuclear masses remain independent of
fictitious charge masses. Changing either model or charge masses between
stages explicitly changes the Hamiltonian.

## Validation

The [archived benchmark](../benchmarks/results/charge-dynamics/README.md)
checks four independent unequal-mass neutral/charged oscillators.
For a constrained dimer, `q2=Q-q1` leaves inertial mass `M1+M2` and
an explicit quadratic potential. A source Lepton NVE pair encodes that
same one-coordinate Hamiltonian. Across 1604 matched frames, maximum
charge/rate/energy differences are `8.47e-15` / `6.38e-14` / `2.16e-15`.
Analytic oscillator curves and energy drift show second-order timestep
refinement. Source damped charge minima agree within `3.08e-12`;
their inner iteration is compared only at convergence.

Six coupled systems cover point/shielded QEq, Si/O and Ti/O COMB,
ReaxFF water and reactive mutual polarization. Eighteen sampled dynamic
states and 216 source charge-energy probes compare instantaneous
energies and charge gradients, including complete atomic self-energy,
the independently documented COMB table/shift correction and an
independent dense polarization energy. Maximum accounted energy and
gradient differences are `1.61e-12` / `8.38e-9`. Six full Hamiltonian
refinements give drift ratios `3.99946` through `4.00546` on halving dt.

All 136 benchmark continuations are exact, including 126 point/sphere/
ellipsoid runs spanning NVE, NVT, isotropic/aniso/triclinic/selected-axis
NPT and nuclear Langevin. Tests add charge/mass projections, fixed
sites, a single free-site limit, all supported charge gradients,
Ewald/FFT charged slabs, physical temperature counts, scalar nuclear
masses, both CLI engines, malformed phase files and deleted-file
protocols.

References: LAMMPS [charge-equilibration manual](https://docs.lammps.org/fix_qeq.html),
including Rick, Stuart and Berne, J. Chem. Phys. 101, 6141 (1994);
source `src/QEQ/fix_qeq_dynamic.cpp`, `fix_qeq.cpp`,
`src/xl_qeq.cpp`, `xl_qeq.h` and
[Lepton interactions](https://docs.lammps.org/pair_lepton.html),
with the complete-energy references in [QEq](charge-equilibration.md),
[COMB](comb.md), [COMB3](comb3.md), [ReaxFF](reaxff.md) and
[reactive polarization](reactive-polarization.md), revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
