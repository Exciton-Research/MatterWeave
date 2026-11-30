# Finite-inertia charge-energy families

The [charge dynamics wrapper](charge-dynamics.md) also accepts
`LongRangeQEq`, `QTPIE`, `RelativeQEq`, `StreitzMintmire`, `SlaterQEq`
and `CTIP`. These use their complete native energies at the instantaneous
charges, including the charge derivative of every self, field, core,
background, slab and soft-bound term. Their equilibrium solvers remain
available separately.

```python
from matterweave import ChargeDynamics, QTPIE

energy = QTPIE(((1,3.,25.,1.,.224), (2,7.,28.,1.2,.5434)),
               cutoff=8., field=(.1,-.03,.02), total_charge=.1)
model = ChargeDynamics(energy, mass_by_type=((1,.3), (2,.7)))
```

Use `model` for the nested run-file specification. Parameter files are
expanded before saving, including both overlap-model files, and the
underlying long-range solver specification is embedded recursively.
The [CTIP example](../examples/dynamic-ctip.json) starts outside a soft
charge interval to demonstrate a continuous restoring charge force.
Its coefficients and nuclear/fictitious masses are explicit inputs.

## Complete charge equations

For a quadratic energy with effective electronegativity chi and symmetric
charge Hessian H, `charge_gradient(state)` returns `chi + H*q`, including
fixed sites. `ChargeDynamics` projects this gradient in the inverse-mass
metric only when advancing the selected charges. The selected sum is
`total_charge`; other charges remain fixed with zero charge velocity.
The wrapper can also select sites for standalone QTPIE/relative QEq,
whose equilibrium solver currently operates on all sites. All sites
still contribute to the overlap normalization and effective chi.

| Parent model | Terms retained in the charge gradient |
| --- | --- |
| `QTPIE`, `RelativeQEq` | Gaussian-overlap effective chi, relative uniform field, atomic hardness and tapered shielded Coulomb pairs |
| `StreitzMintmire`, `SlaterQEq` | Slater density/core integrals, shifted atomic hardness, each model's explicit cutoff and taper convention |
| `CTIP` | Shielded second-derivative shifted Coulomb pairs, atomic self correction and soft interval penalties |
| `LongRangeQEq` | Complete Ewald/analytic FFT charge response, backgrounds, exclusions, primitive-cell images, charge slabs and permanent-dipole linear potentials |

For CTIP, each interval `[low,high]` adds
`omega*(q-min(high,max(low,q)))^2`. Its derivative is
`2*omega*(q-min(high,max(low,q)))`. Charges may cross a bound; no clipping
or velocity reset occurs. Energy and gradient are continuous there,
while the charge curvature changes. The outer timestep must resolve
the resulting charge frequencies. The fictitious charge kinetic energy
is separate from nuclear temperature and spatial kinetic pressure.

For models exposing `energy_scale`, that factor multiplies the complete
charge gradient as well as energy, forces and cell work. Unlike an
equilibrium minimum, a finite-inertia trajectory changes when this
factor changes at fixed fictitious mass. Nuclear units and the fitted
charge-energy conventions are never converted implicitly.

Long-range response coefficients depend on geometry and permanent
moments, but not on the instantaneous charge vector. Their dynamic
cache is separate from the equilibrium solver's stability certificate.
Evaluating a physical charge gradient cannot cause a later equilibrium
solve to skip its constrained-Hessian check. Background and slab
neutrality requirements apply to the complete instantaneous state.
Analytic FFT differentiation is required by `LongRangeQEq` as before.

All parent restrictions remain: short-range models use one nearest image,
Slater/Streitz kernels retain their distinct cutoff conventions, overlap
models retain their overlap cutoff and laboratory-frame field, and
primitive-cell images are supported through the complete long-range
parent. Source Slater and overlap charge fixes enforce a zero selected
sum; native nonzero `total_charge` remains explicit. ACKS2's additional
kinetic-component constraints still require a separate propagator.
Auxiliary XL predictors and independent induced-dipole dynamics are
separate extensions.

## Validation and references

The [finished benchmark](../benchmarks/results/dynamic-charge-families/README.md)
uses independent manual charge energies for the short-range models and
unchanged source Ewald energy samples for the lattice functional. A
source Lepton NVE pair encodes each constrained charge Hamiltonian at
fixed nuclear geometry, with reduced mass `M1+M2`. CTIP includes its
explicit piecewise-quadratic penalties and a trajectory crossing a bound.
Harmonic controls are also checked against their analytic oscillator
curves and timestep convergence. Source charge fixes are compared only
at neutral equilibrium, rather than as finite-inertia trajectories.

Moving-nucleus continuations cover point, sphere and ellipsoid mechanics
under NVE, NVT and selected-axis NPT. Tests additionally check scaled
charge gradients, fixed external charges, soft-bound continuity,
long-range backgrounds/slabs, primitive-cell exclusions, permanent
dipoles, invalid equilibrium curvature and exact restart.

The [Slater/Streitz](streitz.md), [CTIP](ctip.md),
[overlap](overlap-charges.md) and [long-range QEq](longrange-qeq.md)
pages document the full energy definitions and intentional source
differences. The corresponding manual/source pairs consulted are
`doc/src/{pair_coul,fix_qeq,fix_qtpie_reaxff,fix_qeq_rel_reaxff}.rst`,
`src/KSPACE/pair_coul_streitz.cpp`,
`src/EXTRA-PAIR/pair_coul_ctip.cpp`,
`src/QEQ/{fix_qeq,fix_qeq_slater,fix_qeq_ctip}.cpp`,
`src/REAXFF/fix_qeq_reaxff.cpp` and the complete Ewald/mesh implementations,
at revision `06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
