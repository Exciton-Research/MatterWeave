# FFT dipolar electrostatics and slabs

`DipolePPPM` (`dipole_pppm`) adds native FFT electrostatics for permanent
charges and body-fixed dipoles. It includes charge-charge, charge-dipole
and dipole-dipole forces, body torques and all nine periodic cell-work
components. It uses NumPy and the existing rigid-body integrators; LAMMPS
is not a runtime dependency. Both `DipoleEwald` and `DipolePPPM` also
support open-z slabs through `slab_factor`, including
[charged dipolar slabs](charged-dipole-slabs.md) with explicit backgrounds.

```python
from matterweave import DipolePPPM

pair = DipolePPPM(3.5, ((1,.02,.03,.04),(2,.03,-.01,.02)),
                  alpha=.7, mesh=(32,32,48), order=8)
```

```json
{"style":"dipole_pppm", "cutoff":3.5, "alpha":0.7,
 "mesh":[32,32,48], "order":8, "differentiation":"analytic",
 "dipoles":[[1,0.02,0.03,0.04],[2,0.03,-0.01,0.02]]}
```

Use the same type-to-body-moment mapping, semiaxes, quaternions, angular
momenta and reduced units as [direct dipolar Ewald](dipole-ewald.md).
A spherical body uses three equal semiaxes. Every particle type needs a
moment row; use a zero vector for a charge-only type. Charges come from
the state or run file. Add LJ or Gay-Berne repulsion separately.

## Mesh controls and derivatives

| Parameter | Meaning |
| --- | --- |
| `cutoff` | Positive damped real-space cutoff. |
| `alpha` | Positive Ewald splitting parameter; default .8. |
| `mesh` | Three integer FFT dimensions, each at least `max(4,order)`; default 32x32x32. |
| `order` | Cardinal B-spline assignment order, 2 through 8; default 6. |
| `differentiation` | `analytic` (default) or `ik`. |
| `dielectric` | Positive divisor of every electrostatic contribution; default 1. |
| `include_charge_charge` | Include pure charge interactions; default true. Mixed and dipolar terms always remain. |
| `neutralizing_background` | Permit net charge in periodic cells or slabs; default false. |
| `special_bonds` | One nearest bare molecular correction, using Coulomb weights for every multipole term. |
| `slab_factor` | Optional vacuum extension ratio greater than one for open-z slabs. |

There is no direct reciprocal `kmax` parameter in the mesh constructor or
checkpoint specification. Mesh, assignment, splitting and real cutoff
are explicit convergence controls, not an automatic accuracy request.
The scalar real-space search remains a reference kernel; FFT acceleration
does not accelerate that pair loop or supply MPI decomposition.

Four densities place charge and the three laboratory polarization
components on the same B-spline grid. With negative-exponent FFTs,

```text
Q = FFT(sum_i w_i*q_i)
P_a = FFT(sum_i w_i*mu_ia)
R = Q - i*sum_a k_a*P_a
E_mesh = (1/2)*sum_k G(k)*|R(k)|^2
```

The alias-corrected Green function `G` and omitted even-grid Nyquist planes
follow the [native charge mesh](mesh-electrostatics.md). The complete
charge/dipole structure factor retains mixed correlations. Analytic
forces differentiate the same assignment weights and energy; body torques
differentiate the laboratory moments. The `ik` mode interpolates spectral
fields and field gradients instead, preserving total force to roundoff
while differing from the discrete energy gradient by mesh error. Both
modes converge toward direct dipolar Ewald.

Cell work includes the derivative of the kernel and of `k.mu`, with
physical moments held fixed during strain. The latter gives a generally
nonsymmetric tensor. Lower shear components are retained for conservative
triclinic and nonhydrostatic dynamics. Real, self, background, molecular
and image terms use the direct solver's analytic conventions.

With `include_charge_charge=False`, pure charge energy, force, self and
background terms are omitted. The mixed energy is formed as
`|D|^2+2*Re(conj(Q)*D)`, where `D=R-Q`, rather than subtracting large
charge-square energies. A separate `PPPM` charge solver with the same
mesh controls recomposes the complete native mesh interaction. Existing
QEq models reject composition because they do not include dipole fields
in their charge minimum. Induced moments are not implemented.

## Slab geometry and mechanical work

Set `slab_factor=3` and use `Cell(...,periodic=(True,True,False))` for a
neutral slab, optionally with xy tilt. As in
[charge slabs](slab-electrostatics.md), reciprocal calculations use the
vacuum-extended cell while real and molecular distances retain open z.
Centers must stay within the physical z bounds. xz/yz tilts, wrapping
with `PeriodicImages` are rejected. Net-charged dipolar slabs require the
explicit background and [complete density-moment correction](charged-dipole-slabs.md).
Increasing vacuum also requires converging z mesh resolution or direct
`kmax`. Fully periodic dipolar calculations still support charged
backgrounds; this restriction applies to slabs.

Let `Mq=sum(q_i*z_i)`, `P=sum(mu_i)`, `M=Mq+Pz` and
`c=2*pi/(V_extended*dielectric)`. For net-neutral charges,

```text
U_slab = c*M^2
F_iz_slab = -2*c*q_i*M
field_slab = (0,0,-2*c*M)
torque_i_slab = mu_i cross field_slab
Wxx = Wyy = U_slab
Wzz = U_slab - 2*c*Mq*M
Wxz = 2*c*M*Px; Wyz = 2*c*M*Py
Wxy = Wyx = Wzx = Wzy = 0
```

Unlike the charge-position moment, physical permanent dipoles do not
scale with cell lengths. Treating the entire slab moment as a dilating
coordinate would give incorrect normal pressure. The upper shear terms
are the tensor continuation under a co-deforming slab normal and balance
the slab field's body torques. The supported simulation geometry keeps
the normal along Cartesian z; out-of-plane tilted slabs remain outside
scope. Pressure uses the physical volume.

Mixed-only slabs retain `c*(Pz^2+2*Mq*Pz)` and use `Pz` in the charge
force instead of `M`. Their field and torque still use `M`. Adding the
separate charge-only slab exactly recomposes the complete interaction.

The [runnable slab example](../examples/dipolar-slab.json) uses four
neutral-total-charge spherical bodies in reduced units:

```sh
python3 -m matterweave --input examples/dipolar-slab.json \
  --backend numpy --pressure --checkpoint slab.npz
```

It is an illustrative short trajectory, without confinement or a
material-specific parameter assignment. Provide appropriate walls for
longer runs. Fixed-cell NVE, NVT and rotational Langevin use the existing
body dynamics. Orthogonal slabs support selected x/y pressure control
with z fixed. Fully periodic mesh bodies support all existing pressure
modes. Both solvers retain settings, forces, torques and bath/piston
state across checkpoints and staged protocols. Slab parameters are
embedded; the original input need not remain present.

## Validation and source conventions

[Reproducible results](../benchmarks/results/polar-electrostatics/README.md)
include 44 comparisons with unchanged LAMMPS direct Ewald, 140 snapshots,
mixed and pure dipoles, charge-only controls, charged backgrounds,
molecular weights, both mesh force modes, xy-tilted/orthogonal slabs,
NVE/NVT trajectories and 19 exact benchmark continuations. Independent
tests cover every Cartesian/orientation gradient, all nine periodic
cell derivatives, allowed slab derivatives, a cubic single-dipole
Lorentz energy, primitive-cell self images, charge decomposition,
mixed-only linearity, timestep convergence and every supported ensemble.

Source real-space erfc approximations and background/slab virial
differences remain visible in raw results. Separate same-state checks
account for those documented formulas. Native mesh interpolation and
Green functions differ from source PPPM, so the benchmark compares
against converged **source direct Ewald**, rather than claiming identical
mesh trajectories. Native quaternion splitting and source sphere DLM
also have distinct finite-timestep behavior.

Manual and source references consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
`doc/src/kspace_style.rst` (PPPM/dipole and mixed charges),
[`pair_dipole.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst),
`kspace_modify.rst`; `src/KSPACE/pppm_dipole.cpp` (mesh fields, torque,
slab correction), `ewald_disp.cpp` (combined charge/dipole correction
and slab restrictions), `ewald_dipole.cpp`, and
`src/DIPOLE/pair_lj_cut_dipole_long.cpp` (real kernels).
The source manual cites Cerda et al., J. Chem. Phys. 129, 234104 (2008)
for dipolar PPPM and Toukmaji et al., J. Chem. Phys. 113, 10913 (2000)
for direct Ewald. Native charged slabs extend the complete first/second
charge-density moments; their separate validation and differences from
source charged-slab implementations are documented in
[charged-dipole-slabs.md](charged-dipole-slabs.md).
