# Electrostatics for an open-z slab

`Ewald` and `PPPM` accept `slab_factor`, the ratio of a vacuum-extended
reciprocal z length to the physical z length. With a factor greater than
one, they require periodic x/y and open z. The default `None` retains the
ordinary fully periodic solver. Both orthorhombic cells and cells with
an xy tilt are supported; xz and yz tilts are rejected.

```python
from matterweave import Cell, Ewald, State, evaluate

state = State((0,1), (1.,1.), ((1.,1.,1.),(2.,2.,2.)),
              ((0.,0.,0.),)*2,
              Cell((8.,8.,4.), periodic=(True,True,False)),
              charges=(1.,-1.))
result = evaluate(state, [Ewald(cutoff=2.5, alpha=.7, kmax=12,
                                slab_factor=3.)], virial=True)
```

```json
"box": [8, 7, 3],
"periodic": [true, true, false],
"potentials": [
  {"style":"pppm", "cutoff":2.5, "alpha":0.7,
   "mesh":[32,32,48], "order":8, "slab_factor":3}
]
```

Run the [four-charge example](../examples/charged-slab.json) with
`python3 -m matterweave --input examples/charged-slab.json --pressure`.
The example is an illustrative neutral slab in reduced units, without
confinement or an assigned material force field. Its short trajectory
stays inside the z bounds. Use suitable physical walls or reflecting
boundaries for longer runs. Every evaluation checks that all centers
remain in `0 <= z <= Lz`; an escaping center raises an error.

## Equations and geometry

Let `V` and `Lz` denote the physical volume and z length, and `f` the
slab factor. Reciprocal vectors, mesh assignment, reciprocal energy,
self terms and the uniform background use a fully periodic calculation
cell of volume `Ve=f*V` and z length `Le=f*Lz`. Real-space neighbors and
bare molecular corrections keep the physical displacement, with no
wrapping in z. Real cutoffs must fit within half every periodic x/y
face spacing; the physical open width imposes no cutoff restriction.
The virtual cell never changes the state, output bounds, pressure
volume or another potential's geometry.

For total charge `Q=sum(q_i)`, first moment `M=sum(q_i*z_i)` and second
moment `S=sum(q_i*z_i^2)`, the slab correction is

```text
U_slab = 2*pi/(Ve*dielectric) * (M^2 - Q*S - Q^2*Le^2/12)
F_iz_slab = -4*pi/(Ve*dielectric) * q_i*(M-Q*z_i)
F_ix_slab = F_iy_slab = 0
```

Neutral systems reduce to the Yeh-Berkowitz dipole correction. Net charge
requires `neutralizing_background=True`, retaining the ordinary Ewald
uniform-background energy plus the Ballenegger nonneutral slab terms.
Both corrections are divided by `dielectric`. The nonneutral formula
is invariant under a common shift of all z coordinates. The implementation
centers these coordinates before summing to reduce cancellation.

At fixed `slab_factor`, affine changes of the physical normal lengths
give `W_slab=(U_slab,U_slab,-U_slab,0,0,0)` in xx,yy,zz,xy,xz,yz order.
An allowed xy shear leaves the correction unchanged. The reciprocal and
background terms also retain their energy derivatives. Reported pressure
divides the complete cell work by the **physical** volume. The supported
geometry holds the Cartesian slab normal fixed; out-of-plane tilt/shear
deformations and a fully general noncentral stress tensor are outside
this feature's scope.

`special_bonds` subtracts one physical nearest-x/y bare intramolecular
interaction, including when it is outside the real cutoff. It leaves
the collective charge distribution and slab moments intact. Run files
inherit top-level exclusions in the usual way. `PeriodicImages` wrapping
is rejected for slab solvers; in-plane multiple real images in primitive
cells require a separate extension.

## Convergence, dynamics and continuation

The vacuum approximation is a finite-parameter approximation to isolated
slabs. Start with `slab_factor=3` and verify convergence as appropriate
for the geometry. A factor just above one is valid input but can leave
substantial interactions between slabs. Increase the reciprocal `kmax`
or z mesh resolution when increasing vacuum; a fixed grid spreads over
the entire extended length. Independently converge the real cutoff and
splitting parameter. No automatic accuracy selection, exact 2D Ewald
or dielectric interfaces are included. Separate native
[dipolar solvers](polar-mesh.md) support neutral combined charge/dipole
slabs with body torques and permanent-moment cell work.

Serial dynamics and NumPy fixed-cell NVE/NVT work with these solvers.
PPPM requires NumPy even with serial integration. Orthorhombic slabs
also support the existing `AxisNPT` on x/y, with z fixed. Isotropic,
full-axis and triclinic pressure modes require fully periodic geometry
and therefore reject an open-z slab. Parameters survive checkpoints,
staged protocols and continuation after deleting the original input.
Slab real pairs currently use the reference search; the FFT spectrum
cache remains available. MPI slab decomposition is not implemented.

## Validation and reference differences

The [benchmark results](../benchmarks/results/slab-electrostatics/README.md)
cover neutral and charged slabs, xy tilt, factors 2/3/4, dielectric
scaling, molecular exclusions, both mesh force modes, NVE/NVT trajectories,
xy pressure control and exact continuation. Independent checks verify a
two-site analytic correction, Cartesian gradients, every allowed normal
and xy cell derivative, common translations, serial/NumPy agreement,
open-z distances and timestep convergence of energy conservation.

LAMMPS `slabcorr()` adds slab energy and forces but omits its cell-work
tensor. Standard source Ewald also omits the uniform-background diagonal
virial. Native retains those energy derivatives. Source `coul/long` uses
an approximate erfc polynomial and rounded Gaussian-force prefactor;
native uses exact library functions. The benchmark retains raw source
differences and separately reports the differences after applying those
known source conventions. Source pressure-driven trajectories are not
used as matched native trajectories.

Manual and implementation references consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
[`doc/src/kspace_modify.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_modify.rst)
and `kspace_style.rst`; `src/KSPACE/ewald.cpp` and `pppm.cpp`
(`slabcorr`, extended reciprocal cell), `src/KSPACE/pair_coul_long.cpp`
and `src/ewald_const.h`. The manual cites Yeh and Berkowitz,
J. Chem. Phys. 111, 3155 (1999), and Ballenegger, Arnold and Cerda,
J. Chem. Phys. 131, 094107 (2009).

The [reciprocal-only validation](reciprocal-only.md) also isolates an actual
source analytic PPPM slab force discrepancy using zero/coul and finite
differences of the source mesh energy. Native analytic slab forces retain
the energy-gradient convention; the archived comparison distinguishes this
source force issue from background/slab pressure work.
