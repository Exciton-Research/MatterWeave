# Constant velocity-gradient cell flow

CellFlow evolves restricted-cell row vectors by H_new=H_old*exp(G*dt), where
G is a constant lower-triangular velocity-gradient tensor. It includes the
coupling of axial stretching and simultaneous shear in the documented flow
equations of source fix deform's erate/rescale style.

```python
from matterweave import CellFlow

control = CellFlow(axial_rates=(.02,-.01,-.01),
                   shear_rates=(.015,-.007,.011), particles=(0,1))
```

axial_rates gives Gxx,Gyy,Gzz; shear_rates gives Gyx,Gzx,Gzy, corresponding to
xy,xz,yz cell tilts. All six rates are finite and have inverse-time units.
velocity_gradient returns the full lower-triangular tuple. For lengths L and
tilts T, the equations are

```text
dLx/dt = Gxx*Lx              dLy/dt = Gyy*Ly       dLz/dt = Gzz*Lz
dTxy/dt = Gxx*Txy + Gyx*Ly
dTyz/dt = Gyy*Tyz + Gzy*Lz
dTxz/dt = Gxx*Txz + Gyx*Tyz + Gzx*Lz
```

In particular, simultaneous xy and yz flow generates an xz contribution even
when Gzx=0. Existing tilts also stretch with their first axial direction.
Volume evolves as V_new=V_old*exp(trace(G)*dt), so zero trace preserves the
physical volume to numerical precision. This is a geometric flow operator,
without a pressure feedback law or conserved extended energy.

## Time propagation and coordinate conventions

The model propagates the complete constant matrix exponentially over each
executed dt. It does not infer a phase from the absolute step; variable-dt
protocols therefore integrate the actual sum of executed timesteps. This
incremental clock differs from source's initial-box/current-dt axial clock
when a timestep changes. Checkpoints retain the current cell and embedded
rates; no original inputs or reference cell are needed.

The exponential increment exp(G*dt)-I is evaluated using lower-triangular
Taylor products, diagonal scaling and repeated squaring of the increment.
A fixed 2,048-digit decimal context protects finite dimensional products and
cancellations; final contractions use fractions before conversion. Repeated
rate/timestep combinations reuse a bounded cache. Tiny increments remain
available even when exp(rate*dt) alone would round to one, and large shear or
compensated axial exponentials can yield finite physical cells despite
unrepresentable dimensionless intermediates. Axial exponents beyond +/-1,500
are rejected; at least one required length then cannot remain representable
for finite binary64 input lengths. Required cell lengths, volume, increments
and positions must remain finite and the lengths/volume positive.

Coordinate remap x/none, optional selected particles, midpoint-origin
conversion, continuous unwrapped inactive coordinates and unchanged body
shape/orientation follow [prescribed deformation](cell-deformation.md).
Velocities are unchanged by the cell operation, while integrators retain
pre-remap forces, energy and virial. Point/sphere/body NVE, NVT and Langevin
runs, pressure output on/off, variable-dt protocols, YAML output and complete
checkpoints are supported. Another cell operator, Nose-Hoover NPT,
custom/registered integration or RATTLE cannot share cell control. Native
flow does not implement general rotated cells, velocity-boundary remapping,
automatic box flips or a streaming thermostat.

## Source agreement and equation audit

Native exact propagation intentionally differs from the source routine's
finite-step split integration for general mixed axial/shear flows. Ordinary
comparison gates use subfamilies for which the source update agrees with the
constant-gradient equations: pure shear, pure axial stretching without an
initial yz tilt, and compatible mixed flows with constant relevant transverse
lengths. Both initial cell geometries and all/selected/no remapping are tested.
These gates do not assert finite-step equivalence for arbitrary mixed flows.

Ten additional source equation audits use Gxx=.2,Gyy=Gzz=-.1,Gyx=.15,
Gzx=Gzy=0, initial Txy=.3,Txz=-.2, and initial Tyz=0 or .1. Five decreasing
timesteps compare each actual source result with the independent analytic
matrix solution. Native cell error is zero after final floating conversion.
The source xz error per unit time approaches .0003333333333333 when Tyz=.1,
instead of vanishing. Its first shear half-step consumes h_rate[5] including
Gxx*Txy, adding the unwanted term Gxx*Txy*Tyz/(2*Ly). With initial Tyz=0 this
bias is absent and the source xz error per time tends to zero. Other source
split-integration errors are also retained in the full cell records.

The source KOKKOS update delegates to the same base update_box method;
deform/pressure uses the base apply_strain path for prescribed strain.
These paths were inspected. The source build and source files remain
unchanged; the audit is separate from the ordinary agreement gates.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[fix deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst), erate/rescale vector-flow
equations and split order; [fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp),
apply_strain and update_domain; [KOKKOS delegate](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_deform_kokkos.cpp);
and [deform/pressure](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_deform_pressure.cpp).

The [benchmark](../benchmarks/cell_flow.py) and
[raw controls](../benchmarks/results/cell-flow/README.md) contain 192 matched
source controls and 2,496 actual trajectory frames, 33 independent analytic/
range controls, 21 native geometry/protocol controls, 222 exact physical
checkpoint continuations and ten separate source equation audits. Independent
100-digit divided-exponential formulas cover equal, repeated and distinct
axial rates; unit tests also check large/small increments and exact cancellation.
Maximum ordinary source position error is 7.11e-15, cell error 8.05e-15,
force error 4.86e-16 and energy error 7.78e-16. Independent geometry error is
below 8.89e-16. All raw values and actual source inputs are retained.

[Flow temperature helpers](flow-thermal.md) use a prepared State and CellFlow
model to sample streaming, observe thermal motion and rescale selected thermal
velocities. They do not add a potential style or install a thermostat.
