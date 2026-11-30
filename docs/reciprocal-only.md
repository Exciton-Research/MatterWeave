# Reciprocal-only electrostatic contributions

ReciprocalEwald and ReciprocalPPPM evaluate the Fourier/mesh, self,
neutralizing-background and optional slab contributions without the
real-space Coulomb term. They represent source pair_style zero/coul with
Ewald or PPPM at explicit fixed splitting parameters.

```python
from matterweave import ReciprocalEwald, ReciprocalPPPM

fourier = ReciprocalEwald(alpha=.7, kmax=12)
mesh = ReciprocalPPPM(alpha=.7, mesh=(32,32,32), order=8,
                      differentiation='analytic')
```

This is a partial electrostatic model useful for inspecting solver
contributions and matching zero/coul systems. Its energy and forces depend
on alpha. Increasing reciprocal resolution alone does not turn it into a
complete Coulomb interaction. The ordinary Ewald and PPPM classes retain
their complete real-plus-reciprocal energy convention.

## Included terms

At fixed alpha and dielectric d, the direct reciprocal energy uses the
existing native Fourier convention:

    U_fourier = 2*pi/(V*d) * sum(k != 0,
        exp(-k**2/(4*alpha**2)) * |sum_i q_i exp(i*k.x_i)|**2 / k**2)
    U_self = -alpha/(sqrt(pi)*d) * sum_i q_i**2
    U_background = -pi*Q**2/(2*alpha**2*V*d)

The direct sum uses the declared cubic integer range [-kmax,kmax]^3,
with paired opposite wavevectors. PPPM uses its configured finite FFT mesh,
assignment order and Green function in place of the direct Fourier sum.
Both add the same self and background terms. A nonneutral cell requires
neutralizing_background=True. Self energy is position independent at fixed
alpha but is still part of the reported potential energy.

The real-space erfc(alpha*r)/r pair contribution is absent, as are bare-pair
molecular exclusion corrections. special_bonds on either reciprocal class
is rejected. A separate ZeroPair can retain a neighbor graph and its weights
without changing this reciprocal contribution, matching source zero/coul.
Other explicitly composed native force models keep their own meaning.
These classes are not accepted as complete LongRangeQEq charge kernels.

Force evaluation does not form real pair separations or build real neighbor
lists. Coincident opposite charges have zero Fourier density and force,
finite self energy, and no divergent real pair term. The positive cutoff
setting is retained for source configuration metadata and does not affect
results at fixed alpha and reciprocal resolution. PPPM skin is likewise
unused by this contribution. Source automatic accuracy selection can choose
alpha from a cutoff; native solvers always use explicitly configured values.

## Cells, force modes and pressure

Fully periodic orthorhombic and triclinic cells use the existing native
[Ewald](native-coverage.md) and [PPPM](mesh-electrostatics.md) conventions.
ReciprocalPPPM requires NumPy. differentiation='analytic' gives the gradient
of the finite mesh energy. differentiation='ik' instead preserves total
momentum to roundoff; its finite mesh forces need not equal that gradient.
Native analytic differentiation also supports tilted cells, extending the
consulted source PPPM restriction. Native assignment orders range from two
through eight; the consulted source PPPM supports two through seven. Matched
source PPPM controls use order seven.

slab_factor selects periodic x/y and open z, extending the reciprocal cell
in z and adding the neutral or nonneutral slab correction. Only xy tilt is
allowed. With centered z moments M=sum(q*z), M2=sum(q*z*z), padded volume V
and padded height H, the additional energy is

    U_slab = 2*pi/(V*d) * (M*M - Q*M2 - Q*Q*H*H/12)

Slab particles must remain inside the physical z bounds. See
[slab geometry and cell work](slab-electrostatics.md). Pressure includes
consistent derivatives of the background and slab energies. At fixed alpha,
background adds U_background to each diagonal virial. Slab work adds
(U_slab,U_slab,-U_slab) to the three diagonal components. The consulted source
omits these cell-work terms; source comparisons record the raw discrepancy
and independently add these known corrections before checking agreement.
No real-space erfc approximation correction is needed for these models.

## Input and continuation

```json
{"style": "reciprocal_ewald", "alpha": 0.7, "kmax": 12}
```

```json
{"style": "reciprocal_pppm", "alpha": 0.7,
 "mesh": [32,32,32], "order": 8, "differentiation": "analytic"}
```

Native force sums, scalar/direct and NumPy evaluation, minimization,
thermostats and supported pressure control accept these registered classes.
All splitting, resolution, force-mode, dielectric, neutrality and slab
settings are embedded in native checkpoints and staged runs. Original input
files are unnecessary for continuation. No source binary restart import is
performed. Resource and numerical limits are those of the underlying direct
or mesh solver, including representable charge contractions and cell volume.

The [mesh input](../examples/reciprocal_only.json),
[direct input](../examples/reciprocal_ewald.json), and
[trajectory runner](../examples/reciprocal_only.py) use fixed charges and
explicit parameters. The examples intentionally evaluate a partial energy.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[pair_style zero/coul](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_zero.rst),
[pair_zero_coul.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zero_coul.cpp),
[kspace_style](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst),
[ewald.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald.cpp), and
[pppm.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pppm.cpp). Native retains the documented native
Fourier/mesh discretization and adds portable parameters and consistent
background/slab cell work. Source zero/coul supplies the Coulomb cutoff and
compatibility flags while computing no pair interactions.

The [benchmark](../benchmarks/reciprocal_only.py) and
[raw results](../benchmarks/results/reciprocal-only/results.json) compare
48 matched source trajectories (240 frames), crossing direct/analytic/ik
solvers, periodic/slab geometry, neutral/nonneutral charges, two cells and
two molecular weight settings. Native analytic mesh controls in tilted cells or slabs use converged source
Ewald references. Source PPPM rejects analytic triclinic mode, and its
analytic slab forces have the separate numerical issue described below.
These references are recorded separately from actual source PPPM controls.

Independent real-pair decomposition checks verify the omitted energy,
forces and virials without using the native real-space kernel. Two closed
100-digit Fourier-shell controls check opposite half-cell sites and a single
charge, including self and background energy. Force and allowed cell-strain
derivatives cover periodic and charged/neutral slab configurations.
Native NVE/NVT/NPT, coincident-charge and deleted-input protocol controls
verify complete checkpoint continuation. Sixty-four full-solver snapshots
also remain byte exact after adding the direct solver's real-space hook.

Two actual source analytic-slab audits compare force with central differences
of the source's own mesh energy. For the neutral control, source force_z is
0.3735132656 while the negative energy gradient is 0.1461132763; native agrees
with that gradient within 1.124e-11. The charged control's native discrepancy
is 1.639e-11 while source differs by 0.05123. Source fieldforce_ad uses
nz_pppm/physical_z to scale the z derivative, while its charge assignment
and Green function use slab-padded z. Removing the known slab force,
rescaling the mesh force by the padding factor and restoring the slab force
reduces discrepancies below 1.614e-8, consistent with the remaining mesh
self-force convention. Raw source energy perturbations, forces and corrected
diagnostics remain in the archive. These affected source forces are not
used as the analytic slab agreement oracle.
