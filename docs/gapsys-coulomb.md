# Charge-dependent Gapsys Coulomb smoothing

`GapsysCoulomb` implements source `coul/cut/soft/gapsys`. Its activation
parameter controls a charge-dependent smoothing radius. At activation zero
the ordinary Coulomb potential is recovered; charges remain active.

```python
from matterweave import GapsysCoulomb

pair = GapsysCoulomb(activation=.3, radius_scale=2.5, charge_scale=1.,
                     dielectric=1.7, cutoff=3.5)
radius = pair.inner_radius(.3, -.2)
energy, force = pair.pair_values(.7, .3, -.2)
derivative = pair.activation_derivative(.7, first_charge=.3,
                                        second_charge=-.2)
```

Write `l=activation`, `a=radius_scale`, `s=charge_scale`, and
`Q=coupling*qi*qj/dielectric`. The smoothing radius and unshifted law are

```text
R = a*(1+s*abs(qi*qj))*l^(1/6)
U = Q/r,                         r >= R
F = Q/r^2,                       r >= R
U = Q*(r^2/R^3 - 3*r/R^2 + 3/R), r < R
F = Q*(3/R^2 - 2*r/R^3),         r < R
```

Radius scale and charge scale are strictly positive, with length and inverse
charge-squared units respectively. Dielectric is positive, coupling is
nonnegative, and activation lies in `[0,1]`. Molecular weights, dielectric
and coupling do not enter `R`. Only the physical charge product sets its
charge-dependent part. Coupling defaults to one in consistent reduced units;
other conventions require an explicit Coulomb conversion factor.

Energy and its first two radial derivatives agree at `r=R`.
`activation_derivative` differentiates raw energy at fixed charges before
cutoff shifts: it is zero outside the smoothing radius and equals
`-Q*(1-r/R)^2/(2*l*R)` inside. It vanishes at the transition boundary and
in the zero-activation limit for any positive separation.

At a smoothed overlap, raw radial energy and radial force are finite but
the nonzero force has no Cartesian direction. State evaluation therefore
rejects charged overlaps. Either zero charge or zero coupling gives zero
energy and force, including overlap. An unsmoothed charged overlap fails.
`radial(r)` uses unit charges; `pair_values` and `activation_derivative`
accept explicit charges; state evaluation always uses current owner charges.

Native always respects the configured finite cutoff. `cutoff_mode` supports
`none`, `energy_shift`, and `force_shift`; source comparisons use `none`.
The shifted options are additional conservative native choices. There is
no reciprocal-space term, background, or tail correction. The smoothing
radius may exceed the cutoff; the native interaction still ends at cutoff.

`RadialMixture` accepts complete explicit typed Gapsys rows and independent
pair activations. Cross-activation mixing and source coefficient import are
not inferred. `SpecialBonds` uses Coulomb weights independently of LJ
weights. Zero-weight pairs are skipped before core evaluation. `PeriodicImages`
includes complete finite-cutoff images and half self images, and
`ImageSpecialBonds` supplies physical image exclusions. Owner and neighbor
limits default to one million; common image-range restrictions apply.

Exact rational sixth powers choose the inner/outer branch. The small gap
`R-r` is rationalized using `R^6-r^6` before rounding, preserving a finite
activation derivative even when the displayed radius equals the separation.
Dimensional contractions and a 120-digit sixth root retain finite values
across underflowing squared distances and large charge/radius products.
An unrepresentable diagnostic radius from `inner_radius` fails explicitly;
energy/force evaluation can still retain finite values at that radius scale.
Nonrepresentable final requested energies, forces or derivatives fail.

Run files use `style: "gapsys_coulomb"` with the constructor fields and
explicit or imported physical charges. Potential-list and potential-mapping
forms are supported. Checkpoints retain all parameters, charges, physical
and rotational state, cell, pressure, bath phase and protocol progress.
Examples are [point particles](../examples/gapsys_coulomb.json) and
[oriented bodies](../examples/gapsys_coulomb_body.json).

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP soft-potential manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [pair_coul_cut_soft_gapsys.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_coul_cut_soft_gapsys.cpp).
The law, charge-dependent radius, dielectric and special-Coulomb weighting
were checked against both references.

Source tests its inner branch before checking the outer cutoff. When `R`
exceeds the cutoff, a pair inside the neighbor skin can receive a source
force outside the configured cutoff. Native always truncates at cutoff.
Source also loses small squared distances and produces undefined values
for zero-charge overlaps. Separate actual source audits document those
cases. Ordinary matched controls keep the inner radius below cutoff.
Source files and reference executables are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.gapsys_coulomb \
  --lmp build/reference-fep/lmp --out /tmp/gapsys-coulomb-results
```

The [saved benchmark](../benchmarks/results/gapsys-coulomb/README.md) retains
charged uniform/typed trajectories, molecular weights, combined LJ/Coulomb
controls, tilted cells, primitive images versus source supercells,
independent high-precision kernels/derivatives and exact continuations.
Cartesian and affine finite differences independently verify conservative
forces and pressure work.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
