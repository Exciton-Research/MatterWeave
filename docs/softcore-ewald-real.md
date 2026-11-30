# Screened soft-core Coulomb real-space interactions

`SoftCoreEwaldReal` implements the real-space part of source
`coul/long/soft`. It combines a Beutler soft denominator with Ewald screening
at the true physical separation. Reciprocal, self and background terms are
explicit separate models.

```python
from matterweave import SoftCoreEwaldReal, ReciprocalEwald

real = SoftCoreEwaldReal(activation=.3, exponent=2., softness=.5,
                         screening=.8, dielectric=1.7, cutoff=3.5)
reciprocal = ReciprocalEwald(cutoff=3.5, alpha=.8, kmax=12,
                             dielectric=1.7, neutralizing_background=True)
potentials = [real, reciprocal]
energy, force = real.pair_values(.7, .3, -.2)
derivative = real.activation_derivative(.7, first_charge=.3, second_charge=-.2)
```

Write `l=activation`, `n=exponent`, `a=softness`, `g=screening`,
`Q=coupling*qi*qj/dielectric`, and `w` for the Coulomb molecular weight.
The raw real-space law is

```text
D = a*(1-l)^2 + r^2
C = erfc(g*r) - 1 + w
G = 2*g*exp(-(g*r)^2)/sqrt(pi)
U = Q*l^n*C/sqrt(D)
F = Q*l^n*(C*r/D^(3/2) + G/sqrt(D))
```

The Gaussian force term follows the true-distance screening derivative.
Molecular weights subtract the bare soft-core interaction; they do not
multiply the screened kernel. Consequently a zero-weight pair can have a
nonzero real-space correction, which is needed when composing the separate
reciprocal contribution. LJ weights are independent and do not affect it.
`pair_values` and `activation_derivative` accept `coulomb_weight` explicitly;
state evaluation reads the physical molecular/image graph.

Activation lies in `[0,1]`, exponent and dielectric are positive, softness
and screening are nonnegative, and coupling is nonnegative. Softness has
length-squared units and screening has inverse length units. Coulomb weights
lie in `[0,1]`. Coupling defaults to one in consistent reduced units; match
conversion and dielectric conventions in both real and reciprocal terms.
Screening must match the separately configured reciprocal split parameter.
The native zero-screening limit is exactly the weighted
[cut soft-core Coulomb](softcore-coulomb.md) law.

Activation zero disables this real-space component. Explicit charges and
reciprocal models remain as configured. To annihilate a full charged site,
set up the charge path as well as the soft-core real interaction. The example
above includes the ordinary reciprocal, self and neutralizing-background
terms; a neutral system can instead use the reciprocal model's default
background policy. `ReciprocalPPPM` is another available reciprocal model.

`activation_derivative` differentiates raw energy at fixed charges and
separation before cutoff shifts. At positive activation and separation it is

```text
dU/dl = U*(n/l + a*(1-l)/D)
```

At zero activation, exponent one gives `Q*C/sqrt(D)`, larger exponents give
zero, and smaller exponents diverge when the coefficient is nonzero.
Zero charges or coupling disable the contribution before singular limits.
A softened charged overlap usually has a finite nonzero radial force with
no Cartesian direction, so state evaluation rejects it. This also applies
to a zero-weight softened overlap when screening is nonzero.

An active unsoftened zero-weight overlap has the regular screened-exclusion
limit `U=-2*g*Q*l^n/sqrt(pi)` and zero force. With positive softness, the
fixed-overlap activation derivative at activation one is undefined because
of the discontinuous joint endpoint limit and reports an error. An active
unsoftened positive-weight overlap fails. The zero-coupling/zero-charge
cases remain zero.

Finite cutoffs support `none`, `energy_shift`, and `force_shift`; source
comparisons use `none`. Shifted choices are additional conservative native
laws. No tail correction is added. Molecular corrections apply inside the real cutoff,
following this source style. `RadialMixture` accepts complete explicit
typed rows and independent activations. Source coefficient mixing/import is
not inferred. `PeriodicImages` includes all finite-cutoff images and half
self images; physical image exclusions use `ImageSpecialBonds`. Apply molecular
corrections to the real component, once. Owner and pair limits default to one
million; common minimum-image and image-range bounds apply.

The kernel uses the stable screened functions of [EwaldReal](ewald-real.md),
exact rational dimensional contractions and a 120-digit soft denominator.
Small-separation and large-screening limits retain finite values even when
squared distances, separate charge factors or exponentials leave float range.
Nonrepresentable final requested values fail explicitly.

Run-file style is `softcore_ewald_real`, in potential-list or mapping form,
with constructor fields. Checkpoints retain parameters, charges, full forces,
cell work, body state, bath phase and protocol progress. Examples cover
[real-space points](../examples/softcore_ewald_real.json),
[real-space bodies](../examples/softcore_ewald_real_body.json), and
[full direct-Ewald composition](../examples/softcore_ewald_full.json).
With NumPy installed, run [the example script](../examples/softcore_ewald_real.py)
with `--input` and a new `--out` trajectory path.

## Source references and validation

References use revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [pair_coul_long_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_coul_long_soft.cpp).
The softened denominator, true-distance screening, Gaussian force factor,
physical charges and bare-soft-core molecular correction were checked
against both references and independent energy derivatives.

Source uses its polynomial complementary-error-function approximation;
native uses the stable true screened kernels. Their small differences are
reported, rather than enforcing exact source equality. The independent
high-precision law and Cartesian/affine finite differences verify native
conservative forces and cell work separately. Source direct Ewald includes
the nonneutral background energy but omits its diagonal pressure. Native
includes `-pi*Qtotal^2/(2*g^2*V^2*dielectric)`. An actual source energy-volume
finite difference verifies the native result; benchmark pressure comparisons
apply this analytic source correction and retain raw values separately.
See also [the source Ewald implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald.cpp). Source also loses extreme
squared distances and screened products, and produces undefined excluded
or zero-charge overlap values; separate actual source audits retain those
cases. Source files and executables are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_ewald_real \
  --lmp build/reference-fep/lmp --out /tmp/softcore-ewald-results
```

The [saved benchmark](../benchmarks/results/softcore-ewald-real/README.md)
retains uniform/typed charged trajectories, independent LJ and Coulomb
weights including zero, LJ overlays, reciprocal-Ewald composition,
orthogonal and tilted cells, primitive images versus supercells,
high-precision kernels and complete physical continuations.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
