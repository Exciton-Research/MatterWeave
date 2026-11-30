# Bond-angle cross interactions

`CrossAngles` / `cross_angles` implements source `angle_style cross`:

```text
U = Kss*(r-r0)*(s-s0)
    + (Kbs0*(r-r0)+Kbs1*(s-s0))*(theta-theta0)
```

Angle rows are `(i,j,k,type)` with central atom `j`. Coefficients are
`(type,Kss,Kbs0,Kbs1,r0,s0,theta0)`. Native equilibrium angles use radians;
source `cross` rows use degrees for the last value. Other coefficients
retain their input units and may be signed. All parameters must be finite.
The model contains only these cross terms; other bond and angle energies
can be composed explicitly.

The first endpoint uses `Kbs0,r0`; the last uses `Kbs1,s0`. Endpoint order
is preserved. Exchanging endpoints together with both corresponding
parameter pairs leaves the interaction unchanged. Reversing endpoints
without exchanging asymmetric parameters defines a different interaction.

```python
from matterweave import CrossAngles
potential = CrossAngles(((0, 1, 2, 1),),
                        ((1, .4, .2, -.3, 1., 1.3, .8),))
```

Both bond lengths and the angle use the molecular minimum-image arms.
Analytic radial and angular forces provide complete cell work. Angular
geometry uses normalized cross products and `atan2`, without a sine floor.
Collinear arms with zero angular coupling retain their radial forces;
nonzero angular coupling at collinearity is a Cartesian cusp and fails
explicitly. Zero-length arms and nonfinite results fail.

## Source import and continuation

The [runnable example](../examples/cross-angles.json) uses:

```json
"potentials": {
  "cross_angles": {"topology": "system", "lammps_coefficients": "cross"}
}
```

Source rows are `type Kss Kbs0 Kbs1 r0 s0 theta0`; only the last value is
converted from degrees. `LammpsData.typed_coefficients('Angles','cross')`
exposes the same conversion. Both JSON forms accept explicit or imported
coefficients and selected topology types. Saved protocols/checkpoints
embed all parameters and preserve endpoint order, so continuation does not
require the original input files.

## Validation and source references

The [benchmark](../benchmarks/cross_angles.py) and
[archived results](../benchmarks/results/cross-angles/README.md) retain 56
matched source controls and 272 frames. Cases isolate each coupling, combine
signed coefficients, reverse endpoint roles, scan lengths/angles, and cover
NVE/NVT/NPT and collinear pure radial interactions. One hundred eight
independent energy/radial/angular-work checks verify all three derivatives.
Twelve additional native point/sphere/body ensembles include Langevin.
All 30 dynamic controls continue exactly; NVE refinement ratios approach four.
Tests add Class II equivalence, isotropic work, Cartesian/all-nine affine
derivatives, winding, endpoint order and deleted-input protocols.

A separate three-deck small-sine audit retains unchanged source output:
source angular work is `-.0005` while its negative energy derivative is
approximately `-.0500044`. Native work `-.05` agrees with its energy
derivative within `2.64e-11`. Matched controls require no force or energy
correction. No parent source code is changed.

The consulted [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cross.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/angle_cross.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
