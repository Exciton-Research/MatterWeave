# Tersoff with screened nuclear repulsion

`TersoffZBL` and `TersoffZBLMixture` add the source `tersoff/zbl`
interaction to native covalent models. They preserve the original
environment-dependent bond order and blend the entire pair energy with
screened nuclear repulsion using `f=1/(1+exp(-switch_rate*(r-switch_distance)))`.
Both the radial switch derivative and the bond-order response contribute
to forces and cell work.

```python
from matterweave import TersoffZBL, TersoffZBLMixture

silicon = TersoffZBL.from_file('SiC.tersoff.zbl', element='Si')
mixture = TersoffZBLMixture.from_file(
    'SiC.tersoff.zbl', type_elements=((1,'Si'),(2,'C'),(3,'Si')))
```

A mixture file has the ordinary fourteen Tersoff coefficients followed by
`z1 z2 switch_distance switch_rate` after its three element labels. Every
active ordered element triplet is required. Multiple native types may map
to one element. Single-element files select the requested triple. Run
files use `tersoff_zbl` with `file` and `element`, or
`tersoff_zbl_mixture` with `file` and `type_elements`. Parsed coefficients
are embedded before checkpointing, so continuation needs no original file.

The screening length is
`a=.8854*bohr_radius/(z1**.23+z2**.23)`. The screened energy is
`coulomb_constant*z1*z2/r * sum(c*exp(-b*r/a))`, with `(c,b)` equal to
`(.1818,3.2),(.5099,.9423),(.2802,.4029),(.02817,.2016)`.
The default `bohr_radius=.529` and
`coulomb_constant=1/(4*pi*.00552635)` reproduce source metal-unit
constants. Coefficients use eV and Angstrom with those defaults. Other
consistent units require explicitly converted coefficients and constants;
the reader does not infer units from comments. Native mass and time obey
`energy=mass*length**2/time**2`, and temperature is in energy units.

As in the source implementation, neighbor interactions stop at Tersoff
`R+D`. The small remaining screened tail is therefore truncated there;
no additional energy shift is inferred. Native repulsion follows the
directed half-pair energy formula. Source validation uses symmetric
repulsive pair coefficients, as in the distributed SiC fit, to avoid
source pair-order selection conventions for asymmetric repulsion.
Minimum-image many-body geometry retains the half-face cutoff bound.
Native `None`/JSON `null` mappings omit both central and neighbor terms;
see [ignored covalent types](covalent-null.md). Multiple-image reactive
graphs require separate support. [ShiftedTersoff](shifted-tersoff.md) supplies
the source's optional radial bond-length shift.

The model works with serial/array evaluation, minimization, NVE/NVT/NPT,
protocols and exact continuation. Nuclear charges must be at least one,
switch parameters are nonnegative and unit constants are positive.

The [benchmark](../benchmarks/tersoff_zbl.py) uses unchanged source
`tersoff/zbl` for Si-Si, C-C, Si-C and mixed clusters under static and
NVE/NVT/selected-axis NPT conditions. It explicitly converts source
metal masses, temperatures and pressures. Independent closed-form dimer
energy/force checks, many-body energy gradients, cell derivatives and
fixed-duration energy refinement validate the conservative implementation.
[Measurements and reproduction](../benchmarks/results/tersoff-zbl/README.md).

References consulted: local `doc/src/pair_tersoff_zbl.rst`,
`src/MANYBODY/pair_tersoff_zbl.cpp`, `pair_tersoff.cpp`, `src/update.cpp`
and `potentials/SiC.tersoff.zbl` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
