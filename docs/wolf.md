# Wolf forces with a conservative energy

`Coulomb(method="wolf")` reproduces the pinned LAMMPS `coul/wolf` forces
and charge-square self energy. Native pair energy integrates those forces.
The source's reported pair energy omits a linear force-shift term, so raw
potential energies intentionally differ. The [complete example](../examples/wolf.json)
uses fixed charges in reduced units.

```python
from matterweave import Coulomb

pair = Coulomb(method="wolf", alpha=.3, cutoff=3.2, dielectric=1.)
```

Charges come from the State or frame. `alpha` is nonnegative; cutoff and
dielectric are positive. Coulomb conversion is one and dielectric divides
all energy, force and virial terms. Neutrality is not required. No FFT,
reciprocal calculation or neutralizing background is added.

## Energy, force and self convention

Define `g(r)=erfc(alpha*r)/r` and

```text
Fc = erfc(alpha*rc)/rc**2
     + 2*alpha/sqrt(pi)*exp(-(alpha*rc)**2)/rc
E_pair = qi*qj/dielectric * (g(r)-g(rc)+(r-rc)*Fc)
F_pair = qi*qj/dielectric * (-g'(r)-Fc)
E_self = -(alpha/sqrt(pi)+g(rc)/2) * sum(qi**2)/dielectric
```

Pair terms vanish outside `rc`. For unexcluded pairs, both native energy
and force vanish at the cutoff. The self term is evaluated once per
primary charge, including particles with no neighbors. Its Cartesian and
cell derivatives are zero at fixed charges, cutoff and alpha.

The native pair force equals native DSF's force. Wolf's self term differs:
`E_wolf-E_dsf = rc*Fc/2*sum(qi**2)/dielectric`. For `alpha=0`, the pair
law equals `CoulombShiftedForce`, with the additional Wolf self term
`-sum(qi**2)/(2*rc*dielectric)`. Active coincident charges remain rejected.

Molecular Coulomb weights subtract `(1-weight)*qi*qj/(dielectric*r)`
from energy and the corresponding bare radial force, following the
source. They do not multiply the whole screened kernel. A fully excluded
pair can retain a screened residual. Such bare corrections do not vanish
at the cutoff; keep the intended excluded molecular neighbors inside the
cutoff when a continuous molecular energy is needed. The unexcluded
energy-refinement controls have smooth cutoff behavior.

## Raw source energy and audit

The pinned source reports `qi*qj/dielectric*(g(r)-g(rc))` before the
bare molecular correction, while its force also subtracts `Fc`.
Native adds the linear integral `(r-rc)*Fc` to energy. The benchmark
retains both raw source energies and independently calculated corrections.
No source code is changed.

For `alpha=.3`, `rc=3`, charges `.7,-.4`, and separation `1.2`, unchanged
LAMMPS reports force `-.167753385761`. The negative finite derivative of
its reported energy is `-.188126917025`, differing by `.0203735312641`
at derivative spacing `1e-5`. The analytic missing-force term is
`.0203735312478`. CPU, OpenMP, KOKKOS and GPU source expressions were
checked for the same missing linear energy term. This feature uses the
source force with its conservative integral; it does not promise raw
source potential-energy equality.

## Images, water sites and continuation

`PeriodicImages(Coulomb(method="wolf", ...))` includes every finite
image and self-image cell work. Charge-square self energy remains one
primary-cell contribution. `ImageSpecialBonds` applies explicit image
bare corrections. A primitive one-charge cell agrees with an expanded
64-charge source cell after applying the same energy convention.

The [implicit TIP4P adapter](tip4p.md) also accepts a Wolf Coulomb kernel;
its projected forces pass Cartesian and all nine cell derivatives.
Charges, exclusions, model parameters, bath variables and protocol phase
are embedded for exact continuation. Point, sphere and ellipsoid dynamics
support NVE, NVT, NPT and Langevin baths. The scalar direct kernel needs
only the standard library; array dynamics and checkpoints require NumPy.

## Validation and references

The [benchmark](../benchmarks/wolf.py) retains 40 unchanged source controls,
616 frames and 48 exact continuations. It covers zero/nonzero damping,
two dielectrics, complete/fractional molecular exclusions and NVE/NVT/NPT.
Independent force quadrature and analytic self energy agree within
`2.44e-14`; conservative energy errors decrease fourfold under timestep
halving. Permanent tests also check nine affine derivatives, image
exclusions, the zero-damping limit, TIP4P projection and deleted-file
protocol continuation.
[Measurements and portable source decks](../benchmarks/results/wolf/README.md).

Consulted [Coulomb/Wolf manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst)
and [`PairCoulWolf`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_coul_wolf.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The screened finite-cutoff approximation is not a complete Ewald sum;
choose Ewald or PPPM when that periodic Hamiltonian is required.
