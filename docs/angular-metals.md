# Native angular-dependent metal potentials

`ADP` (`adp` in run files) implements the angular-dependent potential for
metals and alloys, using native EAM plus analytic dipole and quadrupole
environment terms. These describe atomic environments, not electric
dipoles. LAMMPS is used only for external validation.

```text
d_ij = nearest-image (x_i - x_j)
rho_i = sum_j density_type_j(r_ij)
mu_i = sum_j u_type_i,type_j(r_ij) * d_ij
L_i = sum_j w_type_i,type_j(r_ij) * outer(d_ij, d_ij)
Q_i = L_i - identity * trace(L_i)/3
E = sum_i [F_type_i(rho_i) + |mu_i|^2/2 + Q_i:Q_i/2]
    + sum_{i<j} phi_type_i,type_j(r_ij)
```

The trace-free tensor is equivalent to LAMMPS's
`L:L/2 - trace(L)^2/6` and reduces cancellation near isotropic environments.
Forces differentiate both the radial tables and displacement vectors.
Individual pair forces need not be central. The full system conserves
linear and angular momentum. All six global virials are included.

## Import and use

```json
"potentials": [{
  "style": "adp", "file": "AlCu.adp",
  "type_elements": [[1,"Al"], [2,"Cu"]]
}]
```

Paths are relative to the run file. Without a mapping, types 1, 2, ...
follow file element order. Multiple types may map to the same element.
A mapping to `null` or `"NULL"` explicitly excludes a type from this term:
it contributes no density, moment, energy, force or virial. Unmapped types
are errors. Other potentials may describe excluded particles. ADP does
not apply `special_bonds` pair weights or automatic pair mixing.

Python: `ADP.from_file(path, type_elements=[(1,"Al"),(2,"Cu")])`.
The inline constructor takes `elements`, `embedding`, `density`, `pair`,
`dipole`, `quadrupole`, `drho`, `dr`, `cutoff`, and optional
`type_elements` and `masses`. There is one embedding and one emitted
density table per element. Symmetric pair, dipole and quadrupole tables
use lower-triangular order `(0,0),(1,0),(1,1),(2,0),...`. Only `pair`
stores values scaled by radius: `r*phi`. The other two store `u` and `w`.

The extended setfl reader expects three comments, element names, the
`nrho drho nr dr cutoff` grid, per-element metadata/embedding/density,
then all pair, all dipole and all quadrupole tables. Fortran `D` exponents
and numeric-table `#` comments are accepted. Truncated, nonfinite, missing
or extra table data are rejected. Grids require at least five samples.
Receiver-dependent Finnis-Sinclair densities are not an ADP option.

File units are preserved, normally eV and Angstrom. Reference masses are
available in `potential.masses`, in element order; they do not overwrite
the masses supplied in a State/run file. Choose masses, velocity and time
units consistently. The engine does not automatically convert metal units.

## Numerical and execution conventions

Open, orthorhombic, restricted triclinic and partly periodic cells are
supported. The default periodic cutoff cannot exceed half the shortest
periodic face height. [PeriodicImages](metal-images.md) sums complete
EAM/ADP environments in smaller cells. Pairs strictly inside the cutoff contribute. Included overlaps
are errors; excluded sites may overlap without contributing.

The model supports minimization, scalar dynamics, NumPy NVE/NVT,
isotropic and [independent-axis NPT](anisotropic-pressure.md), protocols
and exact restart. Checkpoints embed expanded coefficients and need no
original ADP file. Input-dependency protection also covers ADP files.
Force evaluation and scalar dynamics use the standard library; NumPy
provides array integration and checkpoints. MPI does not distribute ADP.

Interpolation uses the native EAM cubic Hermite scheme and five-point
interior slopes, matching LAMMPS inside the tables. Endpoint slopes
extend linearly outside the grid so forces remain energy gradients.
LAMMPS ADP instead clamps the upper interpolation coordinate while still
evaluating its endpoint derivative. Outside-grid behavior can therefore
differ intentionally. A radial cutoff may extend at most one interval
beyond the last sample, as with EAM. No shift, taper or tail is added;
parameter files must supply appropriate cutoff behavior.

## Validation and references

The [benchmark](../benchmarks/angular_metals.py) reads actual `Ni.adp` and
`AlCu.adp` files and compares 256-particle nickel/alloy trajectories,
a triclinic alloy snapshot, and pure Al/Cu mappings. Initial angular
energies are 0.159 eV for nickel and 14.27 eV for the alloy, so these
checks exercise the angular terms.
[Measurements and file hashes](../benchmarks/results/angular-metals/README.md)

An independent constant-table dimer has
`E=u^2*r^2+2*w^2*r^4/3` and axial
`F_2=-(2*u^2*r+8*w^2*r^3/3)`. Tests cover each angular term, coordinate
gradients, six cell derivatives, momentum/torque, rotation, permutations,
periodic images, exclusions, EAM reduction, extrapolation, minimization
and exact NVE/NVT/NPT/protocol restarts.

Both the [LAMMPS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_adp.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_adp.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
Separate native implementations provide [conventional MEAM](meam.md),
[multi-state MEAM](ms-meam.md), [spline MEAM](spline-meam.md) and
[second-generation COMB](comb.md), with their own parameter formats and scope.
