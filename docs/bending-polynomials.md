# Quartic, MM3 and simple Fourier angles

`QuarticAngles`, `MM3Angles`, and `SimpleFourierAngles` provide three typed
bending laws in the Python and NumPy engines. All accept angle rows
`(i,j,k,type)`, with central particle `j`, and per-type coefficients. They
support molecular minimum images, analytic forces and cell work, rotating
particles, thermostats, pressure control and embedded continuation.

## Quartic bending

`QuarticAngles` / `quartic_angles` uses coefficients
`(type,theta0,K2,K3,K4)`:

```text
d = theta-theta0
U = K2*d^2 + K3*d^3 + K4*d^4
dU/dtheta = 2*K2*d + 3*K3*d^2 + 4*K4*d^3
```

There is no extra factor of one half. Native equilibrium angles use radians;
source `quartic` coefficients put the equilibrium angle first, in degrees.
The polynomial coefficients are unchanged on import and may be signed.
See the [quartic example](../examples/quartic-angles.json).

## MM3 bending

`MM3Angles` / `mm3_angles` takes `(type,K,theta0)`, with `theta0` in radians.
It preserves the actual force polynomial of the pinned source:

```text
dU/dtheta = 2*K*d*(1-1.203211*d+0.367674*d^2
                    -0.3239159*d^3+0.711270*d^4)
```

The native energy is its conservative integral, zero at equilibrium:

```text
U = K*d^2*(1-(2*1.203211/3)*d+(0.367674/2)*d^2
             -(2*0.3239159/5)*d^3+(0.711270/3)*d^4)
```

The source's reported energy instead contains coefficients `-0.802141`,
`0.183837`, `-0.131664`, `0.237090`. Its fifth-order energy term does not
differentiate to the force used for integration. The native energy changes
to match that force; source trajectories, forces and pressure are preserved.
The mismatch is present in the checked base, OPENMP and KOKKOS sources.
Source data import converts only the equilibrium angle, not the strength
or the already hard-coded radian coefficients.
See the [MM3 example](../examples/mm3-angles.json).

## Simple Fourier bending

`SimpleFourierAngles` / `simple_fourier_angles` takes `(type,K,c,n)`:

```text
U = K*(1+c*cos(n*theta))
dU/dtheta = -K*c*n*sin(n*theta)
```

Both `c` and `n` are real and may be signed; zero frequency gives a constant
energy. No coefficient needs degree conversion. Integer frequencies agree
with the corresponding cosine-periodic/Chebyshev law. Stable sinc ratios
retain the force at small angles and near pi for integer frequencies.
Factored energies retain tiny values when `c=+/-1` and the cosine approaches
its minimum-energy endpoint. A fractional frequency generally has a
Cartesian cusp at collinear pi, which fails explicitly when its strength
is nonzero. See the [simple Fourier example](../examples/simple-fourier-angles.json).

All parameters must be finite. Zero-length arms fail. Polynomial stationary
collinear endpoints use the analytic curvature; nonstationary collinear
angles fail because their Cartesian force is undefined. Native evaluation
uses the normalized cross product and `atan2`, without a minimum-sine floor.
Arithmetic outside the finite numeric range fails explicitly.

## Import and continuation

For example, MM3 data coefficients use:

```json
"potentials": {
  "mm3_angles": {"topology": "system", "lammps_coefficients": "mm3"}
}
```

Use `quartic_angles` with `quartic`, or `simple_fourier_angles` with
`fourier/simple` for the other laws. `LammpsData.typed_coefficients` exposes
the same conversions. Topology can select imported angle types. Both JSON
forms support explicit or imported coefficients. Saved protocols/checkpoints
embed the full model; source files can be deleted before continuation.

## Validation and references

The [benchmark](../benchmarks/bending_polynomials.py) and
[archived results](../benchmarks/results/bending-polynomials/README.md) retain
50 matched source controls and 230 frames. They cover angle scans, polynomial
terms, real/integer/zero Fourier frequencies and NVE/NVT/NPT. Thirty-five
independent energy/angular-work checks include 90-digit polynomial integrals.
Thirty-six additional native point/sphere/body ensembles include Langevin.
All 51 dynamic controls continue exactly; NVE energy-error refinement ratios
approach four. Tests add Cartesian/all-nine affine derivatives, image winding,
endpoint precision, cosine-periodic identities and deleted-input protocols.

MM3 energies are compared after applying an independently integrated energy
correction to raw source output; forces are not corrected. Raw offsets reach
`.0540061444`. Three separate audits retain nine unchanged source decks:
MM3 reported energy has an angular-work error of `.06712608`; the quartic
sine floor and fractional-Fourier endpoint expansion produce errors near
collinearity. Native energy gradients agree within `1.30e-9` in these audits.

The consulted [quartic manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_quartic.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/angle_quartic.cpp),
[MM3 manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_mm3.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/angle_mm3.cpp),
and [simple Fourier manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_fourier_simple.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/angle_fourier_simple.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No parent source code is changed.
