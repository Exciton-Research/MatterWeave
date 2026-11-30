# Meltable wormlike-chain bending

`MeltableWormlikeAngles` / `meltable_wormlike_angles` implements source
`angle_style mwlc`. Each angle has a stiff non-melted state and a softer
melted state. Their canonical partition sum gives a continuous angular
free energy and an analytic mean bending force.

```python
from matterweave import MeltableWormlikeAngles
pair = MeltableWormlikeAngles(((0, 1, 2, 1),),
                             ((1, 4.0, 0.8, 2.5, 0.7),))
```

Topology rows are `(i,j,k,type)`, with central atom `j`. Coefficient rows
are `(type,k1,k2,melting_energy,temperature)`. The three energy coefficients
are finite and may be signed, following the source input convention.
Temperature and `boltzmann` must give a finite positive thermal energy;
`boltzmann` defaults to one for consistent reduced units.

Let `x=1+cos(theta)`, `tau=boltzmann*temperature`, and

```text
q  = exp(-k1*x/tau)
qm = exp(-(melting_energy+k2*x)/tau)
U  = -tau*log((q+qm)/(1+exp(-melting_energy/tau)))
dU/dcos(theta) = (k1*q+k2*qm)/(q+qm)
```

The reference subtraction makes energy exactly zero for a fully extended
chain (`theta=pi`). Equal stiffnesses reduce to `k1*(1+cos(theta))`,
independent of melting energy and temperature. Coefficient temperature is
a fixed reference and is independent of thermostat settings. Units are
unchanged; supply the appropriate Boltzmann constant for dimensional input.

Native evaluation uses a stable two-state soft minimum and normalized
weights. It subtracts the reference relative to its lower-energy state,
avoiding cancellation for large positive or negative melting energies.
Near the extended endpoint, `expm1`/`log1p` retain tiny energy changes, and
`sin(theta)^2/(1-cos(theta))` resolves `1+cos(theta)` even when the dot-product
cosine has rounded to minus one. Positive temperature is required; zero
temperature would need a separately defined piecewise minimum.

Both collinear endpoints have defined Cartesian forces because the energy
is smooth in cosine. Zero-length arms fail. Analytic arm forces provide the
full cell virial. Molecular image winding, point/sphere/body dynamics,
NVE/NVT/NPT/Langevin, and embedded checkpoint continuation are supported.

## Import and example

Source coefficients contain `type k1 k2 melting_energy temperature` and
require no degree conversion:

```json
"potentials": {
  "meltable_wormlike_angles": {
    "topology": "system",
    "lammps_coefficients": "mwlc",
    "boltzmann": 1.0
  }
}
```

See the [runnable example](../examples/meltable-angles.json).
`LammpsData.typed_coefficients('Angles','mwlc')` exposes the same rows.
Imported topology types can be selected explicitly. Both run-file forms
expand coefficients before protocol/checkpoint persistence, so continuation
does not require the molecular data file or original JSON.

## Validation and references

The [benchmark](../benchmarks/meltable_angles.py) and
[archived results](../benchmarks/results/meltable-angles/README.md) retain 24
matched source controls, 132 frames and 21 exact native continuations.
Cases include positive/negative melting energy, equal stiffnesses, both
collinear endpoints, an angular scan, NVE/NVT/NPT and 12 further native
point/sphere/body ensembles. Twenty-five independent 90-digit calculations
include low temperature and melting energies of both signs up to 1000.
NVE energy-error refinement ratios approach four under timestep halving.
Tests add Cartesian/all-nine affine derivatives, the cosine identity,
resolved sub-roundoff endpoint energies, source import and deleted-input
protocol continuation in both JSON forms.

Two separate audits retain unchanged source decks and output where source
partition sums underflow or overflow. Source forces are nonfinite; native
energy and angular work match independent calculations. No source force or
energy correction is applied in the matched controls.

The consulted [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_mwlc.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/angle_mwlc.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The native zero-energy reference follows the source implementation's
subtraction of its extended-chain free energy. The manual prints that
reference with a plus sign while defining it as negative; the explicit
normalized partition sum above removes that ambiguity.
