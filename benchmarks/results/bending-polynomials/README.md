# Quartic, MM3 and simple Fourier validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-MOLECULE and YAFF enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bending_polynomials --lmp /path/to/lmp \
  --out /tmp/bending-polynomial-results
```

[Results](results.json) retain 50 matched source controls, 230 source frames
and 51 exact native continuations. Source decks, molecular data and dumps
are unchanged. Dynamic cases retain thermo JSON and midpoint checkpoints.
Every case retains independent MM3 energy corrections (zero for other laws).
Three separate audits retain nine source decks at perturbed/central angles.

Fifteen dynamics cases cover quartic, MM3 and real/integer/zero-frequency
Fourier models under NVE/NVT/NPT. Thirty-five angle scans cover equilibrium,
both tails and different frequencies. Thirty-six additional native controls
exercise point/sphere/body dynamics under NVE/NVT/NPT/Langevin. All dynamic
cases continue bitwise.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 2.67e-15 |
| Velocity | 3.82e-17 |
| Force | 6.00e-14 |
| Independently corrected energy | 1.43e-14 |
| Kinetic energy | 5.21e-18 |
| Pressure component | 7.18e-17 |
| Cell vector | 0 |

Raw MM3 energy offsets reach `.0540061443887`. Source forces are preserved;
native energy integrates the actual source force. Its reported energy has
a fifth-order coefficient inconsistent with that force. In the MM3 audit,
source angular work is `-14.16522688` while its negative energy derivative
is `-14.09810080`. Native energy/work agree within `1.30e-9`.

The quartic small-sine audit has source angular work `.00975341824` versus
negative energy derivative `.97542745658`. Native work `.97534182410`
matches its energy derivative within `4.31e-10`. The fractional-Fourier
near-pi audit gives source work `-.000014812` versus derivative `-.5209954`;
native work `-.52099823796` matches its derivative within `4.55e-11`.
These force audits are separate from matched controls. No parent source
code is changed.

Thirty-five independent complete energy/angular-work checks agree within
`8.10e-16` scaled error. NVE refinement ratios range from `3.9958853` to
`4.0001821`. Tests additionally cover all Cartesian/nine affine derivatives,
integer Chebyshev identities, resolved endpoint energies, winding and
deleted-input protocol continuation in both JSON forms.
[Equations, imports and conventions](../../../docs/bending-polynomials.md).
