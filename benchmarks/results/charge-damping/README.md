# Cold charge-bath validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.charge_damping \
  --lmp /path/to/lmp --out benchmarks/results/charge-damping
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [equations and source differences](../../../docs/charge-damping.md).

[results.json](results.json) retains 48 source controls and 11248 matched-time
frames. Sixteen constrained charge oscillators span two unequal-mass pairs,
neutral/charged selected sums, underdamped, critical, overdamped and weakly
damped regimes. Three timesteps retain full source inputs, screens, dumps,
thermodynamics, native charge/rate/temperature/power series and analytic
curves. Native physical nuclei remain effectively fixed using mass 1e30.
The source spring coordinate maps exactly to the reduced charge Hamiltonian;
its spring energy differs by the constant minimum charge energy.

Native exponential charge kicks and source viscous-force Verlet staging
have different discrete paths. At the finest dt=.0005, largest native
analytic charge/rate error is 3.268e-6, source analytic error is 6.323e-4,
and source/native difference is 6.325e-4. Across all timesteps the respective
maxima are 5.229e-5, 2.509e-3 and 2.512e-3. Native refinement ratios are
3.99913 through 4.00009; source ratios are 1.86094 through 1.99911. Every
comparison retains the independent analytic errors instead of claiming
identical discrete dynamics.

The native Hamiltonian plus trapezoid-integrated removed power has maximum
balance error 1.070e-7 at the finest step. Its refinement ratios are 3.99745
through 4.00407. Thirty-six fixed-gradient kicks agree with independent
100-digit exponential formulas within 3.470e-18.

All 48 oscillator continuations reproduce the remaining charge/nuclear
phase and pressure exactly. Twenty-one additional exact continuations
span point, sphere and body particles under NVE, NVT, isotropic, anisotropic,
triclinic, selected-axis NPT and nuclear Langevin. Damped frames retain charge
kinetic energy and report no conserved extended energy. Unit checks add
selected/fixed sites, a singleton, saturated/tiny damping ratios, large-square
diagnostic arithmetic, unchanged undamped defaults, validation, JSON embedding
and deleted-source protocol continuation. Finite-temperature charge baths,
auxiliary XLMD variables, ACKS2 component propagation and distributed
charge integration were not executed.
