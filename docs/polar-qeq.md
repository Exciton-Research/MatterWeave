# Charge response coupled to permanent body dipoles

`LongRangeQEq` accepts `DipoleEwald`, analytic `DipolePPPM`, or their
`PeriodicImages` wrappers as `electrostatics`. It minimizes atomic charge
energy and the complete mixed electrostatic energy together. Body dipole
magnitudes stay fixed; their orientations can evolve or be minimized.

```python
from matterweave import DipoleEwald, LongRangeQEq

polar = DipoleEwald(1.9, ((1,.2,.1,.3),(2,.1,-.2,.1)), alpha=.6,
                   kmax=12)
potential = LongRangeQEq(((1,-1.,10.),(2,1.,12.)), polar)
```

Supply ellipsoid semiaxes and quaternions as for other body-dipole models.
Equal semiaxes represent spheres. Coefficients above illustrate reduced
units and require physical fitting before use for a particular material.

At fixed centers and orientations the polar energy has the form
`U(q)=U_dipoles+B.q+q.H.q/2`. The charge gradient is
`chi_i+eta_i*q_i+(H*q)_i+B_i`. The solver prepares the exact charge Hessian
and permanent-dipole potential for the chosen direct or mesh functional.
The linear term includes real pairs, reciprocal dipolar fields, molecular
or explicit-image exclusions and complete slab first/second moments.
With `include_charge_charge=False`, the Hessian contribution is zero and
the mixed potential still drives charges. Stability checks then include
the atomic hardnesses. This option changes the model being fitted.

The converged charges equalize active chemical potentials at the prescribed
active total. Outside charges remain fixed. Conservative forces, torques
and cell work come from the same polar energy at stationary charges; the
envelope theorem supplies the relaxed derivative without a missing response
force. Orientations are included in the geometry cache key, so rotation
updates the charge-driving potential. Mesh `ik` remains rejected because
its force is not the derivative of this minimized mesh energy.

Periodic/xy-tilted neutral or charged slabs, neutralizing backgrounds,
exclusions and primitive images follow the nested solver's controls.
Checkpoints serialize the nested body moments and continue exactly in
rotating NVE/NVT/NPT runs, including from the initial frame. Induced dipole
magnitudes, reactive charge coupling and dynamical charge inertia are
separate models and are not inferred from this option.

The [benchmark](../benchmarks/polar_qeq.py) independently reconstructs the
neutral dimer energy parabola from unchanged fixed-charge LAMMPS dipolar
Ewald calls, adds the specified atomic energy and solves its minimum.
This is not a substitution of a short-range source QEq fix. Eight direct/
mesh, periodic/slab and molecular controls check charge minima, forces,
torques and exact continuation. Raw source erfc and slab-work differences
are recorded separately from analytic kernel corrections. Tests verify
charge gradients, relaxed forces/torques/cell work, FFT convergence and
an analytic bare-exclusion charge shift.
[Measurements and reproduction](../benchmarks/results/polar-qeq/README.md).

The consulted charge/dipole equations and numerical conventions are in
[`pair_dipole.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst),
[`pair_lj_cut_dipole_long.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/DIPOLE/pair_lj_cut_dipole_long.cpp)
and [`ewald_disp.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald_disp.cpp),
revision `06428256f980b63d014d81b9ad973a6141976a1b`.
