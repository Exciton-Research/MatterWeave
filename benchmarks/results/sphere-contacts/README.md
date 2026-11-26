# Native rotating sphere contacts

Python 3.14.4, NumPy 2.5.5; LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.sphere_contacts --lmp /path/to/lmp --out sphere-results
python3 -m unittest tests.test_spheres -v
```

Every contact model is checked on a 401-frame oblique two-sphere impact
and an 81-frame dense, periodic, polydisperse 64-sphere system. The dense
reference rebuilds neighbors every ten steps; history contacts persist,
break and form during the run. The benchmark includes Hooke contacts,
Hooke with history and Hertz with history, with normal/tangential damping
and Coulomb friction. Reference lever arms are full radii, with solid
sphere inertia `2*m*R^2/5`, in consistent LJ reduced units.

| Model | Largest force difference | Largest torque difference | Largest angular-velocity difference | Exact restart |
| --- | ---: | ---: | ---: | --- |
| Hooke | 8.25e-13 | 9.51e-14 | 1.12e-15 | Yes |
| Hooke history | 6.38e-13 | 9.11e-14 | 2.61e-15 | Yes |
| Hertz history | 1.82e-13 | 3.82e-15 | 2.23e-16 | Yes |

Largest position error is 4.45e-16. The dense history cases retain up to
170 and 161 simultaneous contact records. Full saved forces, torques,
spin and history continue exactly from each midpoint checkpoint. Pressure
compares all six virial components plus completed translational velocities.
Native kinetic energy equals the sum of LAMMPS translational and rotational
kinetic energies. Native stored elastic energy is an additional diagnostic;
classic LAMMPS pair styles report zero pair energy.

An independent damped Hooke collision checks analytic restitution, and an
independent Hertz pair checks force and elastic energy. Their raw errors
and timesteps are in the JSON. Across five timesteps the restitution error
falls from 9.28e-5 to 9.06e-6; intermediate errors are not monotonic because
contact-release timing changes. No fitted correction is applied to match
LAMMPS. Unit tests separately exercise the overlap-arm
option that gives exact orbital-plus-spin angular momentum balance.

Dense native trajectories take approximately 0.55-0.68 seconds for 80
timesteps on this machine. These are reference CPU-kernel measurements,
not a claim of LAMMPS-equivalent performance or arbitrary DEM coverage.
[Equations and supported scope](../../../docs/sphere-contacts.md)
