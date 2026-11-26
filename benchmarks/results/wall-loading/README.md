# Native granular confinement and loading

Python 3.14.4, NumPy 2.5.5; LAMMPS 22 Jul 2025 Update 4, using modular wall
models instead of the affected classic tangential wall law.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.wall_loading --lmp /path/to/lmp --out wall-results
python3 -m unittest tests.test_walls_fields -v
```

| Case | Frames | Largest force difference | Largest torque difference | Exact midpoint restart |
| --- | ---: | ---: | ---: | --- |
| Gravity-loaded rolling | 5001 | 1.42e-15 | 7.10e-16 | Yes |
| Shearing conveyor | 2001 | 8.33e-16 | 4.17e-16 | Yes |
| Hertz bounce | 5001 | 5.33e-15 | 0 | Yes |

All positions match exactly in these three trajectories. Rolling approaches
the independent `v_final=5*v_initial/7` result with velocity error 2.19e-9
and angular-velocity error 1.10e-8. Gravity plus a mass-independent force
is separately checked against LAMMPS and exact constant-acceleration motion
for unequal masses. Values use consistent reduced units.

Tests cover load balance, normal energy gradients, upper/lower walls,
tangential motion, selection, periodic translations, combined pair/wall
history and exact restart. Body/wall virials are excluded from global
pressure. Stored contact energy is not asserted to be conserved with
friction or moving-wall work.
[Equations and remaining limits](../../../docs/walls-fields.md)
