# Mixed point and ellipsoid solvents

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.mixed_aspheres --lmp /path/to/lmp --out /tmp/mixed-aspheres
python3 -m unittest tests.test_mixed_aspheres -v
```

[results.json](results.json) records 14 source trajectories, 154 frames,
six native energy refinements and three independent integrated
sphere/solvent analytic energies. The unchanged serial reference is
revision `06428256f980b63d014d81b9ad973a6141976a1b` with ASPHERE.
Controls cover RE2 and Gay-Berne mixed/reversed pairs, finite integrated
spheres, point LJ, shifted point LJ and mixed/self primitive images.
Native data import preserves initial energies exactly in these controls.

Maximum same-state differences are 2.78e-16 in energy, 2.45e-15 in force,
3.89e-16 in torque and 2.09e-17 in pressure. Maximum trajectory force
difference is 1.67e-14. Source NVE uses disjoint point and asphere groups.
Gay-Berne trajectory controls use `mu=1` because the source mixed torque
omits `mu*chi^((mu-1)/mu)`. A separate `mu=2` source-energy derivative
check gives native torque error 7.35e-12 and raw source error .008376;
both are retained. Native energy derivatives supply the conservative torque.

Three analytic sphere/solvent energies agree within 3.47e-18. Six native
NVE/NVT/triclinic-NPT refinements use duration `.04` and timesteps
`.002,.001,.0005`; halving timestep reduces drift by four. Each mixed
configuration has three particles and one finite body, hence 12 mechanical
degrees of freedom. All 20 continuations are exact; NPZ files are included.
[Equations, source groups and scope](../../../docs/mixed-aspheres.md).
