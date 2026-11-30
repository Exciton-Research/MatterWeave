# Long-range mutual and joint polarization

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.longrange_induced --lmp /path/to/lmp --out /tmp/longrange-induced
python3 -m unittest tests.test_longrange_induced -v
```

[results.json](results.json) records 40 static comparisons: five
configurations, fixed or jointly relaxed charges, and direct Ewald plus
three FFT grids. Independent source energy probes reconstruct each full
polarization quadratic, with explicit local charge/dipole self-energies.
Both raw minima and real-erfc-corrected minima are retained. Configurations
include periodic/molecular cells, neutral/charged slabs and primitive
all-image cells. The unchanged serial reference is LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with KSPACE and DIPOLE.

Direct corrected minimum-variable differences are below 2.0e-15, energy
differences below 1.02e-14, force differences below 2.05e-15 and torque
differences below 5.81e-16. Fine-grid `(32,32,64)` minima approach the
same corrected direct functional within 6.26e-13; the maximum force
difference is 5.87e-11. Coarser grid measurements are retained.

Source neutral dipolar slabs omit global slab virial, leaving a measured
pressure difference up to 2.34e-6 after real-kernel and external-field
corrections. The separate `conservative_pressure_error` adds independent
finite-charge slab work. Source nonneutral dipolar slabs are rejected by
the source solver; those controls explicitly combine source periodic
Ewald in the vacuum-extended cell with an independent finite-charge slab
correction, including intrinsic-dipole second moments. Their pressures
convert to physical volume and correct the reversed source background
virial. Raw and corrected conventions remain visible in every record.

Twelve body energy-refinement controls cover direct/FFT, fixed/joint
charges and NVE/NVT/triclinic-NPT at fixed duration .032. Halving the
timestep reduces drift by four, and all twelve native continuations
are exact. These checks use configured finite reciprocal/mesh resolution;
they do not establish material accuracy or distributed throughput.
[Equations, caching, geometry and scope](../../../docs/longrange-induced.md).
