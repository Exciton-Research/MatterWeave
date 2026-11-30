# Ackland angular structure archive

Reproduce with NumPy and serial LAMMPS containing EXTRA-COMPUTE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.ackland \
  --lmp /path/to/lmp --out benchmarks/results/ackland
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source variants](../../../docs/ackland.md).

[results.json](results.json) records 92 matched controls, 184 static source
frames, 20 independent checks, one separate source underflow audit and
twelve exact continuations. Every matched classification is identical.
Each static control runs one step without integration to check two compute
invocations. Inputs, full atomic data, screen output, raw dumps and native
shell histograms remain available.

Both algorithm variants are checked across FCC, HCP, BCC and icosahedral
environments, shear, groups, vacancies, primitive images, mixed particle
types, cutoff sweeps, empty shells and coincident sites. Independent
controls check exact angular multiplicities, length-unit covariance and
primitive/supercell identity. An open shell scaled to 1e-200 retains its
FCC histogram in native arithmetic while the source returns unknown.

Continued native trajectories cover point, sphere and body states in NVE,
NVT, NPT and Langevin. Both variant outputs, histograms, radial shell
populations and reference distances are compared exactly after restart.
