# Angular distribution validation archive

Reproduce with NumPy and serial LAMMPS containing EXTRA-COMPUTE and MOLECULE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.angular_distribution \
  --lmp /path/to/lmp --out benchmarks/results/angular-distribution
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and endpoint conventions](../../../docs/angular-distribution.md).

[results.json](results.json) retains 124 matched controls, 248 static source
frames, three separate endpoint audits, sixteen independent checks and
twelve exact continuations. Each source input runs one step without
integration, with histogram output at steps zero and one. Input decks,
full atomic data, screen output, raw ADF files and native counts remain
available.

Controls cover degrees/radians/cosines, multiple overlapping type/shell
definitions, group membership, excluded/fractional/Coulomb-retained
molecular neighbors, skew cells, primitive FCC/BCC/HCP images, inclusive
radial endpoints, collinear angular endpoints and several bin counts.
Independent triangles use a separate law-of-cosines calculation, with
closed right-triangle counts and length-unit changes through 1e-200 and
1e200.

Endpoint audits compare degree histograms in perfect crystals. Source
counts recovered from its cumulative columns differ from native counts
only in the last bin: +648 for FCC, zero for BCC and -36 for HCP in these
inputs. These changes reflect the source acos versus native atan2
resolution near the omitted upper endpoint; PDF normalization then changes
elsewhere too. Matched lattice controls use cosine ordinates, whose lower
antiparallel endpoint is included.

Continued point, sphere and body trajectories in NVE, NVT, NPT and Langevin
compare all typed histograms, probabilities, cumulative populations and
metadata exactly after midpoint checkpoint continuation.
