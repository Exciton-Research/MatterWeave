# Sphere contact and rattler validation archive

Reproduce with NumPy and serial LAMMPS containing GRANULAR and EXTRA-COMPUTE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.contact_analysis \
  --lmp /path/to/lmp --out benchmarks/results/contact-analysis
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source differences](../../../docs/contact-analysis.md).

[results.json](results.json) retains 160 matched controls, 320 static
source frames, six separate source audits, 246 independent checks and
twelve exact native continuations. Each static input runs one step without
integration to check repeated contact and rattler calculations. Raw sphere
data, input decks, screen output, flags/contact dumps and full native
pruning metadata remain available. All matched contact counts and rattler
flags agree exactly.

Controls cover radius/uniform/typed strict graphs, several coordination
thresholds and iteration limits, core/chain/cube networks, polydispersity,
independent contact center/neighbor groups, skew/unwrapped coordinates,
primitive/supercell images and exactly touching spheres. Contact counts
include touching; rattler graph contacts are strict.

Independent checks directly count random polydisperse contacts and rebuild
random graphs at every synchronous removal wave, checking all native
metadata. Closed chains give exact inward removal waves. Open-system
unit changes include 1e-200, 1e-160 and 1e200, with masses adjusted to keep
the sphere state valid.

Audits retain source flags outside the compute group in three cutoff
modes, false rattler identification for periodic self contacts with Newton
off in two modes, and its convergence warning after the final necessary
wave. Native keeps group selection and periodic owner multiplicities
consistent and reports the remaining graph's actual convergence state.

Continued point, sphere and body trajectories in NVE, NVT, NPT and Langevin
use fixed spherical observation radii 0.5. Contact counts and every
pruning field agree exactly after midpoint checkpoint continuation.
