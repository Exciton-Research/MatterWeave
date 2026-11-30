# FIRE and ABC-FIRE validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [algorithm and conventions](../../../docs/fire.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.fire \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/fire
```

[results.json](results.json) records 800 matched unchanged-source controls
and 1600 compared initial/final configurations. Source iteration traces
are retained, but only the matched endpoints are counted. Cases span all
four integrators, ordinary/ABC mixing, default/short adaptation delays,
backward-correction and initial-delay switches, point/sphere centers,
all/half/empty selections, average/line projectors, orthogonal/skew cells,
and two timesteps. Thirty-two additional cases sample early iterations.
Average-force cases use equal masses; line-force cases include unequal
masses. Caps are inactive in these matched controls. Maximum coordinate,
force and energy errors are 6.662e-15, 1.200e-14 and 1.133e-14.

Ninety-eight independent checks include 80 adaptive 100-digit recurrences
covering integrators, ABC switches, reset options and early/later phases;
16 projected quadratic minima; a closed dipolar rotor; and a constrained
dimer. Forty-eight exact completed-relaxation continuations cover every
native shape and ensemble, relaxed orientation, constrained dynamics,
variational charges and a deleted-input staged workflow.

Seven actual source audits remain separate from matched controls:

- Force 1e-11 activates the source fixed squared-force cutoff: source
  x/x0=1.025 versus native 1.0275 after two steps.
- Force 1e-200 underflows the source power calculation: source
  x/x0=1.015 versus native 1.0275.
- Mass/force 1e300 and dt=1e-100 lose the separated source dt/m kick:
  source x=1e-200 versus native 2e-200 after one step.
- Source performs four iterations despite maxeval=1; native retains
  its initial evaluation and coordinates.
- Ordinary FIRE exceeds dmax=.01 with an actual .0175 source step.
- ABC-FIRE exceeds the same cap with its initial .02 source step.
- Averaged equal forces with masses 1 and 2 change a source pair's
  separation from 1 to .99. Native retains separation 1 in its fixed
  common-displacement subspace.

All audit inputs, source screens and final owner configurations remain
available. Native strict displacement checks also run after projection
and coordinate rounding. Source cap rules and force-only projections
are documented differences rather than relaxed matching tolerances.

Earlier source controls and incomplete native/audit attempts remain under
before-actual-coordinate-cap and its nested before-final-native-audits
and before-projected-masses directories. Corrected audit inputs are
retained alongside their earlier versions. The final source-control log
was verified to contain all 800 distinct successful controls before its
independent, native and corrected-audit records were completed. The
finished command above reproduces the full suite. No parent LAMMPS
source was modified.
