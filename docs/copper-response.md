# Stress conventions and independent shear response

The frozen follow-up in `paper/copper-response-protocol.json` retains all eight
parents in three selected conditions: universal-3 Cu with 108 atoms at 300 and
600 K, and Mishin Cu with 864 atoms at 600 K, each at its original native mean
NPT cell. It uses the original phase and bath seed. These are conditional
sampling controls, not new independent replicas.

There are 96 paired-sign strain runs (2 fs and 1 fs) and 24 unstrained runs,
each 160 ps: 120 native/LAMMPS pairs, or 19.2 ns per engine. The primary
interval is [64,160) ps, with halves [64,112) and [112,160). All outcomes are
retained. A longer interval does not certify equilibration or guarantee that
an earlier discrepancy disappears.

## Exact transformation of existing measurements

For simple shear Fxy=gamma, det(F)=1, pressure P and tensile stress sigma=-P,
the second Piola stress is S=F^-1 sigma F^-T. Thus
Sxy=-Pxy+gamma*Pyy, and the paired secant obeys
G_S=G_Cauchy+(Pyy_plus+Pyy_minus)/2. This uses the same loaded states and
does not unload the solid. The Cauchy secants remain the primary results.
`benchmarks/copper_stress_conventions.py` transforms the original saved
case means, verifies their decompressed hashes, and propagates the joint
parent covariance into both path fractions and their changes.

## Independent configurational estimator

Let U(gamma) be the energy of an affinely sheared instantaneous configuration
with cell and coordinates transformed together. The configurational partition
function along this volume-preserving path gives

    G = <U''>/V - (<U'^2>-<U'>^2)/(V*kB*T)
    U' = -Wxy

where W is the potential virial, with no kinetic stress in the variance.
Physical momentum integration, including the constraint of zero total
momentum, contributes a constant along det(F)=1. There is consequently no
additional kinetic term for this particular path. A Green-strain Born term
has different geometric and kinetic contributions; the total Green-shear
tangent adds the total normal pressure Pyy. An ideal gas has zero simple-shear
curvature and zero configurational stress variance under this definition.

The implementation differences frozen potential energies at increments
+/-0.0001 every 0.2 ps, independent of the +/-0.005 production strain
branches. It samples the potential virial at the same times. The variance
uses the population moment within each window; correlations and estimating
the mean from a finite trajectory can bias it downward. Whole-window and
half-window estimates and increment sweeps on saved configurations must be
reported. The estimator is an infinitesimal derivative; the strain branches
remain finite secants. Agreement is a diagnostic, not a theorem at finite
strain, timestep, and sampling time.

This follows the canonical derivative identity and the distinction between
Green strain and Cauchy response in Krief and Ashkenazy,
Phys. Rev. E 103, 063307 (2021), equations 21--28 and Appendix A
(https://doi.org/10.1103/PhysRevE.103.063307).
LAMMPS `compute born/matrix` and `src/EXTRA-COMPUTE/compute_born_matrix.cpp`
provide the reference numerical differentiation conventions. Its 2026 manual
prints a positive covariance sign; we use the negative canonical covariance
derived from differentiating exp(-U/kBT), as in the primary paper.
We compare frozen-configuration energy curvature directly with LAMMPS rather
than equating differently defined Born tensors. The fluctuation estimate here
uses native configurations; source MD is a paired strain-response control,
not an independently implemented source fluctuation estimator.

## Reproduction

Commit the protocol and collector before production. From the engine root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.copper_response \
  --out build/copper-response --lmp build/reference-extra/lmp --workers 8
python -m benchmarks.copper_stress_conventions \
  --out build/copper-stress-conventions.json
```

Use the project's NumPy environment. Existing output requires `--resume`,
which checks the protocol, collector, runtime, prior analyses, potential
tables, and source executable. An incomplete case is not silently overwritten.
Check `collection.json` for failures and retain failure records before any
explicit retry. Do not replace either earlier copper archive.
