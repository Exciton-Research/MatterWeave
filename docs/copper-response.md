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
Each deformation is relative to that corner's local unsheared cell. These
are local responses, not tensors pulled back to one common cold reference.
`benchmarks/copper_stress_conventions.py` transforms the original saved
case means, verifies their decompressed hashes, and propagates the joint
parent covariance into both path fractions and their changes.

## Measured effect of stress convention

The secondary analysis transforms 202 saved strain pairs. All six complete
Cauchy four-corner reports reproduce the earlier primary results exactly.
The following native volume fractions use the same loaded states and parents:

| Model / atoms | Route | Cauchy fraction | Second Piola fraction |
| --- | --- | --- | --- |
| Universal-3 / 864 | Original | 0.5685 [0.5611, 0.5758] | 0.8369 [0.8301, 0.8437] |
| Universal-3 / 864 | Reverse | 0.5681 [0.5631, 0.5731] | 0.8396 [0.8344, 0.8449] |
| Universal-3 / 1372 | Original | 0.5713 [0.5680, 0.5746] | 0.8383 [0.8358, 0.8409] |
| Universal-3 / 1372 | Reverse | 0.5660 [0.5626, 0.5694] | 0.8366 [0.8326, 0.8407] |
| Mishin / 864 | Original | 0.6385 [0.6345, 0.6426] | 0.9353 [0.9316, 0.9391] |
| Mishin / 864 | Reverse | 0.5691 [0.5662, 0.5721] | 0.8687 [0.8651, 0.8723] |

Intervals are approximate pointwise 95% intervals with uncalibrated
coverage. The matched LAMMPS analysis retains the same pattern. Both programs,
all state responses, covariance matrices and paired changes of fractions are
in `benchmarks/results/copper-response/stress-conventions.json`.
The pressure correction changes the assignment substantially: these ratios
are properties of the declared model, path and mechanical observable. They
do not identify a unique microscopic mechanism or a universal copper fraction.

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

The mean-stress centering term `<Wxy>^2/(V*kB*T)` is also retained, in GPa.
It quantifies the difference from using an uncentered second moment; it is
not a bias correction or a claim that the true shear stress is zero.
The fluctuation runs use 2 fs. Comparing them with the 1 fs strain profile
also changes timestep; the 2 fs strain comparison holds timestep fixed.
At 300 K the new strain condition measures C11/C12. Its C44 fluctuation
estimate has a secondary reference to the earlier 2 fs shear response over
[32,96) ps, with the distinct window stated explicitly.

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
In particular, `displace_atoms()` applies symmetric half-shears and
`virial_addon()` adds the normal-virial corrections to its Born matrix.
Our one-sided displacement-gradient path Fxy=gamma is a different derivative;
the energy-curvature oracle applies exactly that same path in both engines.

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
