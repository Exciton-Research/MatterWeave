# Fixed material precision and refined-salt follow-up

This follow-up retains the preceding 92-trajectory campaign and every
inconclusive or failed comparison as a separate cohort. Parameters and
stopping rules are fixed before collection in the
[fresh precision protocol](../benchmarks/materials-precision-protocol.json)
and [salt thermal protocol](../benchmarks/materials-salt-thermal-protocol.json).

| Cohort | States and seed groups | Sampling window | Count |
| --- | --- | --- | --- |
| Fresh argon-scaled fluid | 108 atoms, 89.85/119.8 K, 16 fresh groups | [50,250) ps | 32 |
| Fresh eight-bead melts | 64/512 beads, reduced temperature 0.8, 16 fresh groups | [1000,2000) tau | 32 |
| Fresh SW silicon | 64/216 atoms, 295.65/900 K, four fresh groups | [10,30) ps | 16 |
| Refined NaCl continuations | All 16 original salt endpoints, both sizes/temperatures | [4,12) ps after restart | 16 |

The fresh groups use seeds 202612081-202612096, with the first four for
silicon. Argon and polymer use pointwise Student intervals with 15 degrees
of freedom. Silicon and the salt continuations use three degrees of freedom.
Size contrasts retain the envelope of independent-group and paired-seed
intervals. The original argon pressure/energy and polymer window/size margins
remain unchanged. Zero inclusion alone does not establish equivalence.
Every outcome is reported after its complete fixed cohort; there is no
optional stopping or pooling with the preceding observations.

The silicon diagnostics additionally declare practical bounds of 1% of the
temperature target and 100 bar for pressure. These assess the finite-window
bath variables; they are not experimental model-accuracy tolerances.
Measured temperatures and pressures remain available regardless of outcome.

Salt continuation meshes are 72^3/96^3 at alpha 0.6/A, order five, exactly
the doubled meshes that passed the preceding short source controls. The
physical potential, 9 A cutoff and pressure targets are unchanged. Saved
positions, velocities and cells are preserved; piston and thermostat chains
are reset without rescaling velocities. The 16 continuations add zero new
independent native parents. Their [4,12) ps window corresponds to original
parent age [12,20) ps. They are actual refined thermal runs, separately from
the earlier short numerical-control branches.

Longer independent LAMMPS calculations use four fresh source seed groups,
both sizes and temperatures and both original/doubled meshes: 32 source
trajectories. A 2 ps hot preparation precedes 40 ps NPT sampling, with the
primary window [10,40) ps. Source seed groups and native parent groups are
reported separately. The source-grid density margin is 0.02 g/cm3. No
parameter is fitted to the experimental NaCl density correlation.

The collection driver supplies the new immutable protocol paths to the
unchanged original collector in each worker process. A separate environment
record hashes the driver, original collector, inputs and all 310 physics
modules. The original program files and published evidence are preserved.

With the array extra and the pinned silicon parameter file, run from the
engine checkout into a new output directory:

```bash
python -m benchmarks.materials_followup \
  --out build/materials-followup/production \
  --parents build/materials-campaign/production \
  --si-potential ../potentials/Si.sw --workers 12
```

The parent directory must contain all sixteen original salt checkpoints.
They remain in the local preceding production output; the completed
follow-up will retain its selected initial checkpoints with the evidence.
Individual scalar/RDF traces, native coordinates, complete final checkpoints
and any failed cases remain local until the completed publication selection.
