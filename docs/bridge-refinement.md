# Refining the remaining alchemical overlap bottleneck

The [fixed confirmation study](fluid-confirmation.md) retains eight failed
large-system coarse default-initialization comparisons. Those records remain
unchanged. The new experiments investigate the sampling connections and
numerical initialization separately, retaining every numerical mismatch.

![Overlap and free-energy comparisons across nested alchemical schedules](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/followup-bridge-figure.png)

Each color in the first three panels identifies one of four paired replicas.
The final panel shows the eleven-state bottleneck and its fifteen-state
refinement. Common configurations remain paired; replayed observations do
not add replicas.

## Fresh eleven-state collection

The committed `benchmarks/protocols/followup-protocol.json` defines four fresh replicas at
N=256, rho=0.2 and T=1.5. The force-shifted Beutler LJ model, timestep 0.002,
eight equilibration units, 32 production units and 0.1 observation interval
match the stated model conventions. Adding activation 0.1, 0.25 and 0.35
gives eleven states and 44 trajectories.

The primary correlation stride includes energy, kinetic energy, adjacent-work
acceptance and structure. Nested eleven/eight/seven analyses preserve identical
retained common configurations. All four eleven- and eight-state independent
comparisons pass the original tolerances; all four seven-state default
comparisons fail. The eleven-state data still contain a weak 0.4-to-0.6
connection, with individual minimum adjacent overlaps as small as about
1.5e-7. Numerical agreement therefore does not establish sampling adequacy.

## Data-informed paired expansion

After observing that bottleneck, a separately committed design in
`benchmarks/protocols/bridge-refinement-protocol.json` adds 0.45, 0.5, 0.55 and 0.7. Its
timing and adaptive status are explicit. Sixteen new window trajectories
supplement exact replays of the original 44, needed to evaluate the new
cross-state energies. Replays do not add independent replicas.

Every retained cross-state energy, kinetic value, pressure, structure and
coordination observation must match byte for byte. Common-window selection
strides are fixed to the earlier analysis. New windows use the same
correlation rule. Nested fifteen/eleven/eight/seven estimates use identical
retained common frames, with fixed-stride production prefixes of 16 and 32
time units.

The operational target is minimum symmetrized adjacent overlap of at least
0.01 in every full fifteen-state replica. This target is fixed before the
expanded collection and is a diagnostic, not an absolute accuracy or
equilibration criterion. The complete outcome, including target status,
replica endpoints and default independent comparisons, is in
`benchmarks/results/research-followup/bridge_fifteen/analysis.json`.

## Numerical interpretation

The reference analysis conditions the same MBAR equations with BAR-derived
state constants and restores their offsets. The independent checker uses
the original reduced energies in PyMBAR 4.0.3. The original per-particle
profile tolerance of 2e-8 and overlap tolerance of 1e-7 are unchanged.
Default, BAR-initialized and reference-initialized diagnostics remain in
failed independent cases; reference initialization is not independent
confirmation. Logarithmic cut-flow balance checks weak connections without
subtracting almost-equal total counts.

An accurately solved finite-data equation can still give a sampling-sensitive
free energy. Four replicas, estimated correlation strides and finite prefixes
do not establish calibrated intervals, absence of bias or a globally optimal
grid. The adaptive expansion is separate from the original frozen
confirmation and makes no wall-time or universal efficiency claim.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.research_followup bridge --out build/bridge-eleven-reproduction --workers 4
python3 -m benchmarks.followup_analysis bridge --data build/bridge-eleven-reproduction
python3 -m benchmarks.bridge_refinement --source build/followup-bridge --out build/bridge-expanded-reproduction --workers 4
python3 -m benchmarks.followup_analysis bridge --data build/bridge-expanded-reproduction
```

The adaptive replay driver requires the exact earlier analysis digest named
by its protocol, plus matching runtime modules, Python/NumPy versions and
collector. Use the retained original collection for an exact historical
replay; a different environment is a new comparison. Published complete
merged CSV files are compressed. Expand them in a disposable copy before
reanalysis; `published.json` verifies their original complete-content hashes
without requiring unpublished per-replica directories. Raw replica receipts
were checked before publication.

The saved free-energy records include the multistate endpoint and
lambda=0.3 scalar trajectory observations. Those observations are not an
instantaneous MBAR free energy. Coordinate frames were not retained for this
collection.
