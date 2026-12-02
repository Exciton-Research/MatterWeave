# Post hoc static diagnosis of copper curvature sensitivity

This follow-up explains a sensitivity observed in the registered
`../copper-response/` increment sweep. It is a separate post hoc diagnostic,
with no new trajectories or independent parents. Its committed selection
rule chooses the largest absolute 1e-5-minus-1e-4 curvature change per volume
in cold universal-3, warm universal-3, warm universal-3 noninitial boundaries,
and Mishin groups. It retains all four selected configurations and outcomes.

`protocol.json` records that rule, exact cases, seven increments, the
1e-7-eV frozen-energy gate, executable and helper hashes. `results.json`
contains 84 native/source energy comparisons, all 28 curvature comparisons,
near-cutoff pair counts, endpoint table values and derivatives, and a
linearized cutoff calculation. It fingerprints all 93 original stored
artifacts, including the protocol, inputs and losslessly compressed source
screens and coordinate files. `verification.json` records exact static
reanalysis against the retained source energies and original saved arrays.

All 84 energy comparisons pass; their largest difference is 1.55e-11 eV.
Universal-3 has nonzero inside-cutoff energy derivatives. Pair crossings
closely explain its strongly increment-dependent finite differences in
both engines. The linearized prediction freezes central embedding
derivatives and is anchored at the measured 1e-4 curvature in the figure;
it is not applied as a correction. At tiny increments cancellation of
large total energies also amplifies native/source curvature differences.

The selected initial and terminal configurations lie outside the primary
half-open averaging window; the selected Mishin 64-ps configuration is at
its included lower boundary. A few selected static configurations neither
estimate nor bound the increment bias of the full production mean. The
registered 1e-4 component estimates and their parent intervals remain
conditional finite-increment diagnostics. Neither a negative instantaneous
curvature nor agreement of sampled total estimates establishes ensemble
instability or a converged microscopic allocation of thermal softening.

From the engine root, run:

```bash
python -m benchmarks.verify_copper_curvature \
  --out benchmarks/results/copper-curvature-diagnostic
```

This checks original hashes, selected state identities, native energy derivatives,
cutoff calculations and every retained source energy without rerunning
dynamics. NumPy, the original copper archives and identified potential
tables in `../potentials/` are required. Full methods and reproduction
commands are in `docs/copper-response.md` and the copper Supporting Information.
