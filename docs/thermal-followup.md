# Diagnosing the finite-duration temperature offset

The GUI model-fluid collection produced a mean of 1.6276 in three
cold-start runs targeting T=1.6 over the retained part of a 20-time-unit run.
The follow-up investigates that observation without changing the thermostat,
interaction or random seeds to obtain a favorable result.

## Fixed fresh-seed experiment

`benchmarks/protocols/followup-protocol.json` fixes 48 runs before collection: 108 particles,
density 0.5, target 1.6, initial temperatures 0.2 and 3.0, timesteps 0.001 and
0.002, LJ and ideal-gas models, and six independent replicas per condition.
Each run lasts 100 time units. The primary interval is [20,100), observed
every 0.02 units and divided into eight ten-unit blocks. Kinetic temperature
uses all 3N degrees of freedom. Initial center momentum is removed, but no
ongoing momentum projection changes the bath's degrees of freedom.

Hot/cold cases share the initial velocity directions and bath stream within
each replica/model/timestep. They are paired controls, not twelve independent
replicas. Model and timestep streams use distinct offsets. The original
simulation code and all runtime-module hashes are recorded.

The four late LJ group means lie between 1.5964 and 1.5969; their approximate
six-replica Student intervals include 1.6. Hot-minus-cold and timestep
contrasts also include zero at this precision. Full estimates, early means,
block means and correlation diagnostics are retained in
`benchmarks/results/research-followup/thermal/analysis.json`.

The ideal-gas control tests zero interaction energy and P=rho*T. Its
temperature variance is compared with the canonical value 2*T^2/(3N).
Finite-step uniform stochastic forcing need not have an exactly Gaussian
invariant distribution. Frames and time blocks are not counted as additional
independent replicas.

## Continue the exact original trajectories

A separate, explicitly later diagnostic is fixed in
`benchmarks/protocols/thermal-continuation-protocol.json`. It continues all three original
offset-producing checkpoints from time 20 to 100 with their saved physical
phase. Original checkpoint hashes are required. The continued replica means
are 1.5991, 1.5955 and 1.5827; their mean is 1.5924, with an approximate
Student interval [1.5709,1.6139]. The original full-row means remain unchanged.

The offset does not persist at the measured precision in the continued
segment. Because the initial observation motivated cohort selection, its
early/late contrast is a conditional diagnostic, not a new confirmatory
significance test. These results do not establish exact thermostat accuracy,
equilibration of every slow mode or calibrated confidence coverage.

## Reproduce and inspect

With the arrays and research dependencies installed, use new output paths:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.research_followup thermal --out build/thermal-reproduction --workers 8
python3 -m benchmarks.followup_analysis thermal --data build/thermal-reproduction
python3 -m benchmarks.thermal_continuation --source ../matterweave-gui/build/local-experiments/mw-gui-model-fluid-48 --out build/continuation-reproduction
```

The collector requires its committed protocol and program. Worker processes
need local process communication. The continuation command also needs the
original collection's complete raw checkpoints, or an exactly reproduced
source collection matching their recorded digests.

Published scalar observations are losslessly compressed. For reanalysis,
copy the published directory to a disposable location, expand its
`raw/*/energies.csv.gz` files with `gzip -dk`, then run the analysis command
on that copy. The published-data marker limits this reanalysis check to the
complete scalar observations, whose original hashes are verified. Original
coordinate and input receipts remain in the records; only selected coordinate
series are published.

In the browser workbench's **Analysis** page, choose **Experiment summary**,
load the study's `summary.json`, select matching replicas and use its declared
analysis window. Compressed observation files are supported.
The [validation guide](validation.md) separates these sampling diagnostics
from software correctness and material accuracy.
