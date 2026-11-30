# MBAR vector files

`iter_mbar`, `read_mbar`, and `MBARWriter` connect source
`fix ave/time ... mode vector` output from `compute mbar` to the native
[multistate solver](multistate.md), using only the standard library.

```python
from matterweave import read_mbar, multistate_free_energy

data = read_mbar('scores.mbar', window=50000)
result = multistate_free_energy(data.reduced_potentials,
                                data.sample_counts, temperature=.7)
```

The file contains a comment header followed by blocks:

```text
0 3
1 0
2 -0.12345678901234566
3 -0.23456789012345677
1 3
1 0
2 -0.12356789012345678
3 -0.23467890123456789
```

Each block starts with a nonnegative 64-bit step and target-state count.
Each following row contains a one-based target-state index and one finite
reduced potential. Row order may vary, but every index must appear exactly
once. Samples must have strictly increasing steps and a common target-state
count of at least two. Empty/comment lines are accepted between records.
Additional value columns and YAML score files are outside this format.

`iter_mbar(path)` streams immutable `MBARSample(step, reduced_potentials)`
records. `read_mbar(path, window)` additionally assigns a sampling state with
`max(0, (step-1)//window)`, following the source held-state convention.
Step zero belongs to sampling state zero; a boundary step still belongs
to the preceding state. The positive integer window must match the actual
held-state schedule. No parameter schedule or equilibrium is inferred.

`MBARData` retains every sample, the sampling-state labels, per-state sample
counts, the held window and the solver-ready matrix. Its
`reduced_potentials[k][n]` contains target state `k` in rows and chronological
pooled samples `n` in columns. Counts can differ and are never truncated.
Unsampled target states have count zero and are supported by the native
solver. Set `require_all_states=True` to require every target state to have
samples. A step outside the declared target-state windows fails.

```python
from matterweave import MBARSample, MBARWriter

with MBARWriter('native.mbar') as writer:
    writer.write(MBARSample(frame.step, observation.reduced_potentials))
```

`write_mbar(path, samples)` is a convenience wrapper around the context
writer. Output uses 17 significant digits, preserving finite float values,
and creates files exclusively so an existing result is retained. Writers
require the same state count and increasing steps throughout the stream.
They do not alter physical snapshots, scores or checkpoints.

Reader and writer limits default to 128 target states, one million samples,
one million values and 128 MiB. The reader additionally limits a line to
4,096 bytes. These bounds are explicit keyword options and apply together.
Reading is bounded before allocating complete blocks. Non-ASCII input,
nonfinite values, missing/duplicate rows, inconsistent state counts,
truncated blocks and malformed records fail with clear errors.

MBAR requires instantaneous reduced potentials. Recognized source headers
with scalar mode or running/window averages are rejected. A custom header
cannot establish how the values were produced; use `Nrepeat=1`, `ave one`
and enough output digits. Values are preserved as written, and lost source
precision cannot be recovered. These files contain scores, rather than the
physical configuration needed to restart dynamics.

An [executable example](../examples/mbar_io.py) writes and reads a finite-state
score file and solves its independently known free energies without NumPy.
It can also read an existing file with `--input` and `--window`.

## Source references and validation

References use revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[compute mbar](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_mbar.rst),
[fix ave/time manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_ave_time.rst),
[fix_ave_time.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_ave_time.cpp), and
[lmp2ukln.py](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/fep/lmp2ukln.py).
The block layout, one-based rows, reduced values and sampling-window
classification were checked against both manual and implementation.

The source converter requires samples from every state and truncates all
states to their minimum sample count. Native retains every sample and
provides explicit counts, including zero counts for unsampled targets.
For the source converter's retained subset, both original source files and
native rewrites produce byte-identical numeric arrays. Actual source
fixtures include the recorded initial step zero and complete or shortened
final windows; native preserves their unequal counts. Source executables
and tools are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.mbar_io \
  --lmp build/reference-fep/lmp --lammps-root .. --out /tmp/mbar-file-results
```

The [saved benchmark](../benchmarks/results/mbar-files/README.md) produces
actual source vector files with held coupling updates, compares the original
source converter on both source and native files, and verifies complete
finite-state partition pipelines independently. Unit tests cover precision,
unequal counts, missing states, row order, malformed files, exclusive
creation and resource limits.
