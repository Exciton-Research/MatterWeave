"""Measure integration throughput and profile force, neighbor and frame costs."""

import argparse
import cProfile
import csv
import json
from pathlib import Path
import platform
import pstats
from statistics import median
from time import perf_counter
from tempfile import TemporaryFile

import numpy as np

from matterweave import HarmonicBonds, LennardJones
from matterweave.array_md import periodic_md


def initial(side):
    x = np.indices((side,)*3).reshape(3, -1).T * 1.3
    v = np.random.default_rng(42).normal(0, .8, x.shape)
    return x, v, (1.3*side,)*3


def consume(side, steps, workers, profile=None):
    frames = periodic_md(*initial(side), model=LennardJones(skin=.3), steps=steps, workers=workers)
    next(frames)  # Exclude initialization and the first force evaluation.
    if profile is not None:
        profile.enable()
    start = perf_counter()
    rebuilds = 0
    for frame in frames:
        rebuilds += frame.neighbors_rebuilt
    elapsed = perf_counter()-start
    if profile is not None:
        profile.disable()
    return elapsed, rebuilds


def measure_phases(side, steps, workers, system):
    """Separate initialization, integration and four-column CSV output time."""
    start = perf_counter()
    x, v, box = initial(side)
    bonds = None
    if system == 'chains':
        bonds = HarmonicBonds([(i, i+1) for i in range(len(x)) if (i+1) % side], 30., 1.3)
    frames = periodic_md(x, v, box, model=LennardJones(skin=.3), bonds=bonds,
                         steps=steps, workers=workers)
    next(frames)
    initialization = perf_counter()-start
    output_seconds, rebuilds = 0., 0
    with TemporaryFile(mode='w+t') as output:
        writer = csv.writer(output, lineterminator='\n')
        start = perf_counter()
        for frame in frames:
            rebuilds += frame.neighbors_rebuilt
            before_output = perf_counter()
            writer.writerow([frame.step, f'{frame.potential_energy:.12g}', f'{frame.kinetic_energy:.12g}',
                             f'{frame.potential_energy+frame.kinetic_energy:.12g}'])
            output_seconds += perf_counter()-before_output
        before_flush = perf_counter()
        output.flush()
        output_seconds += perf_counter()-before_flush
        elapsed = perf_counter()-start
    return initialization, elapsed-output_seconds, output_seconds, rebuilds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.side < 4 or min(args.steps, args.workers, args.repeats) < 1:
        parser.error("side must be at least 4; steps, workers and repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'phases.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['system', 'particles', 'workers', 'steps', 'trial', 'initialization_seconds',
                         'integration_seconds', 'csv_output_seconds', 'neighbor_rebuilds'])
        for system in ('fluid', 'chains'):
            for trial in range(args.repeats):
                writer.writerow([system, args.side**3, args.workers, args.steps, trial,
                                 *measure_phases(args.side, args.steps, args.workers, system)])
    trials = [consume(args.side, args.steps, args.workers) for _ in range(args.repeats)]
    with (args.out/"timing.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("particles workers steps trial seconds steps_per_second rebuilds".split())
        for i, (seconds, rebuilds) in enumerate(trials):
            writer.writerow([args.side**3, args.workers, args.steps, i, seconds, args.steps/seconds, rebuilds])
    profile = cProfile.Profile()
    consume(args.side, args.steps, args.workers, profile)
    profile.dump_stats(str(args.out/"integration.prof"))
    with (args.out/"profile.txt").open("w") as stream:
        pstats.Stats(profile, stream=stream).strip_dirs().sort_stats("tottime").print_stats(35)
    processor = platform.processor()
    if not processor and Path("/proc/cpuinfo").is_file():
        processor = next((line.split(":", 1)[1].strip() for line in
                          Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    metadata = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                    processor=processor, median_steps_per_second=args.steps/median(t[0] for t in trials),
                    side=args.side, steps=args.steps, workers=args.workers, repeats=args.repeats,
                    notes="Unprofiled repeated timing excludes initialization. cProfile is a separate run; threaded native time is not attributed to worker functions.")
    (args.out/"environment.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
