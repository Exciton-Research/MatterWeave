"""Run from the repository root with python -m benchmarks.restart (Linux)."""

import argparse
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave.array_md import periodic_lj
from matterweave.checkpoint import restart, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=48)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    side = args.side
    x = 1.3 * np.indices((side,)*3).reshape(3, -1).T
    v = np.random.default_rng(42).normal(0, 0.8, x.shape)
    frames = periodic_lj(x, v, (1.3*side,)*3, steps=args.steps, workers=args.workers)
    frame = next(frames)
    rebuilds = 0
    start = perf_counter()
    for frame in frames:
        rebuilds += frame.neighbors_rebuilt
    elapsed = perf_counter() - start
    with TemporaryDirectory() as directory:
        path = Path(directory) / "run.npz"
        save_checkpoint(path, frame)
        start = perf_counter()
        resumed = restart(path, steps=0, workers=args.workers)
        restored = next(resumed)
        restart_seconds = perf_counter() - start
        resumed.close()
        np.testing.assert_array_equal(restored.forces, frame.forces)
        print(f"particles={len(x)} workers={args.workers} steps/s={args.steps/elapsed:.3f} "
              f"rebuilds={rebuilds} checkpoint_bytes={path.stat().st_size} "
              f"restart_s={restart_seconds:.3f} peak_MiB={getrusage(RUSAGE_SELF).ru_maxrss/1024:.1f}")


if __name__ == "__main__":
    main()
