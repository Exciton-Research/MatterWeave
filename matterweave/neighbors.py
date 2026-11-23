"""Fixed-cutoff neighbor searches on a single snapshot."""

from itertools import combinations, product
from math import floor, isfinite
from typing import Iterator, Literal

from .core import State, Vector

Search = Literal["auto", "all", "cell"]


def _cell_candidates(state, cutoff, counts):
    bins = {}
    keys = []
    for index, position in enumerate(state.positions):
        if state.cell:
            key = tuple(min(n - 1, floor((x % length) / length * n))
                        for x, length, n in zip(position, state.cell.lengths, counts))
        else:
            key = tuple(floor(x / cutoff) for x in position)
        keys.append(key)
        bins.setdefault(key, []).append(index)

    adjacent = {}
    for key in bins:
        axes = []
        for axis, k in enumerate(key):
            indices = (k - 1, k, k + 1)
            if state.cell:
                indices = sorted({index % counts[axis] for index in indices})
            axes.append(indices)
        adjacent[key] = [bins[cell] for cell in product(*axes) if cell in bins]

    for i, key in enumerate(keys):
        # Match the reference summation order for reproducible forces.
        for j in sorted(j for bucket in adjacent[key] for j in bucket if j > i):
            yield i, j


def neighbor_pairs(state: State, cutoff: float, method: Search = "auto"
                   ) -> Iterator[tuple[int, int, Vector, float]]:
    """Yield (i, j, displacement i-j, squared distance) strictly inside cutoff."""
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    if method not in ("auto", "all", "cell"):
        raise ValueError("neighbor search must be auto, all, or cell")
    counts = ()
    if state.cell:
        if cutoff > min(state.cell.lengths) / 2:
            raise ValueError("cutoff exceeds half the shortest cell length")
        counts = tuple(floor(length / cutoff) for length in state.cell.lengths)
    use_all = method == "all" or (
        method == "auto" and (len(state.ids) < 32 or (counts and max(counts) <= 3))
    )
    if use_all:
        candidates = combinations(range(len(state.ids)), 2)
    else:
        candidates = _cell_candidates(state, cutoff, counts)
    cutoff_sq = cutoff * cutoff
    for i, j in candidates:
        delta = state.displacement(i, j)
        squared = sum(d*d for d in delta)
        if squared < cutoff_sq:
            yield i, j, delta, squared
