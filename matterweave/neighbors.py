"""Fixed-cutoff neighbor searches on a single snapshot."""

from dataclasses import dataclass, field
from itertools import combinations, product
from math import ceil, floor, hypot, isfinite, nextafter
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


def _check_search(cutoff, method):
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    if method not in ("auto", "all", "cell"):
        raise ValueError("neighbor search must be auto, all, or cell")


def _check_box(state, cutoff):
    widths = [h for h, p in zip(state.cell.face_heights, state.cell.periodic) if p] if state.cell else []
    if widths and cutoff > min(widths) / 2:
        raise ValueError("cutoff exceeds half the shortest cell length")


def _candidates(state, radius, method):
    if state.cell and (any(state.cell.tilts) or not all(state.cell.periodic)):
        return combinations(range(len(state.ids)), 2)
    counts = ()
    if state.cell:
        counts = tuple(max(1, floor(length / radius)) for length in state.cell.lengths)
    if method == "all" or (
        method == "auto" and (len(state.ids) < 32 or (counts and max(counts) <= 3))
    ):
        return combinations(range(len(state.ids)), 2)
    return _cell_candidates(state, radius, counts)


def _within(state, candidates, radius):
    cutoff_sq = radius * radius
    for i, j in candidates:
        delta = state.displacement(i, j)
        squared = sum(d*d for d in delta)
        if (hypot(*delta)<radius if not 0.<cutoff_sq<float('inf') else squared < cutoff_sq):
            yield i, j, delta, squared


def neighbor_pairs(state: State, cutoff: float, method: Search = "auto"
                   ) -> Iterator[tuple[int, int, Vector, float]]:
    """Yield (i, j, displacement i-j, squared distance) strictly inside cutoff."""
    _check_search(cutoff, method)
    if getattr(state,'_sum_periodic_images',False):
        yield from image_pairs(state,cutoff,limit=state._image_limit)
        return
    _check_box(state, cutoff)
    yield from _within(state, _candidates(state, cutoff, method), cutoff)


def image_pairs(state,cutoff,*,limit=100000,with_shifts=False):
    """All finite-cutoff images, including one representative of each self pair.

    Distinct particles use i<j and every translation. A self pair uses
    the half lattice whose first nonzero integer component is positive.
    Reciprocal-face bounds cover skewed and partly periodic cells.
    With shifts, append the integer translation of particle j, so that
    delta=position[i]-(position[j]+cell.cartesian(shift)).
    """
    _check_search(cutoff,'all')
    if type(limit) is not int or limit <= 0:
        raise ValueError('periodic image limit must be a positive integer')
    cell = state.cell
    if cell is None or not any(cell.periodic):
        for row in _within(state,combinations(range(len(state.ids)),2),cutoff):
            yield (*row,(0,0,0)) if with_shifts else row
        return
    from .core import Cell
    cell = Cell(tuple(map(float,cell.lengths)),tuple(map(float,cell.tilts)),cell.periodic)
    squared_cutoff = cutoff*cutoff
    if not 0. < squared_cutoff < float('inf'):
        raise ValueError('periodic image cutoff squared lies outside the finite range')
    widths = cell.face_heights
    bounds = tuple(cutoff/h for h in widths)
    if not all(map(isfinite,bounds)):
        raise ValueError('periodic image ranges exceed the finite range')
    n = len(state.ids)
    for i in range(n):
        for j in range(i,n):
            difference = tuple(float(a)-float(b) for a,b in zip(state.positions[i],state.positions[j]))
            if not all(map(isfinite,difference)):
                raise ValueError('periodic image displacement exceeds the finite range')
            fractional = cell.fractional(difference)
            if not all(map(isfinite,fractional)):
                raise ValueError('periodic image fractional displacement exceeds the finite range')
            # Component wrapping supplies a bounded lattice representative;
            # it need not be the closest vector because all images are tested.
            offset = tuple(round(v) if periodic else 0 for v,periodic in zip(fractional,cell.periodic))
            fractional = tuple(v-k if periodic else v for v,k,periodic in zip(fractional,offset,cell.periodic))
            axes = []
            candidates = 1
            for f,bound,periodic in zip(fractional,bounds,cell.periodic):
                if periodic:
                    low = ceil(nextafter(-f-bound,-float('inf')))
                    high = floor(nextafter(-f+bound,float('inf')))
                    candidates *= max(0,high-low+1)
                    if candidates > limit:
                        raise ValueError('periodic image candidate count exceeds max_images; increase it explicitly for this cell and cutoff')
                    axes.append(range(low,high+1))
                else:
                    axes.append((0,) if abs(f) <= bound else ())
            for image in product(*axes):
                if i == j and next((v for v in image if v),0) <= 0:
                    continue
                delta = cell.cartesian(tuple(f+k for f,k in zip(fractional,image)))
                squared = sum(d*d for d in delta)
                if squared < squared_cutoff:
                    if with_shifts:yield i,j,delta,squared,tuple(k-n for k,n in zip(offset,image))
                    else:yield i,j,delta,squared


@dataclass(frozen=True)
class _Build:
    state: State
    pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class VerletList:
    """Reusable candidate pairs with a displacement-triggered rebuild."""

    cutoff: float
    skin: float
    method: Search = "auto"
    _build: _Build | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        _check_search(self.cutoff, self.method)
        if not isfinite(self.skin) or self.skin <= 0 or not isfinite(self.cutoff + self.skin):
            raise ValueError("skin must be positive and the search radius finite")

    def _needs_rebuild(self, state, reference):
        if state.cell != reference.cell or state.ids != reference.ids:
            return True
        limit_sq = (0.5 * self.skin)**2
        for current, initial in zip(state.positions, reference.positions):
            dx, dy, dz = (a - b for a, b in zip(current, initial))
            if dx*dx + dy*dy + dz*dz > limit_sq:
                return True
        return False

    def pairs(self, state: State) -> Iterator[tuple[int, int, Vector, float]]:
        """Return current neighbors, keeping the physical cutoff strict."""
        if getattr(state,'_sum_periodic_images',False):
            return image_pairs(state,self.cutoff,limit=state._image_limit)
        _check_box(state, self.cutoff)
        build = self._build
        if build is None or self._needs_rebuild(state, build.state):
            radius = self.cutoff + self.skin
            candidates = _candidates(state, radius, self.method)
            indices = tuple((i, j) for i, j, _, _ in _within(state, candidates, radius))
            build = _Build(state, indices)
            object.__setattr__(self, "_build", build)
        return _within(state, build.pairs, self.cutoff)
