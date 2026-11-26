"""Topology-based weights for short-range pair forces."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType


@dataclass(frozen=True)
class SpecialBonds:
    """Weight nonbonded pairs at shortest bond distances one, two, and three."""

    bonds: tuple[tuple[int, int], ...]
    lj: tuple[float, float, float]
    coul: tuple[float, float, float] = (1., 1., 1.)
    _weights: MappingProxyType = field(init=False, repr=False, compare=False)
    _coul_weights: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        weights = tuple(self.lj)
        if len(weights) != 3 or any(isinstance(w, bool) or not isinstance(w, Real)
                                    or not 0 <= w <= 1 for w in weights):
            raise ValueError("special_bonds lj requires three weights between zero and one")
        weights = tuple(map(float, weights))
        coul = tuple(self.coul)
        if len(coul) != 3 or any(isinstance(w, bool) or not isinstance(w, Real)
                                 or not 0 <= w <= 1 for w in coul):
            raise ValueError('special_bonds coul requires three weights between zero and one')
        coul = tuple(map(float, coul))
        neighbors = {}
        bonds = []
        for a, b in self.bonds:
            if any(isinstance(i, bool) or not isinstance(i, Integral) for i in (a, b)):
                raise ValueError("special bond endpoints must be integer particle IDs")
            a, b = sorted((int(a), int(b)))
            if a == b or b in neighbors.get(a, ()):
                raise ValueError("special bonds must connect distinct particles once")
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
            bonds.append((a, b))

        # Traverse one shell at a time. In a ring, the first visit determines
        # the weight even if longer paths connect the same pair.
        factors, coul_factors = {}, {}
        for start in neighbors:
            seen = {start}
            frontier = {start}
            for weight, coul_weight in zip(weights, coul):
                frontier = {end for node in frontier for end in neighbors[node]} - seen
                if not frontier:
                    break
                seen.update(frontier)
                if weight != 1:
                    for end in frontier:
                        factors[start, end] = weight
                if coul_weight != 1:
                    for end in frontier:
                        coul_factors[start, end] = coul_weight
        object.__setattr__(self, "bonds", tuple(sorted(bonds)))
        object.__setattr__(self, "lj", weights)
        object.__setattr__(self, "coul", coul)
        object.__setattr__(self, "_weights", MappingProxyType(factors))
        object.__setattr__(self, "_coul_weights", MappingProxyType(coul_factors))

    def _validate_ids(self, ids):
        available = ids if isinstance(ids, range) else set(ids)
        for edge in self.bonds:
            for endpoint in edge:
                if endpoint not in available:
                    raise ValueError(f"unknown special bond particle ID {endpoint}")
