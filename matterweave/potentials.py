"""Independent energy and force terms for the serial reference engine."""

from dataclasses import dataclass, field
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt
from operator import index

from .core import Evaluation
from .neighbors import Search, VerletList, neighbor_pairs


def _pair_sum(state, pairs, interaction):
    forces = [[0., 0., 0.] for _ in state.ids]
    energy = 0.
    for i, j, delta, squared in pairs:
        if squared == 0:
            raise ValueError("interacting particles overlap")
        term, scale = interaction(squared)
        energy += term
        for axis, d in enumerate(delta):
            component = scale * d
            forces[i][axis] += component
            forces[j][axis] -= component
    return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class LennardJones:
    """Energy-shifted at the cutoff. The force is discontinuous there."""

    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 2.5
    search: Search = "auto"
    skin: float = 0.0
    _neighbors: VerletList | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.epsilon, self.sigma, self.cutoff)):
            raise ValueError("Lennard-Jones parameters must be positive and finite")

        if self.skin != 0:
            neighbors = VerletList(self.cutoff, self.skin, self.search)
            object.__setattr__(self, "_neighbors", neighbors)

    def evaluate(self, state):
        c6 = (self.sigma / self.cutoff)**6
        shift = 4 * self.epsilon * c6 * (c6 - 1)

        def interaction(squared):
            r6 = (self.sigma**2 / squared)**3
            return (4 * self.epsilon * r6 * (r6 - 1) - shift,
                    24 * self.epsilon * r6 * (2*r6 - 1) / squared)

        if self._neighbors is None:
            pairs = neighbor_pairs(state, self.cutoff, self.search)
        else:
            pairs = self._neighbors.pairs(state)
        return _pair_sum(state, pairs, interaction)


@dataclass(frozen=True)
class HarmonicBonds:
    """Each pair uses stable particle IDs and the minimum-image distance."""

    bonds: tuple[tuple[int, int], ...]
    stiffness: float
    length: float

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.stiffness, self.length)):
            raise ValueError("bond stiffness and length must be positive and finite")
        bonds = tuple(tuple(sorted(pair)) for pair in self.bonds)
        if len(set(bonds)) != len(bonds) or any(len(b) != 2 or b[0] == b[1] for b in bonds):
            raise ValueError("expected unique bonds between distinct particles")
        object.__setattr__(self, "bonds", bonds)

    def evaluate(self, state):
        indices = {pid: i for i, pid in enumerate(state.ids)}
        def pairs():
            for a, b in self.bonds:
                i, j = indices[a], indices[b]
                delta = state.displacement(i, j)
                yield i, j, delta, sum(d*d for d in delta)

        def interaction(squared):
            r = sqrt(squared)
            extension = r - self.length
            return 0.5*self.stiffness*extension**2, -self.stiffness*extension/r

        return _pair_sum(state, pairs(), interaction)


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _torsion(left, axis, right, terms, *, atan=atan2, cosine=cos, sine=sin, any_true=bool):
    """One torsion or a batch. Each vector holds three scalar or array components."""
    zero = 0. * axis[0]
    if all(n == 0 or amplitude == 0 for amplitude, n, phase in terms):
        energy = sum(amplitude * (1 + cos(phase)) for amplitude, n, phase in terms if n == 0)
        return energy + zero, ((zero, zero, zero),) * 4
    first = _cross(axis, left)
    last = _cross(axis, right)
    first_sq, last_sq = _dot(first, first), _dot(last, last)
    if any_true((first_sq == 0) | (last_sq == 0)):
        raise ValueError("torsion requires two defined bond planes")
    length_sq = _dot(axis, axis)
    length = length_sq**0.5
    phi = atan(length * _dot(first, right), _dot(first, last))
    energy = torque = zero
    for amplitude, n, phase in terms:
        argument = n * phi - phase
        energy = energy + amplitude * (1 + cosine(argument))
        torque = torque + amplitude * n * sine(argument)

    # Endpoint forces follow the plane normals. The two middle forces account
    # for the change in the rotation axis when its endpoints move.
    fi = tuple((-torque * length / first_sq) * x for x in first)
    fl = tuple((torque * length / last_sq) * x for x in last)
    alpha, beta = _dot(left, axis) / length_sq, _dot(right, axis) / length_sq
    shift = tuple(alpha * a + beta * b for a, b in zip(fi, fl))
    fj = tuple(s - a for s, a in zip(shift, fi))
    fk = tuple(-s - b for s, b in zip(shift, fl))
    return energy, (fi, fj, fk, fl)


@dataclass(frozen=True)
class FourierDihedrals:
    """Proper i-j-k-l torsions with (amplitude, multiplicity, phase in radians) terms."""

    dihedrals: tuple[tuple[int, int, int, int], ...]
    terms: tuple[tuple[float, int, float], ...]

    def __post_init__(self):
        topology = []
        for group in self.dihedrals:
            try:
                ids = tuple(map(index, group))
            except TypeError as exc:
                raise ValueError("dihedral particle IDs must be integers") from exc
            if len(ids) != 4 or len(set(ids)) != 4:
                raise ValueError("a dihedral requires four distinct particles")
            topology.append(min(ids, ids[::-1]))
        if len(set(topology)) != len(topology):
            raise ValueError("duplicate dihedral")
        terms = []
        for amplitude, multiplicity, phase in self.terms:
            try:
                n = index(multiplicity)
            except TypeError as exc:
                raise ValueError("torsion multiplicity must be an integer") from exc
            if n < 0 or not isfinite(amplitude) or not isfinite(phase):
                raise ValueError("expected finite torsion coefficients and nonnegative multiplicity")
            terms.append((float(amplitude), n, float(phase)))
        if not terms:
            raise ValueError("a dihedral requires at least one Fourier term")
        object.__setattr__(self, "dihedrals", tuple(topology))
        object.__setattr__(self, "terms", tuple(terms))

    def evaluate(self, state):
        indices = {pid: row for row, pid in enumerate(state.ids)}
        forces = [[0., 0., 0.] for _ in state.ids]
        energy = 0.
        for group in self.dihedrals:
            try:
                i, j, k, l = (indices[pid] for pid in group)
            except KeyError as exc:
                raise ValueError(f"unknown dihedral particle ID {exc.args[0]}") from exc
            term, additions = _torsion(state.displacement(i, j), state.displacement(k, j),
                                       state.displacement(l, k), self.terms)
            energy += term
            for row, addition in zip((i, j, k, l), additions):
                for axis in range(3):
                    forces[row][axis] += addition[axis]
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class HarmonicAngles:
    """Harmonic bending of i-j-k triplets about vertex j, with angles in radians."""

    angles: tuple[tuple[int, int, int], ...]
    stiffness: float
    theta0: float

    def __post_init__(self):
        if not isfinite(self.stiffness) or self.stiffness <= 0:
            raise ValueError("angle stiffness must be positive and finite")
        if not 0 <= self.theta0 <= pi:
            raise ValueError("equilibrium angle must be between zero and pi radians")
        angles = []
        for triplet in self.angles:
            try:
                i, j, k = map(index, triplet)
            except (ValueError, TypeError) as exc:
                raise ValueError("each angle requires three integer particle IDs") from exc
            if len({i, j, k}) != 3:
                raise ValueError("an angle requires three distinct particles")
            angles.append((min(i, k), j, max(i, k)))
        if len(set(angles)) != len(angles):
            raise ValueError("duplicate angle")
        object.__setattr__(self, "angles", tuple(angles))

    def evaluate(self, state):
        indices = {pid: row for row, pid in enumerate(state.ids)}
        forces = [[0., 0., 0.] for _ in state.ids]
        energy = 0.
        for triplet in self.angles:
            try:
                i, j, k = (indices[pid] for pid in triplet)
            except KeyError as exc:
                raise ValueError(f"unknown angle particle ID {exc.args[0]}") from exc
            a, b = state.displacement(i, j), state.displacement(k, j)
            ra, rb = hypot(*a), hypot(*b)
            if ra == 0 or rb == 0:
                raise ValueError("angle has a zero-length arm")
            normal = _cross(a, b)
            area = hypot(*normal)
            theta = atan2(area, sum(x*y for x, y in zip(a, b)))
            deviation = theta - self.theta0
            if area == 0:
                if deviation != 0:
                    raise ValueError("bending force is undefined for a collinear angle away from equilibrium")
                continue
            energy += 0.5 * self.stiffness * deviation**2
            normal = tuple(x / area for x in normal)
            tangent_i = _cross(normal, tuple(x / ra for x in a))
            tangent_k = _cross(tuple(x / rb for x in b), normal)
            torque = self.stiffness * deviation
            for axis in range(3):
                fi = torque * tangent_i[axis] / ra
                fk = torque * tangent_k[axis] / rb
                forces[i][axis] += fi
                forces[k][axis] += fk
                forces[j][axis] -= fi + fk
        return Evaluation(energy, tuple(map(tuple, forces)))
