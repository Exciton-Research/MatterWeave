"""Independent energy and force terms for the serial reference engine."""

from bisect import bisect_right
from dataclasses import dataclass, field
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt
from operator import index
from itertools import combinations_with_replacement
from types import MappingProxyType
from typing import NamedTuple

from .core import Evaluation, particle_type
from .pressure import _add_outer
from .neighbors import Search, VerletList, neighbor_pairs
from .special_bonds import SpecialBonds,_pair_weight


class _VirialPotential:
    def evaluate(self, state):
        return self._evaluate(state, None)

    def evaluate_with_virial(self, state):
        # A subclass with its own force law must supply its own virial too.
        if type(self).evaluate is not _VirialPotential.evaluate:
            return self.evaluate(state)
        tally = [0.]*6
        result = self._evaluate(state, tally)
        return Evaluation(result.energy, result.forces, tuple(tally), result.charges, result.torques,result.contact_history,
                          result.virial_lower)


def _pair_sum(state, pairs, interaction, tally, special_bonds=None,allow_overlap=False):
    forces = [[0., 0., 0.] for _ in state.ids]
    energy = 0.
    if special_bonds is not None:
        special_bonds._validate_ids(state.ids)
    for i, j, delta, squared in pairs:
        if special_bonds is not None or getattr(state,'_image_special',None) is not None:
            weight = _pair_weight(state,special_bonds,i,j,delta)
            if weight == 0:
                continue
        if squared == 0 and not allow_overlap:
            raise ValueError("interacting particles overlap")
        term, scale, direction = interaction(i, j, squared, delta)
        if special_bonds is not None or getattr(state,'_image_special',None) is not None:
            term *= weight
            scale *= weight
        energy += term
        if tally is not None:
            _add_outer(tally, delta, tuple(scale*d for d in direction))
        if i == j:
            continue
        for axis, d in enumerate(direction):
            component = scale * d
            forces[i][axis] += component
            forces[j][axis] -= component
    if not isfinite(energy) or not all(all(map(isfinite, row)) for row in forces):
        raise ValueError("force or potential energy exceeds the finite range")
    return Evaluation(energy, tuple(map(tuple, forces)))


class _LJParameters(NamedTuple):
    epsilon: float
    sigma_squared: float
    cutoff_squared: float
    shift: float


def _lj_parameters(epsilon, sigma, cutoff):
    c6 = (sigma / cutoff)**6
    return _LJParameters(epsilon, sigma**2, cutoff**2, 4 * epsilon * c6 * (c6 - 1))


def _quadratic_lj(r6,u,gap,epsilon):
    # Factored forms retain the quadratic energy and linear force limits
    # near the cutoff without subtracting almost equal endpoint values.
    p2 = 1.+u*(2.+3.*u)
    p5 = 1.+u*(2.+u*(3.+u*(4.+u*(5.+6.*u))))
    p3 = 1.+u*(1.+u*(1.+u))
    p6 = 1.+u*(1.+u*(1.+u*(1.+u*(1.+u*(1.+u)))))
    return (4.*epsilon*gap*gap*(r6*r6*p5-r6*p2),
            24.*epsilon*gap*(2.*r6*r6*p6-r6*p3))


def _lj_interaction(params, squared, delta, force_shift=False,quadratic_shift=False):
    epsilon, sigma_sq, _, shift = params
    if epsilon == 0:
        return 0., 0., delta
    if quadratic_shift:
        delta = tuple(map(float,delta))
        squared = sum(d*d for d in delta)
    try:
        r6 = (sigma_sq / squared)**3
    except OverflowError as exc:
        raise ValueError("Lennard-Jones interaction exceeds the finite range") from exc
    virial = 24 * epsilon * r6 * (2*r6 - 1)
    energy = 4 * epsilon * r6 * (r6 - 1) - shift
    if force_shift:
        distance, cutoff = sqrt(squared), sqrt(params.cutoff_squared)
        c6 = (sigma_sq / params.cutoff_squared)**3
        at_cutoff = 24 * epsilon * c6 * (2*c6 - 1) / cutoff
        energy += (distance-cutoff)*at_cutoff
        virial -= distance*at_cutoff
    elif quadratic_shift:
        u = squared/params.cutoff_squared
        gap = (params.cutoff_squared-squared)/params.cutoff_squared
        energy,virial = _quadratic_lj(r6,u,gap,epsilon)
    scale = virial / squared
    if not isfinite(scale):
        distance = sqrt(squared)
        scale = virial / distance
        delta = tuple(d / distance for d in delta)
    return energy, scale, delta


@dataclass(frozen=True)
class LennardJones(_VirialPotential):
    """LJ with an energy shift, linear force shift or quadratic energy shift."""

    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 2.5
    search: Search = "auto"
    skin: float = 0.0
    special_bonds: SpecialBonds | None = None
    cutoff_mode: str = "energy_shift"
    _neighbors: VerletList | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self):
        _check_cutoff_mode(self.cutoff_mode)
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError("expected a SpecialBonds topology")
        if (not isfinite(self.epsilon) or self.epsilon < 0 or
                not all(isfinite(x) and x > 0 for x in (self.sigma,self.cutoff))):
            raise ValueError("Lennard-Jones epsilon must be nonnegative; sigma and cutoff must be positive and finite")
        if self.cutoff_mode == 'quadratic_shift':
            for name in ('epsilon','sigma','cutoff'):
                object.__setattr__(self,name,float(getattr(self,name)))

        if self.skin != 0:
            neighbors = VerletList(self.cutoff, self.skin, self.search)
            object.__setattr__(self, "_neighbors", neighbors)

    def _evaluate(self, state, tally):
        params = _lj_parameters(self.epsilon, self.sigma, self.cutoff)

        def interaction(i, j, squared, delta):
            return _lj_interaction(params, squared, delta, self.cutoff_mode == "force_shift",self.cutoff_mode == "quadratic_shift")

        if self._neighbors is None:
            pairs = neighbor_pairs(state, self.cutoff, self.search)
        else:
            pairs = self._neighbors.pairs(state)
        if self.epsilon == 0:
            pairs = (p for p in pairs if False)
        return _pair_sum(state, pairs, interaction, tally, self.special_bonds)


def _check_cutoff_mode(mode):
    if mode not in ("energy_shift", "force_shift", "quadratic_shift"):
        raise ValueError("cutoff_mode must be energy_shift, force_shift or quadratic_shift")


def _geometric_mean(a, b):
    product = a * b
    return sqrt(product) if 0 < product < float("inf") else sqrt(a) * sqrt(b)


def _mix_distance(a, b, rule):
    if a == b:
        return a
    if rule == "geometric":
        return _geometric_mean(a, b)
    if rule == "arithmetic":
        return .5*a + .5*b
    high, low = max(a, b), min(a, b)
    return high * ((1 + (low/high)**6) / 2)**(1/6)


@dataclass(frozen=True)
class LennardJonesMixture(_VirialPotential):
    """Shifted LJ for typed particles. Rows contain i, j, epsilon, sigma, cutoff."""

    coefficients: tuple[tuple[int, int, float, float, float], ...]
    mix: str = "geometric"
    skin: float = 0.
    search: Search = "auto"
    cutoff: float = field(init=False)
    special_bonds: SpecialBonds | None = None
    cutoff_mode: str = "energy_shift"
    _parameters: dict = field(init=False, repr=False, compare=False)
    _neighbors: VerletList | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        _check_cutoff_mode(self.cutoff_mode)
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError("expected a SpecialBonds topology")
        if self.mix not in ("geometric", "arithmetic", "sixthpower"):
            raise ValueError("mix must be geometric, arithmetic, or sixthpower")
        if self.search not in ("auto", "all", "cell"):
            raise ValueError("neighbor search must be auto, all, or cell")
        explicit = {}
        for a, b, epsilon, sigma, cutoff in self.coefficients:
            key = tuple(sorted((particle_type(a), particle_type(b))))
            if key in explicit:
                raise ValueError(f"duplicate LJ coefficients for types {key}")
            if (not isfinite(epsilon) or epsilon < 0 or
                    not all(isfinite(x) and x > 0 for x in (sigma,cutoff))):
                raise ValueError("Lennard-Jones epsilon must be nonnegative; sigma and cutoff must be positive and finite")
            explicit[key] = float(epsilon), float(sigma), float(cutoff)
        labels = sorted({t for pair in explicit for t in pair})
        if not labels or any((t, t) not in explicit for t in labels):
            raise ValueError("each type requires like-pair LJ coefficients")
        parameters = {}
        max_cutoff = 0.
        for a, b in combinations_with_replacement(labels, 2):
            if (a, b) in explicit:
                epsilon, sigma, cutoff = explicit[a, b]
            else:
                ea, sa, ca = explicit[a, a]
                eb, sb, cb = explicit[b, b]
                epsilon = _geometric_mean(ea, eb)
                if self.mix == "sixthpower":
                    ratio = (min(sa, sb) / max(sa, sb))**3
                    epsilon *= 2 * ratio / (1 + ratio**2)
                sigma = _mix_distance(sa, sb, self.mix)
                cutoff = _mix_distance(ca, cb, self.mix)
            parameters[a, b] = parameters[b, a] = _lj_parameters(epsilon, sigma, cutoff)
            max_cutoff = max(max_cutoff, cutoff)
        rows = tuple((*k, *explicit[k]) for k in sorted(explicit))
        object.__setattr__(self, "coefficients", rows)
        object.__setattr__(self, "_parameters", MappingProxyType(parameters))
        object.__setattr__(self, "cutoff", max_cutoff)
        if self.skin != 0:
            object.__setattr__(self, "_neighbors", VerletList(max_cutoff, self.skin, self.search))

    def _check_types(self, labels):
        for t in labels:
            if (t, t) not in self._parameters:
                raise ValueError(f"missing like-pair LJ coefficients for type {t}")

    def _evaluate(self, state, tally):
        self._check_types(set(state.types))

        def interaction(i, j, squared, delta):
            params = self._parameters[state.types[i], state.types[j]]
            if squared >= params.cutoff_squared:
                return 0., 0., delta
            return _lj_interaction(params, squared, delta, self.cutoff_mode == "force_shift",self.cutoff_mode == "quadratic_shift")

        pairs = (self._neighbors.pairs(state) if self._neighbors is not None else
                 neighbor_pairs(state, self.cutoff, self.search))
        pairs = (p for p in pairs if self._parameters[state.types[p[0]],state.types[p[1]]].epsilon != 0)
        return _pair_sum(state, pairs, interaction, tally, self.special_bonds)


def _hermite(radius, left, right, e0, e1, f0, f1):
    """Cubic energy and its exact negative radial derivative."""
    h = right-left
    t = (radius-left)/h
    b = -h*f0
    c = 3*(e1-e0) + h*(2*f0+f1)
    d = 2*(e0-e1) - h*(f0+f1)
    return e0+t*(b+t*(c+t*d)), -(b+t*(2*c+3*t*d))/h


@dataclass(frozen=True)
class TabulatedPair(_VirialPotential):
    """Radial pair tables with linear or conservative cubic interpolation."""

    radii: tuple[float, ...]
    energies: tuple[float, ...]
    forces: tuple[float, ...]
    skin: float = 0.
    search: Search = "auto"
    special_bonds: SpecialBonds | None = None
    interpolation: str = "linear"
    _squared: tuple = field(init=False, repr=False, compare=False)
    _scales: tuple = field(init=False, repr=False, compare=False)
    _neighbors: VerletList | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.interpolation not in ("linear", "hermite"):
            raise ValueError("interpolation must be linear or hermite")
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError("expected a SpecialBonds topology")
        for name in ("radii", "energies", "forces"):
            values = tuple(getattr(self, name))
            if not all(isfinite(value) for value in values):
                raise ValueError(f"tabulated {name} must be finite")
            object.__setattr__(self, name, tuple(map(float, values)))
        if len(self.radii) < 2 or not len(self.radii) == len(self.energies) == len(self.forces):
            raise ValueError("supply at least two radii and one energy and radial force per radius")
        squared = tuple(r*r for r in self.radii)
        if (self.radii[0] <= 0 or squared[0] == 0 or not isfinite(squared[-1]) or
                any(a >= b for a, b in zip(self.radii, self.radii[1:])) or
                any(a >= b for a, b in zip(squared, squared[1:]))):
            raise ValueError("table radii must be positive and increase in squared distance")
        scales = tuple(f/r for f, r in zip(self.forces, self.radii))
        if not all(map(isfinite, scales)):
            raise ValueError("tabulated force divided by radius exceeds the finite range")
        object.__setattr__(self, "_squared", squared)
        object.__setattr__(self, "_scales", scales)
        if self.search not in ("auto", "all", "cell"):
            raise ValueError("neighbor search must be auto, all, or cell")
        if self.skin != 0:
            object.__setattr__(self, "_neighbors", VerletList(self.cutoff, self.skin, self.search))

    @property
    def cutoff(self):
        return self.radii[-1]

    def _evaluate(self, state, tally):
        def interaction(i, j, squared, delta):
            i = bisect_right(self._squared, squared) - 1
            if i < 0:
                raise ValueError("particle separation is below the first tabulated radius")
            if self.interpolation == "hermite":
                radius = sqrt(squared)
                energy, force = _hermite(radius, self.radii[i], self.radii[i+1],
                                         self.energies[i], self.energies[i+1],
                                         self.forces[i], self.forces[i+1])
                return energy, force/radius, delta
            t = (squared - self._squared[i]) / (self._squared[i+1] - self._squared[i])
            energy = (1-t) * self.energies[i] + t * self.energies[i+1]
            scale = (1-t) * self._scales[i] + t * self._scales[i+1]
            return energy, scale, delta

        pairs = (self._neighbors.pairs(state) if self._neighbors is not None else
                 neighbor_pairs(state, self.cutoff, self.search))
        return _pair_sum(state, pairs, interaction, tally, self.special_bonds)


@dataclass(frozen=True)
class HarmonicBonds(_VirialPotential):
    """Each pair uses stable particle IDs and the minimum-image distance."""

    bonds: tuple[tuple[int, int], ...]
    stiffness: float
    length: float

    def __post_init__(self):
        if not all(not isinstance(x,bool) and isfinite(x) and x >= 0 for x in (self.stiffness, self.length)):
            raise ValueError("bond stiffness and length must be nonnegative and finite")
        bonds = tuple(tuple(sorted(pair)) for pair in self.bonds)
        if len(set(bonds)) != len(bonds) or any(len(b) != 2 or b[0] == b[1] for b in bonds):
            raise ValueError("expected unique bonds between distinct particles")
        object.__setattr__(self, "bonds", bonds)

    def _evaluate(self, state, tally):
        indices = {pid: i for i, pid in enumerate(state.ids)}
        def pairs():
            for a, b in self.bonds:
                i, j = indices[a], indices[b]
                delta = state.displacement(i, j)
                yield i, j, delta, sum(d*d for d in delta)

        def interaction(i, j, squared, delta):
            if self.stiffness == 0. or self.length == 0.:
                return .5*self.stiffness*squared,-self.stiffness,delta
            r = sqrt(squared)
            extension = r - self.length
            return 0.5*self.stiffness*extension**2, -self.stiffness*extension/r, delta

        return _pair_sum(state, pairs(), interaction, tally,allow_overlap=self.length == 0. or self.stiffness == 0.)


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _torsion(left, axis, right, terms, *, atan=atan2, cosine=cos, sine=sin, any_true=bool, law=None):
    """One torsion or a batch. Each vector holds three scalar or array components."""
    zero = 0. * axis[0]
    if law is None and all(n == 0 or amplitude == 0 for amplitude, n, phase in terms):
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
    if law is not None:
        energy, torque = law(phi)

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
class FourierDihedrals(_VirialPotential):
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

    def _evaluate(self, state, tally):
        indices = {pid: row for row, pid in enumerate(state.ids)}
        forces = [[0., 0., 0.] for _ in state.ids]
        energy = 0.
        for group in self.dihedrals:
            try:
                i, j, k, l = (indices[pid] for pid in group)
            except KeyError as exc:
                raise ValueError(f"unknown dihedral particle ID {exc.args[0]}") from exc
            left = state.displacement(i, j)
            axis_k = state.displacement(k, j)
            right = state.displacement(l, k)
            term, additions = _torsion(left, axis_k, right, self.terms)
            if tally is not None:
                _add_outer(tally, left, additions[0])
                _add_outer(tally, axis_k, additions[2])
                _add_outer(tally, tuple(x+y for x, y in zip(axis_k, right)), additions[3])
            energy += term
            for row, addition in zip((i, j, k, l), additions):
                for axis in range(3):
                    forces[row][axis] += addition[axis]
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class HarmonicAngles(_VirialPotential):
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

    def _evaluate(self, state, tally):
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
            force_i = tuple(torque * d / ra for d in tangent_i)
            force_k = tuple(torque * d / rb for d in tangent_k)
            if tally is not None:
                _add_outer(tally, a, force_i)
                _add_outer(tally, b, force_k)
            for axis, (fi, fk) in enumerate(zip(force_i, force_k)):
                forces[i][axis] += fi
                forces[k][axis] += fk
                forces[j][axis] -= fi + fk
        return Evaluation(energy, tuple(map(tuple, forces)))
