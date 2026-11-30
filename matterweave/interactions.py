"""Native radial interactions and heterogeneous molecular topology."""

from dataclasses import dataclass
from math import cos, exp, isfinite, log1p, pi, sin, sqrt
from numbers import Integral, Real

from .core import Evaluation, evaluate, particle_type
from .neighbors import neighbor_pairs
from .potentials import FourierDihedrals, HarmonicAngles, HarmonicBonds, _VirialPotential, _torsion
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


def _number(value, name, *, positive=False, nonnegative=False):
    try:finite=not isinstance(value,bool) and isinstance(value,Real) and isfinite(value)
    except (OverflowError,ValueError,TypeError):finite=False
    if (not finite or (positive and value <= 0) or (nonnegative and value < 0)):
        raise ValueError(f'{name} must be finite' + (' and positive' if positive else
                         ' and nonnegative' if nonnegative else ''))


class _RadialPair(_VirialPotential):
    def _cutoff_values(self):
        return self.radial(self.cutoff)

    def _particle_radial(self,state,i,j,r):
        return self.radial(r)

    def _particle_cutoff(self,state,i,j):
        return self._cutoff_values()

    def _validate(self):
        _number(self.cutoff, 'cutoff', positive=True)
        if self.cutoff_mode not in ('none', 'energy_shift', 'force_shift'):
            raise ValueError('cutoff_mode must be none, energy_shift, or force_shift')
        if self.search not in ('auto', 'all', 'cell'):
            raise ValueError('search must be auto, all, or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds, SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')

    def _evaluate(self, state, tally):
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
        dynamic=getattr(self,'variable_inputs',False)
        edge, edge_force = self._cutoff_values() if self.cutoff_mode!='none' and not dynamic else (0.,0.)
        for i, j, delta, squared in neighbor_pairs(state, self.cutoff, self.search):
            weight = _pair_weight(state,special,i,j,delta,coul=getattr(self,'coulomb_weights',False))
            if weight == 0:
                continue
            radius = sqrt(squared)
            value, radial = self._particle_radial(state,i,j,radius)
            if dynamic and self.cutoff_mode!='none':edge,edge_force=self._particle_cutoff(state,i,j)
            if self.cutoff_mode != 'none':
                value -= edge
            if self.cutoff_mode == 'force_shift':
                value += (radius-self.cutoff)*edge_force
                radial -= edge_force
            if radius == 0 and radial != 0:
                raise ValueError('radial force is undefined at overlapping particles')
            addition = tuple(weight*radial*d/radius if radius else 0. for d in delta)
            energy += weight*value
            if i != j:
                for axis in range(3):
                    forces[i][axis] += addition[axis]
                    forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally, delta, addition)
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class Morse(_RadialPair):
    depth: float = 1.
    alpha: float = 2.
    length: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: SpecialBonds | None = None

    def __post_init__(self):
        self._validate()
        for name in ('depth', 'alpha', 'length'):
            _number(getattr(self, name), name, positive=True)

    def radial(self, r):
        t = exp(-self.alpha*(r-self.length))
        return self.depth*(t*t-2*t), 2*self.depth*self.alpha*t*(t-1)


@dataclass(frozen=True)
class Buckingham(_RadialPair):
    amplitude: float = 100.
    rho: float = .3
    dispersion: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: SpecialBonds | None = None

    def __post_init__(self):
        self._validate()
        _number(self.amplitude, 'amplitude', nonnegative=True)
        _number(self.rho, 'rho', positive=True)
        _number(self.dispersion, 'dispersion', nonnegative=True)

    def radial(self, r):
        if r == 0:
            raise ValueError('Buckingham interaction is undefined at zero separation')
        repulsion = self.amplitude*exp(-r/self.rho)
        attraction = self.dispersion/r**6
        return repulsion-attraction, repulsion/self.rho-6*attraction/r


@dataclass(frozen=True)
class Yukawa(_RadialPair):
    amplitude: float = 1.
    kappa: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: SpecialBonds | None = None

    def __post_init__(self):
        self._validate()
        _number(self.amplitude, 'amplitude')
        _number(self.kappa, 'kappa', nonnegative=True)

    def radial(self, r):
        if r == 0:
            raise ValueError('Yukawa interaction is undefined at zero separation')
        value = self.amplitude*exp(-self.kappa*r)/r
        return value, value*(self.kappa+1/r)


@dataclass(frozen=True)
class SoftPair(_RadialPair):
    amplitude: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: SpecialBonds | None = None

    def __post_init__(self):
        self._validate()
        _number(self.amplitude, 'amplitude', nonnegative=True)

    def radial(self, r):
        if r == self.cutoff:
            return 0.,0.
        return self.amplitude*(1+cos(pi*r/self.cutoff)), self.amplitude*pi/self.cutoff*sin(pi*r/self.cutoff)


@dataclass(frozen=True)
class FENEBonds(_VirialPotential):
    bonds: tuple
    stiffness: float = 30.
    maximum: float = 1.5
    epsilon: float = 1.
    sigma: float = 1.

    def __post_init__(self):
        # Reuse topology validation, including distinct IDs and duplicate edges.
        edges = HarmonicBonds(self.bonds, 1., 1.).bonds
        object.__setattr__(self, 'bonds', edges)
        for name in ('stiffness', 'maximum', 'sigma'):
            _number(getattr(self, name), name, positive=True)
        _number(self.epsilon, 'epsilon', nonnegative=True)

    def _evaluate(self, state, tally):
        index = {pid: i for i, pid in enumerate(state.ids)}
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        for a, b in self.bonds:
            if a not in index or b not in index:
                raise ValueError('unknown FENE bond particle ID')
            i, j = index[a], index[b]
            delta = state.displacement(i, j)
            squared = sum(d*d for d in delta)
            ratio = squared/self.maximum**2
            if ratio >= 1:
                raise ValueError('FENE bond reached its maximum extension')
            if squared == 0 and self.epsilon:
                raise ValueError('FENE repulsive cores overlap')
            energy -= .5*self.stiffness*self.maximum**2*log1p(-ratio)
            scale = -self.stiffness/(1-ratio)
            if self.epsilon and squared < 2**(1/3)*self.sigma**2:
                r6 = (self.sigma**2/squared)**3
                energy += 4*self.epsilon*r6*(r6-1)+self.epsilon
                scale += 24*self.epsilon*r6*(2*r6-1)/squared
            addition = tuple(scale*d for d in delta)
            for axis in range(3):
                forces[i][axis] += addition[axis]
                forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally, delta, addition)
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class MorseBonds(_VirialPotential):
    bonds: tuple
    depth: float = 1.
    alpha: float = 2.
    length: float = 1.

    def __post_init__(self):
        object.__setattr__(self, 'bonds', HarmonicBonds(self.bonds, 1., 1.).bonds)
        for name in ('depth', 'alpha', 'length'):
            _number(getattr(self, name), name, positive=True)

    def _evaluate(self, state, tally):
        index = {pid: i for i, pid in enumerate(state.ids)}
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        for a, b in self.bonds:
            if a not in index or b not in index:
                raise ValueError('unknown Morse bond particle ID')
            i, j = index[a], index[b]
            delta = state.displacement(i, j)
            r = sqrt(sum(d*d for d in delta))
            if r == 0:
                raise ValueError('bonded particles overlap')
            t = exp(-self.alpha*(r-self.length))
            energy += self.depth*(1-t)**2
            addition = tuple(2*self.depth*self.alpha*t*(t-1)*d/r for d in delta)
            for axis in range(3):
                forces[i][axis] += addition[axis]
                forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally, delta, addition)
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class CosineAngles(_VirialPotential):
    angles: tuple
    stiffness: float = 1.

    def __post_init__(self):
        object.__setattr__(self, 'angles', HarmonicAngles(self.angles, 1., pi).angles)
        _number(self.stiffness, 'stiffness', nonnegative=True)

    def _evaluate(self, state, tally):
        index = {pid: i for i, pid in enumerate(state.ids)}
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        for group in self.angles:
            if any(pid not in index for pid in group):
                raise ValueError('unknown cosine angle particle ID')
            i, j, k = (index[pid] for pid in group)
            a, b = state.displacement(i, j), state.displacement(k, j)
            ra, rb = sqrt(sum(d*d for d in a)), sqrt(sum(d*d for d in b))
            if ra == 0 or rb == 0:
                raise ValueError('angle has a zero-length arm')
            aunit, bunit = tuple(d/ra for d in a), tuple(d/rb for d in b)
            cosine = max(-1., min(1., sum(u*v for u,v in zip(aunit,bunit))))
            energy += self.stiffness*(1+cosine)
            fi = tuple(-self.stiffness*(v-cosine*u)/ra for u,v in zip(aunit,bunit))
            fk = tuple(-self.stiffness*(u-cosine*v)/rb for u,v in zip(aunit,bunit))
            for axis in range(3):
                forces[i][axis] += fi[axis]
                forces[k][axis] += fk[axis]
                forces[j][axis] -= fi[axis]+fk[axis]
            if tally is not None:
                _add_outer(tally, a, fi)
                _add_outer(tally, b, fk)
        return Evaluation(energy, tuple(map(tuple, forces)))


@dataclass(frozen=True)
class OPLSDihedrals(_VirialPotential):
    dihedrals: tuple
    coefficients: tuple

    def __post_init__(self):
        coefficients = tuple(self.coefficients)
        if len(coefficients) != 4:
            raise ValueError('OPLS dihedrals require four coefficients')
        for value in coefficients:
            _number(value, 'OPLS coefficient')
        terms = tuple((.5*value, n, 0. if n % 2 else pi) for n,value in enumerate(coefficients,1))
        term = FourierDihedrals(self.dihedrals, terms)
        object.__setattr__(self, 'dihedrals', term.dihedrals)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, '_term', term)

    def _evaluate(self, state, tally):
        return self._term._evaluate(state, tally)


@dataclass(frozen=True)
class HarmonicImpropers(_VirialPotential):
    """Unsigned plane angle chi in [0,pi], energy stiffness*(chi-chi0)^2/2."""
    impropers: tuple
    stiffness: float = 1.
    chi0: float = 0.

    def __post_init__(self):
        term = FourierDihedrals(self.impropers, ((1.,1,0.),))
        object.__setattr__(self, 'impropers', term.dihedrals)
        _number(self.stiffness, 'stiffness', positive=True)
        _number(self.chi0, 'chi0', nonnegative=True)
        if self.chi0 > pi:
            raise ValueError('chi0 must be between zero and pi')

    def _evaluate(self, state, tally):
        index = {pid: i for i,pid in enumerate(state.ids)}
        forces, energy = [[0.,0.,0.] for _ in state.ids], 0.
        def law(phi):
            deviation = abs(phi)-self.chi0
            if abs(sin(phi)) < 1e-14 and abs(deviation) > 1e-14:
                raise ValueError('improper force is undefined at a plane-angle cusp away from equilibrium')
            return .5*self.stiffness*deviation**2, -self.stiffness*deviation*(1 if phi >= 0 else -1)
        for group in self.impropers:
            if any(pid not in index for pid in group):
                raise ValueError('unknown improper particle ID')
            i,j,k,l = (index[pid] for pid in group)
            left, axis, right = state.displacement(i,j), state.displacement(k,j), state.displacement(l,k)
            value, additions = _torsion(left, axis, right, (), law=law)
            energy += value
            for row, addition in zip((i,j,k,l), additions):
                for a in range(3):
                    forces[row][a] += addition[a]
            if tally is not None:
                _add_outer(tally, left, additions[0])
                _add_outer(tally, axis, additions[2])
                _add_outer(tally, tuple(a+b for a,b in zip(axis,right)), additions[3])
        return Evaluation(energy, tuple(map(tuple, forces)))


def _typed_terms(topology, coefficients, arity, constructor):
    params = {}
    def finite_values(values):
        for value in values:
            if isinstance(value,(tuple,list)):
                finite_values(value)
            else:
                _number(value,'bonded coefficient')
    for row in coefficients:
        if not row:
            raise ValueError('bonded coefficient rows require a type and parameters')
        label = particle_type(row[0])
        if label in params:
            raise ValueError('duplicate bonded type coefficients')
        params[label] = tuple(row[1:])
        finite_values(params[label])
    groups = {}
    canonical = set()
    normalized = []
    for row in topology:
        if len(row) != arity+1:
            raise ValueError(f'topology rows require {arity} particle IDs followed by a type')
        label = particle_type(row[-1])
        if label not in params:
            raise ValueError(f'missing coefficients for bonded type {label}')
        group = tuple(row[:-1])
        if any(isinstance(i,bool) or not isinstance(i,Integral) for i in group):
            raise ValueError('bonded particle IDs must be integers')
        group = tuple(map(int,group))
        key = min(group, group[::-1])
        if key in canonical:
            raise ValueError('duplicate bonded topology')
        canonical.add(key)
        groups.setdefault(label, []).append(group)
        normalized.append((*group, label))
    # Constructor validation also checks coefficient count, units and topology.
    try:
        terms = tuple(constructor(groups.get(label, ()), *values) for label, values in params.items())
    except (TypeError,ValueError) as exc:
        raise ValueError(f'invalid bonded coefficients: {exc}') from exc
    return tuple(normalized), tuple((label, *values) for label, values in params.items()), terms


class _BondedState:
    # Only the outer force sum owns and validates contact memory. Pure
    # bonded children see the same coordinates, radii and integration phase.
    contact_history=()

    def __init__(self,state):self._original=state
    def __getattr__(self,name):return getattr(self._original,name)


def _bonded_evaluate(state,terms,*,virial=False):
    if state.contact_history:state=_BondedState(state)
    return evaluate(state,terms,virial=virial)


class _Typed(_VirialPotential):
    def _evaluate(self, state, tally):
        result = _bonded_evaluate(state, self._terms, virial=tally is not None)
        if tally is not None:
            for i, value in enumerate(result.virial):
                tally[i] += value
        return result


@dataclass(frozen=True)
class TypedBonds(_Typed):
    """Rows (i,j,type), coefficients (type,stiffness,length); energy K*dr^2/2."""
    bonds: tuple
    coefficients: tuple

    def __post_init__(self):
        topology, coefficients, terms = _typed_terms(self.bonds, self.coefficients, 2, HarmonicBonds)
        object.__setattr__(self, 'bonds', topology)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, '_terms', terms)


@dataclass(frozen=True)
class TypedAngles(_Typed):
    """Rows (i,j,k,type), coefficients (type,stiffness,theta0 in radians)."""
    angles: tuple
    coefficients: tuple

    def __post_init__(self):
        topology, coefficients, terms = _typed_terms(self.angles, self.coefficients, 3, HarmonicAngles)
        object.__setattr__(self, 'angles', topology)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, '_terms', terms)


@dataclass(frozen=True)
class TypedDihedrals(_Typed):
    """Rows (i,j,k,l,type), coefficients (type,Fourier terms)."""
    dihedrals: tuple
    coefficients: tuple

    def __post_init__(self):
        topology, coefficients, terms = _typed_terms(self.dihedrals, self.coefficients, 4, FourierDihedrals)
        object.__setattr__(self, 'dihedrals', topology)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, '_terms', terms)
