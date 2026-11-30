"""Lennard-Jones cores with a cubic Hermite radial-force continuation."""

from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from math import exp, expm1, isfinite, log, log1p

from .core import particle_type
from .interactions import _number, _RadialPair
from .potentials import _VirialPotential, _geometric_mean, _mix_distance


@dataclass(frozen=True)
class SmoothLennardJones(_RadialPair):
    """LJ below inner; force and its derivative vanish at cutoff.

    Shifted forms integrate the force from the cutoff directly, retaining
    very small tail energies. Equal inner/outer cutoffs give ordinary LJ.
    """
    epsilon: float = 1.
    sigma: float = 1.
    inner: float = 1.8
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        _number(self.epsilon, 'smooth LJ well depth', nonnegative=True)
        _number(self.sigma, 'smooth LJ sigma', positive=True)
        _number(self.inner, 'smooth LJ inner cutoff', positive=True)
        if self.inner > self.cutoff:
            raise ValueError('smooth LJ inner cutoff must not exceed its outer cutoff')
        width = self.cutoff-self.inner
        energy, force, slope = self._core(self.inner, with_slope=bool(width))
        integral = width*(force/2+width*slope/12)
        edge = energy-integral
        if not all(map(isfinite, (energy, force, slope, integral, edge))):
            raise ValueError('smooth LJ switching coefficients exceed the finite range')
        object.__setattr__(self, '_join', (energy, force, slope, integral, edge))

    def _core(self, r, *, with_slope=False):
        if not self.epsilon:
            return 0., 0., 0.
        if not r:
            raise ValueError('smooth LJ particles overlap')
        try:
            sixth = (self.sigma/r)**6
            energy = 4*self.epsilon*sixth*(sixth-1.)
            force = 24*self.epsilon*sixth*(2*sixth-1.)/r
            slope = 24*self.epsilon*sixth*(7.-26*sixth)/r/r if with_slope else 0.
        except OverflowError as exc:
            raise ValueError('smooth LJ energy or force exceeds the finite range') from exc
        if not all(map(isfinite, (energy, force, slope))):
            raise ValueError('smooth LJ energy or force exceeds the finite range')
        return energy, force, slope

    def _cutoff_values(self):
        # Shifted smooth energies already use the cutoff as their zero.
        if self.inner == self.cutoff:
            return self._join[:2]
        return (self._join[4], 0.) if self.cutoff_mode == 'none' else (0., 0.)

    def radial(self, r):
        if r < 0:
            raise ValueError('smooth LJ distance must be nonnegative')
        if not self.epsilon:
            return 0., 0.
        if self.inner == self.cutoff:
            return self._core(r)[:2]
        if r >= self.cutoff:
            return self._cutoff_values()
        if not r:
            raise ValueError('smooth LJ particles overlap')
        energy0, force0, slope0, integral, edge = self._join
        width = self.cutoff-self.inner
        try:
            if r < self.inner:
                energy, force, _ = self._core(r)
                if self.cutoff_mode != 'none' and r >= self.inner/2:
                    sixth = (self.sigma/self.inner)**6
                    x = log1p((self.inner-r)/r)
                    # Difference of LJ values without subtracting nearby cores.
                    energy = 4*self.epsilon*sixth*(sixth*expm1(12*x)-expm1(6*x))+integral
                elif self.cutoff_mode != 'none':
                    energy -= edge
            elif r-self.inner <= width/2:
                x = (r-self.inner)/width
                force = force0*(1-x*x*(3-2*x))+width*slope0*x*(1-x)**2
                work = width*x*(force0*(1-x*x*(1-x/2))+
                    width*slope0*x*(.5-x*(2/3-x/4)))
                energy = (energy0 if self.cutoff_mode == 'none' else integral)-work
            else:
                q = self.cutoff-r
                t = q/width
                a, b = 3*force0+width*slope0, 2*force0+width*slope0
                force = t*t*(a-b*t)
                energy = q*t*t*(a/3-b*t/4)
                if self.cutoff_mode == 'none':
                    energy += edge
        except OverflowError as exc:
            raise ValueError('smooth LJ energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(force):
            raise ValueError('smooth LJ energy or force exceeds the finite range')
        return energy, force


@dataclass(frozen=True)
class SmoothLennardJonesMixture(_VirialPotential):
    """Rows (type1,type2,epsilon,sigma,inner,cutoff), with source mixing."""
    coefficients: tuple
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        if self.mix not in ('geometric', 'arithmetic', 'sixthpower'):
            raise ValueError('smooth LJ mixing must be geometric, arithmetic or sixthpower')
        explicit = {}
        for row in self.coefficients:
            if len(row) != 6:
                raise ValueError('smooth LJ rows require two types, epsilon, sigma, inner and outer cutoff')
            key = tuple(sorted(map(particle_type, row[:2])))
            if key in explicit:
                raise ValueError('duplicate smooth LJ type pair')
            explicit[key] = SmoothLennardJones(*row[2:], cutoff_mode=self.cutoff_mode)
        labels = sorted({i for key in explicit for i in key})
        if not labels or any((i, i) not in explicit for i in labels):
            raise ValueError('each smooth LJ type requires like-pair coefficients')
        pairs = []
        for a, b in combinations_with_replacement(labels, 2):
            child = explicit.get((a, b))
            if child is None:
                first, second = explicit[a, a], explicit[b, b]
                epsilon = _geometric_mean(first.epsilon, second.epsilon)
                if self.mix == 'sixthpower' and epsilon:
                    ratio = min(first.sigma, second.sigma)/max(first.sigma, second.sigma)
                    logarithm = log(min(first.sigma, second.sigma))-log(max(first.sigma, second.sigma))
                    epsilon = exp(.5*log(first.epsilon)+.5*log(second.epsilon)+log(2.)+
                                  3*logarithm-log1p(ratio**6))
                child = SmoothLennardJones(epsilon, *(_mix_distance(getattr(first, name), getattr(second, name), self.mix)
                    for name in ('sigma', 'inner', 'cutoff')), cutoff_mode=self.cutoff_mode)
            pairs.append((a, b, child))
        table = RadialMixture(pairs, search=self.search, special_bonds=self.special_bonds)
        object.__setattr__(self, 'coefficients', tuple((*key, p.epsilon, p.sigma, p.inner, p.cutoff)
                                                      for key, p in sorted(explicit.items())))
        object.__setattr__(self, '_table', table)
        object.__setattr__(self, 'cutoff', table.cutoff)

    def _evaluate(self, state, tally):
        return self._table._evaluate(state, tally)
