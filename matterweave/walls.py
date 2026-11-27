"""Analytic planar confinement with explicit wall and coordinate-work virials."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from math import exp,expm1,floor,fsum,isfinite,log1p,pi,sqrt

from .core import Cell,Evaluation
from .interactions import _number
from .potentials import _VirialPotential
from .pressure import _add_outer


FACES = ('xlo','xhi','ylo','yhi','zlo','zhi')


def _expm1_remainder(x):
    if abs(x) >= .001:
        return expm1(x)-x
    term = x*x/2.
    terms = [term]
    for n in range(3,24):
        term *= x/n
        terms.append(term)
    return fsum(terms)


def _power(coefficient,exponent,offset,r,cutoff,mode):
    if not coefficient:
        return 0.,0.
    if mode == 'none':
        value = coefficient/(r+offset)**exponent
        return value,-exponent*value/(r+offset)
    at_cutoff = coefficient/(cutoff+offset)**exponent
    logarithm = log1p((cutoff-r)/(r+offset))
    if mode == 'energy_shift':
        return at_cutoff*expm1(exponent*logarithm),-exponent*coefficient/(r+offset)**(exponent+1)
    gap = (cutoff-r)/(cutoff+offset)
    if abs(gap) < .001:
        term = exponent*(exponent+1)/2.*gap*gap
        terms = [term]
        for n in range(3,24):
            term *= (exponent+n-1)/n*gap
            terms.append(term)
        energy = at_cutoff*fsum(terms)
    else:
        energy = at_cutoff*(expm1(exponent*logarithm)-exponent*gap)
    return energy,-exponent*at_cutoff/(cutoff+offset)*expm1((exponent+1)*logarithm)


def _colloid(radius,epsilon,sigma,r):
    t = radius/r
    q = t*t
    denominator = 1.-q
    repulsion = epsilon*sigma**6*4./945.*t**3/r**6*(7.+14.*q+3.*q*q)/denominator**7
    derivative = -epsilon*sigma**6*4./315.*t**3/r**7*(21.+63.*q+27.*q*q+q**3)/denominator**8
    if t < .1:
        attraction = fsum(4.*n/(2*n+1)*t**(2*n+1) for n in range(1,20))
    else:
        attraction = 2.*t/denominator+log1p(-t)-log1p(t)
    energy = repulsion-epsilon/6.*attraction
    derivative += 2.*epsilon/3.*t**3/(r*denominator**2)
    return energy,derivative


def _shifted_colloid(radius,epsilon,sigma,r,cutoff,mode):
    if mode == 'none':
        return _colloid(radius,epsilon,sigma,r)
    if abs(cutoff-r) > 1e-5*min(r-radius,cutoff-radius):
        energy,derivative = _colloid(radius,epsilon,sigma,r)
        shift,slope = _colloid(radius,epsilon,sigma,cutoff)
        return ((energy-shift,derivative) if mode == 'energy_shift' else
                (energy-shift-(r-cutoff)*slope,derivative-slope))
    # Rare endpoint evaluations need enough precision to retain the small
    # shifted energy. No finite differences or optional libraries are used.
    with localcontext() as context:
        context.prec = 80
        radius,epsilon,sigma,r,cutoff = map(lambda v:Decimal.from_float(float(v)),(radius,epsilon,sigma,r,cutoff))
        def radial(distance):
            t = radius/distance
            q = t*t
            gap = 1-q
            repulsion = epsilon*sigma**6*Decimal(4)/945*t**3/distance**6*(7+14*q+3*q*q)/gap**7
            gradient = -epsilon*sigma**6*Decimal(4)/315*t**3/distance**7*(21+63*q+27*q*q+q**3)/gap**8
            attraction = (sum((Decimal(4)*n/(2*n+1)*t**(2*n+1) for n in range(1,40)),Decimal(0))
                          if t < Decimal('.1') else 2*t/gap+(1-t).ln()-(1+t).ln())
            return (repulsion-epsilon/6*attraction,
                    gradient+2*epsilon/3*t**3/(distance*gap**2))
        energy,derivative = radial(r)
        shift,slope = radial(cutoff)
        if mode == 'force_shift':
            energy -= (r-cutoff)*slope
            derivative -= slope
        return float(energy-shift),float(derivative)


class _PlanarGeometry(_VirialPotential):
    _needs_radius = False
    _allow_exterior = False

    def _traction_distance(self,distance):
        return distance

    def _validate_geometry(self):
        if self.face not in FACES:
            raise ValueError('wall face must be xlo, xhi, ylo, yhi, zlo or zhi')
        _number(self.position,'wall position')
        object.__setattr__(self,'position',float(self.position))
        if self.virial_mode not in ('wall','position','none'):
            raise ValueError('wall virial_mode must be wall, position or none')
        if self.cutoff_mode not in ('none','energy_shift','force_shift'):
            raise ValueError('wall cutoff_mode must be none, energy_shift or force_shift')
        if type(self.allow_periodic) is not bool:
            raise ValueError('wall allow_periodic must be true or false')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('wall particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    @classmethod
    def at_edge(cls,cell,face,**options):
        if not isinstance(cell,Cell) or face not in FACES:
            raise ValueError('edge walls need a cell and a Cartesian wall face')
        return cls(face=face,position=0. if face.endswith('lo') else float(cell.lengths['xyz'.index(face[0])]),**options)

    def _evaluate(self,state,tally):
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('wall selection contains unknown particle IDs')
        axis = 'xyz'.index(self.face[0])
        normal = 1. if self.face.endswith('lo') else -1.
        if state.cell is not None and state.cell.periodic[axis] and not self.allow_periodic:
            raise ValueError('wall-normal periodicity requires allow_periodic true')
        if self._needs_radius and (state.radii is None or
                any(state.radii[i] <= 0. for i,pid in enumerate(state.ids) if pid in selected)):
            raise ValueError('colloid walls require a positive radius for every selected particle')
        cell = (Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)
                if state.cell is not None else None)
        energies,forces = [],[]
        lower = [0.]*3 if tally is not None and self.virial_mode == 'position' else None
        for i,(pid,x) in enumerate(zip(state.ids,state.positions)):
            force = [0.,0.,0.]
            if pid in selected:
                point = tuple(map(float,x))
                if cell is not None and any(cell.periodic):
                    fractional = cell.fractional(point)
                    images = tuple(floor(a) if periodic else 0 for a,periodic in zip(fractional,cell.periodic))
                    if any(images):
                        point = cell.cartesian(tuple(a-n for a,n in zip(fractional,images)))
                distance = normal*(point[axis]-self.position)
                if distance <= 0. and not self._allow_exterior:
                    raise ValueError('particle is on or behind the wall')
                radius = float(state.radii[i]) if self._needs_radius else None
                energy,radial = self.energy_force(distance,radius=radius)
                energies.append(energy)
                force[axis] = normal*radial
                if tally is not None and self.virial_mode != 'none':
                    branch = point if self.virial_mode == 'position' else tuple(normal*self._traction_distance(distance) if a == axis else 0. for a in range(3))
                    _add_outer(tally,branch,force)
                    if lower is not None:
                        for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                            lower[k] += branch[a]*force[b]
            forces.append(tuple(force))
        try:
            energy = fsum(energies)
        except ArithmeticError as exc:
            raise ValueError('wall energy exceeds the finite range') from exc
        if not isfinite(energy):
            raise ValueError('wall energy exceeds the finite range')
        return Evaluation(energy,tuple(forces),virial_lower=tuple(lower) if lower is not None else None)

    def reaction_force(self,state):
        result = self.evaluate(state)
        return tuple(-fsum(row[a] for row in result.forces) for a in range(3))


@dataclass(frozen=True)
class PlanarWall(_PlanarGeometry):
    """One fixed Cartesian wall, with LJ, harmonic, Morse or colloid energy.

    Position is a laboratory coordinate. Wall traction virial is the
    reference default; position mode supplies full coordinate-work virials.
    """

    face: str = 'zlo'
    position: float = 0.
    method: str = 'lj93'
    epsilon: float = 1.
    sigma: float = 1.
    cutoff: float = 2.5
    alpha: float = 1.
    length: float = 1.
    cutoff_mode: str = 'energy_shift'
    particles: tuple = None
    virial_mode: str = 'wall'
    allow_periodic: bool = False

    def __post_init__(self):
        self._validate_geometry()
        if self.method not in ('lj93','lj126','lj1043','harmonic','morse','colloid'):
            raise ValueError('wall method must be lj93, lj126, lj1043, harmonic, morse or colloid')
        for name in ('position','epsilon','sigma','cutoff','alpha','length'):
            _number(getattr(self,name),name,positive=name == 'cutoff' or
                (name == 'sigma' and self.method in ('lj93','lj126','lj1043','colloid')) or
                (name == 'alpha' and self.method == 'morse'))
            object.__setattr__(self,name,float(getattr(self,name)))
        if any(getattr(self,name) < 0. for name in ('epsilon','sigma','alpha','length')):
            raise ValueError('wall strengths and length parameters must be nonnegative')

    @property
    def _needs_radius(self):
        return self.method == 'colloid'

    def energy_force(self,distance,*,radius=None):
        _number(distance,'distance to wall',positive=True)
        r = float(distance)
        if self.method == 'colloid':
            _number(radius,'colloid radius',positive=True)
            radius = float(radius)
        if r >= self.cutoff:
            return 0.,0.
        if self.method == 'colloid' and r <= radius:
            raise ValueError('colloid surface touches or penetrates the wall')
        if self.epsilon == 0.:
            return 0.,0.
        try:
            if self.method == 'harmonic':
                gap = self.cutoff-r
                energy,derivative = self.epsilon*gap*gap,-2.*self.epsilon*gap
            elif self.method == 'morse':
                actual = exp(-self.alpha*(r-self.length))
                energy = self.epsilon*actual*(actual-2.)
                derivative = 2.*self.epsilon*self.alpha*actual*(1.-actual)
                if self.cutoff_mode != 'none':
                    at_cutoff = exp(-self.alpha*(self.cutoff-self.length))
                    gap = self.alpha*(self.cutoff-r)
                    difference = actual*(-expm1(-gap))
                    energy = self.epsilon*difference*(actual+at_cutoff-2.)
                    if self.cutoff_mode == 'force_shift':
                        if gap < .25:
                            x = expm1(gap)
                            energy = self.epsilon*at_cutoff*(2.*(at_cutoff-1.)*_expm1_remainder(gap)+at_cutoff*x*x)
                        else:
                            energy += 2.*self.epsilon*at_cutoff*(1.-at_cutoff)*gap
                        derivative = 2.*self.epsilon*self.alpha*difference*(1.-actual-at_cutoff)
            elif self.method == 'colloid':
                energy,derivative = _shifted_colloid(radius,self.epsilon,self.sigma,r,self.cutoff,self.cutoff_mode)
            else:
                if self.method == 'lj93':
                    terms = ((2./15.*self.epsilon*self.sigma**9,9,0.),(-self.epsilon*self.sigma**3,3,0.))
                elif self.method == 'lj126':
                    terms = ((4.*self.epsilon*self.sigma**12,12,0.),(-4.*self.epsilon*self.sigma**6,6,0.))
                else:
                    terms = ((2.*pi*2./5.*self.epsilon*self.sigma**10,10,0.),
                        (-2.*pi*self.epsilon*self.sigma**4,4,0.),
                        (-2.*pi*sqrt(2.)/3.*self.epsilon*self.sigma**3,3,.61/sqrt(2.)*self.sigma))
                values = [_power(a,n,b,r,self.cutoff,self.cutoff_mode) for a,n,b in terms]
                energy,derivative = (fsum(row[k] for row in values) for k in range(2))
        except ArithmeticError as exc:
            raise ValueError('wall energy or force exceeds the finite range') from exc
        if not isfinite(energy) or not isfinite(derivative):
            raise ValueError('wall energy or force exceeds the finite range')
        return energy,-derivative
