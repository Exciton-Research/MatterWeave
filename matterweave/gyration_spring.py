"""Conservative restraint on the unwrapped mass radius of a particle group."""

from dataclasses import dataclass
from itertools import islice
from math import frexp,fsum,isfinite,ldexp,sqrt
from numbers import Integral

from .core import Evaluation
from .interactions import _number
from .mass_means import mass_mean,_ratio
from .mass_rotation import _product,_sum
from .potentials import _VirialPotential
from .structure import _positive_integer


def _particles(values,limit):
    if values is None:return None
    try:rows=tuple(islice(iter(values),limit+1))
    except TypeError as exc:raise ValueError('gyration spring particles require particle IDs') from exc
    if len(rows)>limit:raise ValueError('gyration spring group exceeds max_atoms')
    if any(isinstance(v,bool) or not isinstance(v,Integral) for v in rows) or len(set(rows))!=len(rows):raise ValueError('gyration spring requires distinct integer particle IDs')
    return tuple(sorted(map(int,rows)))


def _geometry(state,indices):
    if not indices:return (),(),(),0.
    masses=tuple(state.masses[i] for i in indices);anchor=state.positions[max(indices,key=lambda i:(state.masses[i],-state.ids[i]))];offsets=tuple(tuple(x-a for x,a in zip(state.positions[i],anchor)) for i in indices)
    if not all(isfinite(v) for row in offsets for v in row):offsets=tuple(state.positions[i] for i in indices)
    center=mass_mean(offsets,masses);relative=tuple(tuple(_sum((v,-c)) for v,c in zip(row,center)) for row in offsets);scale=max(masses)
    try:total=fsum(masses)
    except OverflowError:total=None
    denominator=(total,) if total is not None and isfinite(total) else (scale,fsum(m/scale for m in masses))
    # Sum factored dimensional squares before taking their square root.
    # Neither m/M nor r*r need be representable separately.
    terms=[]
    for mass,row in zip(masses,relative):
        mm,me=frexp(mass)
        for value in row:
            if not value:continue
            rm,re=frexp(value);mantissa=mm*rm*rm;exponent=me+2*re
            for divisor in denominator:
                dm,de=frexp(divisor);mantissa/=dm;exponent-=de
            mantissa,power=frexp(mantissa);terms.append((mantissa,exponent+power))
    if not terms:return masses,relative,denominator,0.
    exponent=max(e for m,e in terms);mantissa,power=frexp(fsum(ldexp(m,e-exponent) for m,e in terms));half,odd=divmod(exponent+power,2)
    try:radius=ldexp(sqrt(mantissa*(2. if odd else 1.)),half)
    except OverflowError as exc:raise ValueError('gyration spring radius is not representable') from exc
    if not isfinite(radius):raise ValueError('gyration spring radius is not finite')
    return masses,relative,denominator,radius


@dataclass(frozen=True)
class GyrationSpring(_VirialPotential):
    """U=K*(Rg-target_radius)**2, using only primary particle centers.

    particles=None follows all current owners; from_state captures a fixed
    set of IDs and the current radius. Signed finite K and targets follow
    source spring/rg. Coincident centers have the source zero-force
    convention. Empty groups have zero energy. Default virial is excluded;
    virial_mode='position' includes symmetric affine position work.
    """
    stiffness: float
    target_radius: float
    particles: tuple = None
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        _number(self.stiffness,'gyration spring stiffness');_number(self.target_radius,'gyration spring target radius');limit=_positive_integer(self.max_atoms,'max_atoms')
        if self.virial_mode not in ('none','position'):raise ValueError('gyration spring virial_mode must be none or position')
        object.__setattr__(self,'stiffness',float(self.stiffness));object.__setattr__(self,'target_radius',float(self.target_radius));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _indices(self,state):
        if self.particles is None:indices=tuple(range(len(state.ids)))
        else:
            lookup={pid:i for i,pid in enumerate(state.ids)}
            if any(pid not in lookup for pid in self.particles):raise ValueError('gyration spring group contains missing particle IDs')
            indices=tuple(lookup[pid] for pid in self.particles)
        if len(indices)>self.max_atoms:raise ValueError('gyration spring group exceeds max_atoms')
        return tuple(sorted(indices,key=lambda i:state.ids[i]))

    @classmethod
    def from_state(cls,state,*,stiffness,particles=None,virial_mode='none',max_atoms=1000000):
        model=cls(stiffness,0.,particles,virial_mode,max_atoms);indices=model._indices(state)
        return cls(stiffness,_geometry(state,indices)[3],tuple(state.ids[i] for i in indices),virial_mode,max_atoms)

    def radius(self,state):return _geometry(state,self._indices(state))[3]

    def _evaluate(self,state,tally):
        indices=self._indices(state);forces=[(0.,)*3]*len(state.ids)
        if not indices or not self.stiffness:return Evaluation(0.,tuple(forces))
        masses,relative,denominator,radius=_geometry(state,indices);delta=_sum((radius,-self.target_radius));energy=_product(self.stiffness,delta,delta)
        if radius:
            divisors=(*denominator,radius)
            for i,mass,row in zip(indices,masses,relative):forces[i]=tuple(_ratio((-2.,self.stiffness,delta,mass,value),divisors) for value in row)
            if tally is not None and self.virial_mode=='position':
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):tally[k]+=_sum(_ratio((-2.,self.stiffness,delta,mass,row[a],row[b]),divisors) for mass,row in zip(masses,relative))
        return Evaluation(energy,tuple(forces))
