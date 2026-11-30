"""Conservative umbrella restraint on a collective Fourier density amplitude."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import cos,floor,fsum,hypot,sin,sqrt
from numbers import Integral
from typing import NamedTuple

from .core import Cell,Evaluation
from .interactions import _number
from .potentials import _VirialPotential
from .region_geometry import _vector
from .structure import _positive_integer


class DensityMode(NamedTuple):
    real: float
    imaginary: float
    amplitude: float
    count: int


def _finite(value,name):
    try:return float(value)
    except OverflowError as exc:raise ValueError(name+' exceeds the finite range') from exc


@dataclass(frozen=True)
class DensityModeBias(_VirialPotential):
    """U=K/2*(abs(sum(exp(-i*k.r))/sqrt(N))-target)**2.

    The Cartesian wavevector stays fixed when the cell changes. Default
    wrapped positions and omitted virial match the source fix rhok.
    """
    wavevector: tuple
    stiffness: float
    target: float
    particles: tuple = None
    coordinates: str = 'wrapped'
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        object.__setattr__(self,'wavevector',_vector(self.wavevector,'density wavevector'))
        for name in ('stiffness','target'):
            _number(getattr(self,name),'density bias '+name);object.__setattr__(self,name,float(getattr(self,name)))
        limit=_positive_integer(self.max_atoms,'max_atoms');object.__setattr__(self,'max_atoms',limit)
        if self.coordinates not in ('wrapped','unwrapped'):raise ValueError('density coordinates must be wrapped or unwrapped')
        if self.virial_mode not in ('none','position'):raise ValueError('density virial_mode must be none or position')
        if self.particles is not None:
            try:ids=tuple(islice(iter(self.particles),limit+1))
            except TypeError as exc:raise ValueError('density particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('density particles need distinct integer IDs within max_atoms')
            object.__setattr__(self,'particles',tuple(sorted(map(int,ids))))

    @classmethod
    def from_cell(cls,cell,modes,*,stiffness,target,**options):
        if not isinstance(cell,Cell):raise ValueError('density modes require a Cell')
        modes=tuple(modes)
        if len(modes)!=3 or any(isinstance(n,bool) or not isinstance(n,Integral) for n in modes):raise ValueError('density modes require three integer reciprocal indices')
        return cls(cell.reciprocal(tuple(map(int,modes))),stiffness,target,**options)

    def _geometry(self,state):
        lookup={pid:i for i,pid in enumerate(state.ids)};ids=tuple(sorted(state.ids)) if self.particles is None else self.particles
        if len(ids)>self.max_atoms:raise ValueError('density group exceeds max_atoms')
        if any(pid not in lookup for pid in ids):raise ValueError('density group contains missing particle IDs')
        indices=tuple(lookup[pid] for pid in ids);points=[];phasors=[]
        for i in indices:
            point=tuple(map(float,state.positions[i]))
            if self.coordinates=='wrapped' and state.cell is not None and any(state.cell.periodic):
                fractional=state.cell.fractional(point);images=tuple(floor(x) if periodic else 0 for x,periodic in zip(fractional,state.cell.periodic))
                if any(images):point=state.cell.cartesian(tuple(x-image for x,image in zip(fractional,images)))
            angle=_finite(sum((Fraction(k)*Fraction(x) for k,x in zip(self.wavevector,point)),Fraction(0)),'density phase');points.append(point);phasors.append((cos(angle),sin(angle)))
        n=len(indices)
        if not n:return indices,tuple(points),tuple(phasors),DensityMode(0.,0.,0.,0)
        root=sqrt(n);real=fsum(c for c,s in phasors)/root;imaginary=-fsum(s for c,s in phasors)/root;amplitude=(1. if n==1 else sqrt(n) if not any(self.wavevector) else hypot(real,imaginary))
        return indices,tuple(points),tuple(phasors),DensityMode(real,imaginary,amplitude,n)

    def mode(self,state):
        from .induced_dipoles import _state
        return self._geometry(_state(state))[3]

    def _evaluate(self,state,tally):
        indices,points,phasors,mode=self._geometry(state);forces=[(0.,)*3]*len(state.ids)
        if not indices or not self.stiffness:return Evaluation(0.,tuple(forces))
        delta=Fraction(mode.amplitude)-Fraction(self.target);energy=_finite(Fraction(.5)*Fraction(self.stiffness)*delta*delta,'density bias energy')
        if not mode.amplitude:
            if self.target:raise ValueError('nonzero density target has an undefined force at zero mode amplitude')
        else:
            scale=Fraction(self.stiffness)*delta/(Fraction(mode.amplitude)*Fraction(sqrt(mode.count)))
            for i,(c,s) in zip(indices,phasors):
                radial=scale*(Fraction(mode.real)*Fraction(s)+Fraction(mode.imaginary)*Fraction(c));forces[i]=tuple(_finite(radial*Fraction(k),'density bias force') for k in self.wavevector)
        lower=None
        if tally is not None and self.virial_mode=='position':
            components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=tuple(_finite(sum((Fraction(point[a])*Fraction(forces[i][b]) for i,point in zip(indices,points)),Fraction(0)),'density position virial') for a,b in components)
            for k,value in enumerate(moments[:6]):tally[k]+=value
            lower=moments[6:]
        return Evaluation(energy,tuple(forces),virial_lower=lower)
