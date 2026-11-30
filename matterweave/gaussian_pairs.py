"""Gaussian tether wells and normalized hydration barriers with typed mixing."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import copysign,exp,isfinite,log,log1p,pi,sqrt

from .core import particle_type
from .interactions import _number,_RadialPair
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential,_geometric_mean,_mix_distance


def _signed_exp(value,sign):
    try:result=copysign(exp(value),sign)
    except OverflowError as exc:raise ValueError('Gaussian energy or force exceeds the finite range') from exc
    if not isfinite(result):raise ValueError('Gaussian energy or force exceeds the finite range')
    return result


def _mixed_height(a,b,first_width,second_width,rule):
    if rule!='sixthpower':return _geometric_mean(abs(a),abs(b))
    if not a or not b:return 0.
    ratio=min(first_width,second_width)/max(first_width,second_width)
    # Combine the width ratio and amplitudes in logarithms; a tiny width
    # factor can still leave a representable mixed amplitude.
    logarithm=log(min(first_width,second_width))-log(max(first_width,second_width))
    return _signed_exp(.5*log(abs(a))+.5*log(abs(b))+log(2.)+3*logarithm-log1p(ratio**6),1.)


@dataclass(frozen=True)
class GaussianPair(_RadialPair):
    """E=-amplitude*exp(-decay*r^2), including signed/zero source decay."""
    amplitude: float = 1.
    decay: float = 1.
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.amplitude,'Gaussian amplitude');_number(self.decay,'Gaussian decay')

    def radial(self,r):
        if r<0.:raise ValueError('Gaussian distance must be nonnegative')
        if not self.amplitude:return 0.,0.
        if not self.decay:return -self.amplitude,0.
        value=log(abs(self.amplitude))-self.decay*r*r
        energy=_signed_exp(value,-self.amplitude)
        force=(_signed_exp(value+log(2.)+log(abs(self.decay))+log(r),-self.amplitude*self.decay)
            if r else 0.)
        return energy,force

    def occupancy(self,state):
        """Count neighbor pairs inside the cutoff and the force-maximum radius."""
        if self.decay<0.:return 0
        threshold=.5/self.decay if self.decay else float('inf')
        return sum(squared<threshold for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search))


@dataclass(frozen=True)
class GaussianBarrier(_RadialPair):
    """E=integral/(sqrt(2*pi)*width)*exp(-.5*((r-center)/width)^2)."""
    integral: float = 1.
    center: float = 1.
    width: float = .2
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate();_number(self.integral,'Gaussian integral');_number(self.center,'Gaussian center')
        _number(self.width,'Gaussian width',positive=True)

    def radial(self,r):
        if r<0.:raise ValueError('Gaussian distance must be nonnegative')
        if not self.integral:return 0.,0.
        x=(r-self.center)/self.width
        if not isfinite(x):return 0.,0.
        value=log(abs(self.integral))-log(self.width)-.5*log(2*pi)-.5*x*x
        energy=_signed_exp(value,self.integral)
        force=_signed_exp(value+log(abs(x))-log(self.width),copysign(1.,self.integral)*x) if x else 0.
        return energy,force


@dataclass(frozen=True)
class GaussianMixture(_VirialPotential):
    """Explicit well rows (i,j,A,B,rc) or barrier rows (i,j,H,center,width,rc)."""
    coefficients: tuple
    method: str = 'well'
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        if self.method not in ('well','barrier'):raise ValueError('Gaussian method must be well or barrier')
        if self.mix not in ('geometric','arithmetic','sixthpower'):
            raise ValueError('Gaussian mixing must be geometric, arithmetic or sixthpower')
        cls=GaussianPair if self.method=='well' else GaussianBarrier;explicit={}
        for row in self.coefficients:
            if len(row)!=(5 if self.method=='well' else 6):raise ValueError('invalid Gaussian pair coefficient count')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in explicit:raise ValueError('duplicate Gaussian type pair')
            explicit[key]=cls(*row[2:],cutoff_mode=self.cutoff_mode)
        labels=sorted({i for key in explicit for i in key})
        if not labels or any((i,i) not in explicit for i in labels):raise ValueError('each Gaussian type requires like-pair coefficients')
        pairs=[]
        for a,b in combinations_with_replacement(labels,2):
            child=explicit.get((a,b))
            if child is None:
                first,second=explicit[a,a],explicit[b,b]
                radius=_mix_distance(first.cutoff,second.cutoff,self.mix)
                if self.method=='well':
                    if not first.decay or not second.decay:raise ValueError('zero Gaussian decay requires an explicit cross pair')
                    first_width,second_width=(sqrt(.5)/sqrt(abs(p.decay)) for p in (first,second))
                    width=_mix_distance(first_width,second_width,self.mix)
                    decay=.5/width/width*(1. if first.decay>=0. or second.decay>=0. else -1.)
                    amplitude=_mixed_height(first.amplitude,second.amplitude,first_width,second_width,self.mix)
                    if first.amplitude<0. or second.amplitude<0.:amplitude=-amplitude
                    child=GaussianPair(amplitude,decay,radius,cutoff_mode=self.cutoff_mode)
                else:
                    height=_mixed_height(first.integral,second.integral,first.width,second.width,self.mix)
                    if first.integral<0. and second.integral<0.:height=-height
                    if self.mix=='geometric':
                        if (first.center<0.<second.center) or (second.center<0.<first.center):
                            raise ValueError('opposite-sign Gaussian centers require arithmetic mixing or an explicit pair')
                        center=_geometric_mean(abs(first.center),abs(second.center))
                    elif self.mix=='sixthpower':center=_mix_distance(abs(first.center),abs(second.center),self.mix)
                    else:center=.5*first.center+.5*second.center
                    child=GaussianBarrier(height,center,_mix_distance(first.width,second.width,self.mix),radius,cutoff_mode=self.cutoff_mode)
            pairs.append((a,b,child))
        table=RadialMixture(pairs,search=self.search,special_bonds=self.special_bonds)
        fields=('amplitude','decay','cutoff') if self.method=='well' else ('integral','center','width','cutoff')
        object.__setattr__(self,'coefficients',tuple((*key,*(getattr(p,f) for f in fields)) for key,p in sorted(explicit.items())))
        object.__setattr__(self,'_table',table);object.__setattr__(self,'cutoff',table.cutoff)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)

    def occupancy(self,state):
        if self.method!='well':raise ValueError('occupancy is defined for Gaussian tether wells')
        count=0
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search):
            try:child=self._table._parameters[state.types[i],state.types[j]]
            except KeyError as exc:raise ValueError('Gaussian occupancy requires every evaluated type pair') from exc
            threshold=.5/child.decay if child.decay else float('inf')
            if squared<child.cutoff*child.cutoff and child.decay>=0. and squared<threshold:count+=1
        return count
