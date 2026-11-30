"""Fixed-charge finite Slater Coulomb pairs with analytic overlap limits."""

from dataclasses import dataclass
from math import exp,expm1,factorial,fsum,isfinite,log

from .interactions import _number,_RadialPair
from .special_radial import _from_log,_normalize


# G(x)=[1-(1+x)*exp(-2*x)]/x; its linear coefficient vanishes.
_SERIES=tuple((-2.)**k*(1-k)/factorial(k+1) for k in range(2,36))


@dataclass(frozen=True)
class SlaterCoulomb(_RadialPair):
    """qiqj/(dielectric*r)*(1-(1+r/decay_length)*exp(-2*r/decay_length))."""
    decay_length: float = 1.
    cutoff: float = 3.5
    dielectric: float = 1.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True
    coulomb_weights = True
    variable_inputs = True

    def __post_init__(self):
        self._validate();_number(self.decay_length,'Slater decay length',positive=True);_number(self.dielectric,'Slater dielectric',positive=True)
        _normalize(self,('decay_length','cutoff','dielectric'))

    def _kernel(self,r,charge_log=0.,charge_sign=1):
        _number(r,'Slater pair distance',nonnegative=True);r=float(r)
        if not charge_sign:return 0.,0.
        ll=log(self.decay_length);scale=charge_log-log(self.dielectric);x=r/self.decay_length
        if x<.5:
            energy=1.+x*x*fsum(c*x**k for k,c in enumerate(_SERIES))
            force=fsum(-(k+2)*c*x**k for k,c in enumerate(_SERIES))
            le=scale-ll+log(energy);lf=scale+log(r)-3*ll+log(force) if r else float('-inf')
        else:
            lr=log(r)
            if not isfinite(x) or x>50:le=scale-lr;lf=scale-2*lr
            else:
                t=exp(-2*x);a=-expm1(-2*x)-x*t;b=-expm1(-2*x)-2*x*(1+x)*t
                le=scale+log(a)-lr;lf=scale+log(b)-2*lr
        return _from_log(charge_sign,le),_from_log(charge_sign,lf)

    def radial(self,r):return self._kernel(r)

    def _particle_radial(self,state,i,j,r):
        a,b=state.charges[i],state.charges[j]
        if not a or not b:return 0.,0.
        return self._kernel(r,log(abs(a))+log(abs(b)),1 if (a>0)==(b>0) else -1)

    def _particle_cutoff(self,state,i,j):return self._particle_radial(state,i,j,self.cutoff)

    @classmethod
    def mixture(cls,coefficients,*,decay_length=1.,dielectric=1.,mixing='geometric',cutoff_mode='none',search='auto',special_bonds=None):
        from .core import particle_type
        from .potentials import _mix_distance
        from .radial_mixture import RadialMixture
        if mixing not in ('geometric','arithmetic','sixthpower'):raise ValueError('Slater cutoff mixing must be geometric, arithmetic or sixthpower')
        params={}
        for row in coefficients:
            if len(row)!=3:raise ValueError('Slater coefficients require two types and a cutoff')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate Slater type pair')
            params[key]=cls(decay_length,row[2],dielectric,cutoff_mode)
        types=sorted({i for key in params for i in key})
        if not types or any((i,i) not in params for i in types):raise ValueError('Slater cutoff mixing requires like coefficients for every type')
        for i in types:
            for j in types:
                if i>=j or (i,j) in params:continue
                params[i,j]=cls(decay_length,_mix_distance(params[i,i].cutoff,params[j,j].cutoff,mixing),dielectric,cutoff_mode)
        return RadialMixture(tuple((*key,p) for key,p in sorted(params.items())),search=search,special_bonds=special_bonds)
