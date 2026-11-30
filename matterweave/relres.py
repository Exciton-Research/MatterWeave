"""Relative-resolution LJ pairs with conservative fine/coarse force bridges."""

from dataclasses import dataclass
from math import isfinite

from .core import particle_type
from .gaussian_pairs import _mixed_height
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential,_mix_distance
from .smooth_lj import SmoothLennardJones
from .special_radial import _normalize


def _bridge(force0,slope0,force1,slope1,width,t,tail=None):
    """Cubic endpoint-Hermite force and its work from t to the right end."""
    a,b=width*slope0,width*slope1
    if t<=.5:
        c2=-3*force0-2*a+3*force1-b;c3=2*force0+a-2*force1+b
        force=force0+t*(a+t*(c2+t*c3))
        total=width*((force0+force1)/2+(a-b)/12)
        work=total-width*t*(force0+t*(a/2+t*(c2/3+t*c3/4)))
    else:
        v=1-t if tail is None else tail;c2=3*force0+a-3*force1+2*b;c3=-2*force0-a+2*force1-b
        force=force1+v*(-b+v*(c2+v*c3));work=width*v*(force1+v*(-b/2+v*(c2/3+v*c3/4)))
    return force,work


@dataclass(frozen=True)
class RelResLennardJones(_RadialPair):
    """Fine LJ, cubic force join, coarse LJ, then a cubic force cutoff.

    Source order is fine epsilon/sigma, coarse epsilon/sigma and four
    ordered cutoffs. Zero coarse epsilon shortens the active outer cutoff
    to fine_outer, following source ordinary-site behavior.
    """
    fine_epsilon: float = .3
    fine_sigma: float = .9
    coarse_epsilon: float = .2
    coarse_sigma: float = 1.
    fine_inner: float = 1.3
    fine_outer: float = 1.7
    coarse_inner: float = 2.2
    cutoff: float = 3.
    cutoff_mode: str = 'energy_shift'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        for name in ('fine_epsilon','coarse_epsilon','fine_sigma','coarse_sigma'):_number(getattr(self,name),'RelRes '+name,nonnegative=True)
        for name in ('fine_inner','fine_outer','coarse_inner'):_number(getattr(self,name),'RelRes '+name,positive=True)
        if not self.fine_inner<=self.fine_outer<=self.coarse_inner<=self.cutoff:raise ValueError('RelRes cutoffs must be ordered fine_inner <= fine_outer <= coarse_inner <= cutoff')
        for prefix in ('fine','coarse'):
            if getattr(self,prefix+'_epsilon') and not getattr(self,prefix+'_sigma'):raise ValueError('active RelRes LJ sigma must be positive')
        _normalize(self,('fine_epsilon','fine_sigma','coarse_epsilon','coarse_sigma','fine_inner','fine_outer','coarse_inner','cutoff'))
        if not self.coarse_epsilon:object.__setattr__(self,'coarse_inner',self.fine_outer);object.__setattr__(self,'cutoff',self.fine_outer)
        fine=SmoothLennardJones(self.fine_epsilon,self.fine_sigma or 1.,self.fine_inner,self.fine_inner)
        coarse=SmoothLennardJones(self.coarse_epsilon,self.coarse_sigma or 1.,self.coarse_inner,self.cutoff)
        object.__setattr__(self,'_fine',fine);object.__setattr__(self,'_coarse',coarse)
        e0,f0,d0=fine._core(self.fine_inner,with_slope=True);_,f1,d1=coarse._core(self.fine_outer,with_slope=True)
        # Source's CG turn-on polynomial joins the negative CG force slope.
        # Keep that literal endpoint convention; its energy stays conservative.
        d1=-d1
        right=coarse.radial(self.fine_outer)[0];width=self.fine_outer-self.fine_inner
        work=width*((f0+f1)/2+width*(d0-d1)/12)
        if not all(map(isfinite,(e0,f0,d0,f1,d1,right,work))):raise ValueError('RelRes bridge coefficients exceed the finite range')
        object.__setattr__(self,'_join',(e0,f0,d0,f1,d1,right,work))

    def _cutoff_values(self):
        energy,force=self.radial(self.cutoff)
        if self.cutoff==self.fine_inner:force=self._fine._core(self.cutoff)[1]
        return energy,force

    def radial(self,r):
        _number(r,'RelRes pair distance',nonnegative=True);r=float(r)
        e0,f0,d0,f1,d1,right,work=self._join
        if r<self.fine_inner:
            e,f,_=self._fine._core(r);return e+(right+work-e0),f
        if r<self.fine_outer:
            width=self.fine_outer-self.fine_inner;t=(r-self.fine_inner)/width
            f,integral=_bridge(f0,d0,f1,d1,width,t,(self.fine_outer-r)/width);return right+integral,f
        return self._coarse.radial(r)


@dataclass(frozen=True)
class RelResPairs(_VirialPotential):
    """Typed RelRes rows (i,j,ef,sf,ec,sc[,Rsi,Rso,Rci,Rco]), with source mixing."""
    coefficients: tuple
    fine_inner: float = 1.3
    fine_outer: float = 1.7
    coarse_inner: float = 2.2
    cutoff: float = 3.
    mix: str = 'geometric'
    cutoff_mode: str = 'energy_shift'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        if self.mix not in ('geometric','arithmetic','sixthpower'):raise ValueError('RelRes mixing must be geometric, arithmetic or sixthpower')
        defaults=(self.fine_inner,self.fine_outer,self.coarse_inner,self.cutoff)
        # Validate global cutoffs even when every coefficient supplies overrides.
        RelResLennardJones(fine_inner=defaults[0],fine_outer=defaults[1],coarse_inner=defaults[2],cutoff=defaults[3],cutoff_mode=self.cutoff_mode)
        for name in ('fine_inner','fine_outer','coarse_inner','cutoff'):object.__setattr__(self,name,float(getattr(self,name)))
        params={}
        for row in self.coefficients:
            if len(row) not in (6,10):raise ValueError('RelRes coefficients require two types, four LJ parameters and optional four cutoffs')
            key=tuple(sorted(map(particle_type,row[:2])))
            if key in params:raise ValueError('duplicate RelRes type pair')
            params[key]=RelResLennardJones(*row[2:6],*(row[6:] if len(row)==10 else defaults),cutoff_mode=self.cutoff_mode)
        if not params:raise ValueError('RelRes pairs require coefficients')
        normalized=tuple((*key,*(getattr(p,name) for name in ('fine_epsilon','fine_sigma','coarse_epsilon','coarse_sigma','fine_inner','fine_outer','coarse_inner','cutoff'))) for key,p in sorted(params.items()))
        types=sorted({i for key in params for i in key})
        if any((i,i) not in params for i in types):raise ValueError('RelRes mixing requires like coefficients for every type')
        for i in types:
            for j in types:
                if i>=j or (i,j) in params:continue
                a,b=params[i,i],params[j,j];fine=_mixed_height(a.fine_epsilon,b.fine_epsilon,a.fine_sigma,b.fine_sigma,self.mix);coarse=_mixed_height(a.coarse_epsilon,b.coarse_epsilon,a.coarse_sigma,b.coarse_sigma,self.mix)
                sf=_mix_distance(a.fine_sigma,b.fine_sigma,self.mix);sc=_mix_distance(a.coarse_sigma,b.coarse_sigma,self.mix)
                cuts=tuple(_mix_distance(getattr(a,name),getattr(b,name),self.mix) for name in ('fine_inner','fine_outer','coarse_inner','cutoff'))
                # A mixed pair with no coarse strength ends at the fine join.
                # Source already shortens ordinary-site like cutoffs likewise.
                if not coarse:cuts=(*cuts[:2],cuts[1],cuts[1])
                params[i,j]=RelResLennardJones(fine,sf,coarse,sc,*cuts,cutoff_mode=self.cutoff_mode)
        object.__setattr__(self,'coefficients',normalized)
        object.__setattr__(self,'_table',RadialMixture(tuple((*key,p) for key,p in sorted(params.items())),search=self.search,special_bonds=self.special_bonds))

    def radial(self,r,first=1,second=1):
        key=(particle_type(first),particle_type(second));p=self._table._parameters.get(key)
        if p is None:raise ValueError('RelRes pair types lack coefficients')
        value,force=p.radial(r);edge,edge_force=p._cutoff_values()
        if r>=p.cutoff:return 0.,0.
        if p.cutoff_mode!='none':value-=edge
        if p.cutoff_mode=='force_shift':value+=(r-p.cutoff)*edge_force;force-=edge_force
        return value,force

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)
