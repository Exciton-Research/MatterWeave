"""ZBL collision repulsion with continuous energy, force and curvature."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import exp,isfinite

from .core import particle_type
from .interactions import _number,_RadialPair
from .potentials import _VirialPotential


@dataclass(frozen=True)
class ZBL(_RadialPair):
    """Source screened kernel plus its quartic inner/outer cutoff switch.

    coulomb_constant includes the squared elementary-charge conversion;
    angstrom gives one Angstrom in the chosen distance units.
    """
    z1: float = 6.
    z2: float = 6.
    inner: float = 1.
    cutoff: float = 3.
    coulomb_constant: float = 1.
    angstrom: float = 1.
    search: str = 'auto'
    special_bonds: object = None
    cutoff_mode='none'

    def __post_init__(self):
        self._validate()
        for name in ('z1','z2','inner','coulomb_constant','angstrom'):
            _number(getattr(self,name),'ZBL '+name,positive=True)
        if self.inner>=self.cutoff:raise ValueError('ZBL inner radius must be below the outer cutoff')
        inverse=(self.z1**.23+self.z2**.23)/(.46850*self.angstrom)
        factor=self.z1*self.z2*self.coulomb_constant
        _number(inverse,'ZBL inverse screening length',positive=True);_number(factor,'ZBL energy factor',positive=True)
        rates=tuple(inverse*d for d in (.20162,.40290,.94229,3.19980))
        if not all(map(isfinite,rates)):raise ValueError('ZBL screening rate exceeds the finite range')
        object.__setattr__(self,'_rates',rates)
        object.__setattr__(self,'_amplitudes',tuple(factor*c for c in (.02817,.28022,.50986,.18175)))
        edge=self._kernel(self.cutoff,curvature=True);d=self.cutoff-self.inner
        offset=-edge[0]+.5*d*edge[1]-d*d*edge[2]/12.
        if not isfinite(offset):raise ValueError('ZBL switch energy exceeds the finite range')
        object.__setattr__(self,'_edge',edge);object.__setattr__(self,'_offset',offset)

    def _kernel(self,r,*,curvature=False):
        if r<=0.:raise ValueError('active ZBL centers overlap')
        values=tuple(a*exp(-k*r) for a,k in zip(self._amplitudes,self._rates))
        value=sum(values);first=sum(k*v for k,v in zip(self._rates,values))
        second=sum(k*(k*v) for k,v in zip(self._rates,values)) if curvature else 0.;inverse=1./r
        result=(value*inverse,-(first+value*inverse)*inverse,
            (second+2*first*inverse+2*value*inverse*inverse)*inverse if curvature else 0.)
        if not all(map(isfinite,result)):raise ValueError('ZBL energy or derivatives exceed the finite range')
        return result

    def _tail(self,r):
        # Subtract the cutoff Taylor terms before summing. This preserves
        # the cubic energy and quadratic force as the outer limit is approached.
        x=(r-self.cutoff)/self.cutoff;remainder,derivative=0.,0.
        for a,k in zip(self._amplitudes,self._rates):
            base=a*exp(-k*self.cutoff)/self.cutoff
            if not base:continue
            coefficient,exponential=1.,1.;energy_terms=[];force_terms=[]
            for n in range(1,33):
                exponential*=-k*self.cutoff/n;coefficient=exponential-coefficient
                if n>=3:
                    energy_terms.append(coefficient*x**n);force_terms.append(n*coefficient*x**(n-1))
            remainder+=base*sum(energy_terms);derivative+=base/self.cutoff*sum(force_terms)
        d=self.cutoff-self.inner;y=(r-self.cutoff)/d
        first,second=self._edge[1:]
        if r<self.inner:
            u=r-self.cutoff
            return (remainder+first*(u+.5*d)+second*(.5*u*u-d*d/12.),
                -derivative-first-second*u)
        energy=remainder+d*y**3*(first-2*d*second/3.+(.5*first-.25*d*second)*y)
        force=-derivative-y*y*(3*first-2*d*second+(2*first-d*second)*y)
        return energy,force

    def radial(self,r):
        if r>=self.cutoff:return 0.,0.
        value,first,second=self._kernel(r)
        if abs(r-self.cutoff)<=.01*self.cutoff and max(self._rates)*abs(r-self.cutoff)<=.125:
            result=self._tail(r)
        elif r<=self.inner:result=value+self._offset,-first
        else:
            d=self.cutoff-self.inner;y=(r-self.inner)/d;edge_first,edge_second=self._edge[1:]
            a=-3*edge_first+d*edge_second;b=2*edge_first-d*edge_second
            result=(value+self._offset+d*y**3*(a/3.+b*y/4.),-first-y*y*(a+b*y))
        if not all(map(isfinite,result)):raise ValueError('ZBL switched energy or force exceeds the finite range')
        return result


@dataclass(frozen=True)
class ZBLMixture(_VirialPotential):
    """Rows (type1,type2,z1,z2); missing unlike pairs use diagonal nuclei."""
    coefficients: tuple
    inner: float = 1.
    cutoff: float = 3.
    coulomb_constant: float = 1.
    angstrom: float = 1.
    search: str = 'auto'
    special_bonds: object = None
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        explicit={}
        for row in self.coefficients:
            if len(row)!=4:raise ValueError('ZBL coefficients require two types and two nuclear charges')
            a,b=map(particle_type,row[:2]);z1,z2=row[2:]
            if a>b:a,b,z1,z2=b,a,z2,z1
            if (a,b) in explicit:raise ValueError('duplicate ZBL type pair')
            if a==b and z1!=z2:raise ValueError('like-type ZBL nuclear charges must agree')
            explicit[a,b]=ZBL(z1,z2,self.inner,self.cutoff,self.coulomb_constant,self.angstrom)
        labels=sorted({i for key in explicit for i in key})
        if not labels or any((i,i) not in explicit for i in labels):raise ValueError('each ZBL type requires like-pair coefficients')
        pairs=[]
        for a,b in combinations_with_replacement(labels,2):
            pair=explicit.get((a,b))
            if pair is None:pair=ZBL(explicit[a,a].z1,explicit[b,b].z1,self.inner,self.cutoff,self.coulomb_constant,self.angstrom)
            pairs.append((a,b,pair))
        table=RadialMixture(pairs,search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',tuple((*key,p.z1,p.z2) for key,p in sorted(explicit.items())))
        object.__setattr__(self,'_table',table)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)
