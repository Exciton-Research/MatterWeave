"""Integrated sphere/sphere and sphere/solvent Lennard-Jones interactions."""

from dataclasses import dataclass,field
from decimal import Decimal,localcontext
from math import ceil,isfinite,log10,sqrt
from types import MappingProxyType

from .core import Evaluation,particle_type
from .differentiation import Scalar,reverse,value
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


def _spheres(amplitude,sigma,a,b,radius):
    # Each closed-form integral cancels low powers of a/r and b/r. Retain
    # enough digits for its physical far-field remainder and derivative.
    precision=max(50,24+ceil(3*(2*log10(radius)-log10(a)-log10(b))))
    with localcontext() as context:
        context.prec=precision
        A,s,a,b,r=map(Decimal,(amplitude,sigma,a,b,radius))
        total,dtotal=Decimal(0),Decimal(0)
        for sign,length,constant in ((1,a+b,a*a+7*a*b+b*b),(-1,a-b,a*a-7*a*b+b*b)):
            for direction in (-1,1):
                edge=r+direction*length
                numerator=r*r+7*direction*r*length+6*constant
                total+=sign*numerator/edge**7
                dtotal+=sign*((2*r+7*direction*length)*edge-7*numerator)/edge**8
        repulsive=A*s**6/(37800*r)*total
        derivative=A*s**6/37800*(dtotal/r-total/(r*r))
        x,y=r*r-(a+b)**2,r*r-(a-b)**2
        attractive=-A/6*(2*a*b/x+2*a*b/y+(x/y).ln())
        derivative-=A/6*(-4*a*b*r/(x*x)-4*a*b*r/(y*y)+2*r/x-2*r/y)
        return float(attractive+repulsive),float(-derivative)


def _radial(parameters,radius):
    amplitude,sigma,a,b,_=parameters
    if not amplitude:
        return 0.,0.
    if radius<=a+b:
        raise ValueError('colloid particles overlap their interaction diameters')
    if a and b:
        return _spheres(amplitude,sigma,a,b,radius)
    if not a and not b:
        t=(sigma/radius)**6
        return amplitude/36*t*(t-1),amplitude/6*t*(2*t-1)/radius
    r=Scalar(radius,[])
    x=max(a,b)/r
    s=sigma/r
    d=1-x*x
    polynomial=5*x**6+45*x**4+63*x*x+15
    energy=-2*amplitude/9*x**3*s**3/d**3*(1-s**6*polynomial/(15*d**6))
    reverse(energy)
    return value(energy),-r.gradient


@dataclass(frozen=True)
class Colloid(_VirialPotential):
    """Rows (type1,type2,A,sigma,diameter1,diameter2,cutoff), all pairs explicit.

    Diameters are interaction parameters; State.radii is not substituted.
    Zero diameter selects a point solvent site. No coefficient mixing occurs.
    """
    coefficients: tuple
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)

    def __post_init__(self):
        if self.cutoff_mode not in ('none','energy_shift','force_shift'):
            raise ValueError('colloid cutoff_mode must be none, energy_shift or force_shift')
        if self.search not in ('auto','all','cell'):
            raise ValueError('colloid search must be auto, all or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('colloid special_bonds requires a SpecialBonds topology')
        parameters,diameters={},{}
        for row in self.coefficients:
            if len(row)!=7:
                raise ValueError('colloid rows require two types, A, sigma, two diameters and cutoff')
            first,second=map(particle_type,row[:2])
            A,sigma,d1,d2,cutoff=row[2:]
            _number(A,'Hamaker amplitude')
            _number(sigma,'colloid sigma',positive=True)
            _number(d1,'first colloid diameter',nonnegative=True)
            _number(d2,'second colloid diameter',nonnegative=True)
            _number(cutoff,'colloid cutoff',positive=True)
            if cutoff<=(d1+d2)/2:
                raise ValueError('colloid cutoff must exceed the contact distance')
            for label,diameter in ((first,d1),(second,d2)):
                if label in diameters and diameters[label]!=diameter:
                    raise ValueError('each colloid type requires a consistent interaction diameter')
                diameters[label]=float(diameter)
            if first>second:
                first,second=second,first;d1,d2=d2,d1
            key=(first,second)
            if key in parameters:
                raise ValueError('duplicate colloid pair coefficients')
            parameters[key]=tuple(map(float,(A,sigma,d1/2,d2/2,cutoff)))
        if not parameters:
            raise ValueError('colloid requires explicit pair coefficients')
        normalized=tuple((*key,p[0],p[1],2*p[2],2*p[3],p[4]) for key,p in sorted(parameters.items()))
        parameters.update({(b,a):p for (a,b),p in tuple(parameters.items())})
        edges={key:_radial(p,p[4]) for key,p in parameters.items()} if self.cutoff_mode!='none' else {}
        object.__setattr__(self,'coefficients',normalized)
        object.__setattr__(self,'_parameters',MappingProxyType(parameters))
        object.__setattr__(self,'_edges',MappingProxyType(edges))
        object.__setattr__(self,'cutoff',max(p[4] for p in parameters.values()))

    def _evaluate(self,state,tally):
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):
            raise ValueError('colloid requires explicit coefficients for every evaluated type pair')
        forces,energy=[[0.,0.,0.] for _ in state.ids],0.
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search):
            p=self._parameters[state.types[i],state.types[j]]
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight or not p[0] or squared>=p[4]*p[4]:
                continue
            r=sqrt(squared)
            val,radial=_radial(p,r)
            if self.cutoff_mode!='none':
                edge,edge_force=self._edges[state.types[i],state.types[j]]
                val-=edge
                if self.cutoff_mode=='force_shift':
                    val+=(r-p[4])*edge_force
                    radial-=edge_force
            energy+=weight*val
            addition=tuple(weight*radial*x/r for x in delta)
            if i!=j:
                for axis,x in enumerate(addition):
                    forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:
                _add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('colloid energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))
