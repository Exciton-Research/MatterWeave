"""SPICA named Mie pairs and harmonic bending with an explicit 1-3 core."""

from dataclasses import dataclass,field
from math import atan2,exp,expm1,hypot,isfinite,log,log1p,pi
from types import MappingProxyType

from .core import Evaluation,particle_type
from .interactions import _number,_Typed,_typed_terms
from .mie import Mie
from .potentials import HarmonicAngles,_VirialPotential
from .pressure import _add_outer


POWERS={'lj9_6':(9.,6.),'lj12_4':(12.,4.),'lj12_5':(12.,5.),'lj12_6':(12.,6.)}


def _remainder(x):
    if abs(x)>=.1:return expm1(x)-x
    term=x*x/2;total=term
    for j in range(3,19):
        term*=x/j;total+=term
    return total


def _repulsion(parameters,r):
    _,epsilon,_,cutoff,n,m=parameters
    if not epsilon or r>=cutoff:return 0.,0.
    if r<=0:raise ValueError('SPICA repulsive endpoints overlap')
    try:
        x=log1p((cutoff-r)/r);gap=n-m
        energy=epsilon*(m*_remainder(n*x)-n*_remainder(m*x))/gap
        force=epsilon*n*m/gap*exp(m*x)*expm1(gap*x)/r
    except (OverflowError,ZeroDivisionError) as exc:
        raise ValueError('SPICA repulsion exceeds the finite range') from exc
    if not isfinite(energy) or not isfinite(force):raise ValueError('SPICA repulsion exceeds the finite range')
    return energy,force


def _parameters(rows):
    result={};normalized=[]
    for row in rows:
        if len(row)!=5:raise ValueError('SPICA angle pair rows require two types, LJ kind, epsilon and sigma')
        a,b=sorted(map(particle_type,row[:2]));kind,epsilon,sigma=row[2:]
        if kind not in POWERS:raise ValueError('SPICA LJ kind must be lj9_6, lj12_4, lj12_5 or lj12_6')
        if (a,b) in result:raise ValueError('duplicate SPICA endpoint pair')
        _number(epsilon,'SPICA well depth',nonnegative=True);_number(sigma,'SPICA sigma',positive=True)
        epsilon,sigma=float(epsilon),float(sigma);kind=str(kind)
        n,m=POWERS[kind];cutoff=sigma*exp(log(n/m)/(n-m))
        _number(cutoff,'SPICA repulsive minimum',positive=True)
        result[a,b]=result[b,a]=(kind,float(epsilon),float(sigma),cutoff,n,m)
        normalized.append((a,b,kind,float(epsilon),float(sigma)))
    return tuple(sorted(normalized)),MappingProxyType(result)


@dataclass(frozen=True)
class SPICAPairs(_VirialPotential):
    """Rows (i,j,kind,epsilon,sigma,cutoff); all type pairs are explicit."""
    coefficients: tuple
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _table: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .radial_mixture import RadialMixture
        rows=[];children=[]
        for row in self.coefficients:
            if len(row)!=6:raise ValueError('SPICA pair rows require two types, LJ kind, epsilon, sigma and cutoff')
            a,b=sorted(map(particle_type,row[:2]));kind,epsilon,sigma,cutoff=row[2:]
            if kind not in POWERS:raise ValueError('unknown SPICA LJ kind')
            n,m=POWERS[kind]
            child=Mie(float(epsilon),float(sigma),n,m,float(cutoff),cutoff_mode=self.cutoff_mode)
            children.append((a,b,child));rows.append((a,b,kind,float(epsilon),float(sigma),float(cutoff)))
        table=RadialMixture(children,search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'coefficients',tuple(sorted(rows)))
        object.__setattr__(self,'cutoff',table.cutoff);object.__setattr__(self,'_table',table)

    def _evaluate(self,state,tally):return self._table._evaluate(state,tally)


class _SPICAAngleLaw(_VirialPotential):
    def __init__(self,angles,k,target,scale,pairs):
        groups=tuple(tuple(group) for group in angles);HarmonicAngles(groups,1.,pi)
        self.angles=groups
        _number(k,'SPICA angle strength');_number(target,'SPICA target angle')
        _number(scale,'SPICA repulsive scale',nonnegative=True)
        self.k,self.target,self.scale=map(float,(k,target,scale));self.pairs=pairs
        if scale and not pairs:raise ValueError('SPICA repulsive angles require explicit endpoint pair parameters')

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)}
        forces=[[0.,0.,0.] for _ in state.ids];energy=0.
        for group in self.angles:
            if any(pid not in index for pid in group):raise ValueError('unknown SPICA angle particle ID')
            i,j,k=(index[pid] for pid in group)
            a,b=state.displacement(i,j),state.displacement(k,j);ra,rb=hypot(*a),hypot(*b)
            if not ra or not rb:raise ValueError('SPICA angle has a zero-length arm')
            u,v=tuple(x/ra for x in a),tuple(x/rb for x in b)
            c=max(-1.,min(1.,sum(x*y for x,y in zip(u,v))))
            s=hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
            d=atan2(s,c)-self.target;slope=2*self.k*d;energy+=self.k*d*d
            if not s and slope:raise ValueError('SPICA angular force is undefined for nonstationary collinear arms')
            angular=slope/s if s else 0.
            fi=tuple(angular*(y-c*x)/ra for x,y in zip(u,v))
            fk=tuple(angular*(x-c*y)/rb for x,y in zip(u,v))
            for axis in range(3):
                forces[i][axis]+=fi[axis];forces[k][axis]+=fk[axis];forces[j][axis]-=fi[axis]+fk[axis]
            if tally is not None:_add_outer(tally,a,fi);_add_outer(tally,b,fk)
            if self.scale:
                pair=self.pairs.get((state.types[i],state.types[k]))
                if pair is None:raise ValueError('missing SPICA angle endpoint type pair')
                # Endpoints belong to the same unfolded angle path. A separate
                # minimum image of i-k would change long, wound molecules.
                w=tuple(x-y for x,y in zip(a,b));r=hypot(*w)
                value,radial=_repulsion(pair,r);energy+=self.scale*value
                addition=tuple(self.scale*radial*x/r if r else 0. for x in w)
                for axis in range(3):forces[i][axis]+=addition[axis];forces[k][axis]-=addition[axis]
                if tally is not None:_add_outer(tally,w,addition)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('SPICA angular energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class SPICAAngles(_Typed):
    """Coefficients (type,K,theta0[,repulsive_scale]), theta0 in radians.

    Endpoint pair rows are (i,j,kind,epsilon,sigma). Repulsion uses the Mie
    core through its minimum and is zero above it, separately from pair cutoffs.
    """
    angles: tuple
    coefficients: tuple
    pairs: tuple = ()

    def __post_init__(self):
        pairs,parameters=_parameters(self.pairs)
        rows=[]
        for row in self.coefficients:
            if len(row) not in (3,4):raise ValueError('SPICA angle rows require type, strength, target and optional repulsive scale')
            rows.append((*row,1.) if len(row)==3 else tuple(row))
        topology,coefficients,terms=_typed_terms(self.angles,rows,3,
            lambda angles,k,target,scale:_SPICAAngleLaw(angles,k,target,scale,parameters))
        object.__setattr__(self,'angles',topology);object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'pairs',pairs);object.__setattr__(self,'_terms',terms)
