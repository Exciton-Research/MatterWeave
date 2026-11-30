"""Typed bond-bond and bond-angle cross coupling with ordered angle arms."""

from dataclasses import dataclass
from math import atan2,hypot,isfinite,pi

from .core import Evaluation
from .interactions import _number,_Typed,_typed_terms
from .potentials import HarmonicAngles,_VirialPotential
from .pressure import _add_outer


class _CrossLaw(_VirialPotential):
    def __init__(self,angles,kss,k0,k1,r0,r1,target):
        groups=tuple(tuple(group) for group in angles)
        HarmonicAngles(groups,1.,pi)  # Validate without exchanging the ordered arms.
        self.angles=groups
        for value in (kss,k0,k1,r0,r1,target):_number(value,'cross-angle coefficient')
        self.parameters=tuple(map(float,(kss,k0,k1,r0,r1,target)))

    def _evaluate(self,state,tally):
        kss,k0,k1,r0,r1,target=self.parameters
        index={pid:i for i,pid in enumerate(state.ids)}
        forces=[[0.,0.,0.] for _ in state.ids];energy=0.
        for group in self.angles:
            if any(pid not in index for pid in group):raise ValueError('unknown cross-angle particle ID')
            i,j,k=(index[pid] for pid in group)
            a,b=state.displacement(i,j),state.displacement(k,j)
            ra,rb=hypot(*a),hypot(*b)
            if not ra or not rb:raise ValueError('cross angle has a zero-length arm')
            u,v=tuple(x/ra for x in a),tuple(x/rb for x in b)
            c=max(-1.,min(1.,sum(x*y for x,y in zip(u,v))))
            s=hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
            d=atan2(s,c)-target;left,right=ra-r0,rb-r1
            coupling=k0*left+k1*right
            energy+=kss*left*right+coupling*d
            if not s and coupling:
                raise ValueError('cross-angle force is undefined for collinear arms with nonzero angular coupling')
            angular=coupling/s if s else 0.
            radial0,radial1=kss*right+k0*d,kss*left+k1*d
            fi=tuple(angular*(y-c*x)/ra-radial0*x for x,y in zip(u,v))
            fk=tuple(angular*(x-c*y)/rb-radial1*y for x,y in zip(u,v))
            for axis in range(3):
                forces[i][axis]+=fi[axis];forces[k][axis]+=fk[axis];forces[j][axis]-=fi[axis]+fk[axis]
            if tally is not None:
                _add_outer(tally,a,fi);_add_outer(tally,b,fk)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('cross-angle energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class CrossAngles(_Typed):
    """Rows (i,j,k,type), coefficients (type,Kss,Kbs0,Kbs1,r0,r1,theta0).

    E=Kss*(r-r0)*(s-r1)+(Kbs0*(r-r0)+Kbs1*(s-r1))*(theta-theta0).
    Endpoint order selects the corresponding length and coupling coefficient.
    """
    angles: tuple
    coefficients: tuple

    def __post_init__(self):
        topology,coefficients,terms=_typed_terms(self.angles,self.coefficients,3,_CrossLaw)
        object.__setattr__(self,'angles',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)
