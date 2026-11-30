"""Screened real-space charge and permanent-dipole contributions."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction
from math import erfc,exp,hypot,pi,sqrt

from .core import Evaluation
from .dipoles import DipoleCut,_result
from .fast_forward_langevin import _finite
from .interactions import _number
from .potentials import _VirialPotential
from .special_bonds import SpecialBonds,_pair_weight
from .zero_pair import ZeroPair,ZeroPairNeighbor
from .neighbors import image_pairs


ROOT_PI=sqrt(pi)


def _shapes(x):
    values=[]
    for order in range(4):
        total=1./(2*order+1);term=1.
        for k in range(1,80):
            term*=-x*x/k;value=term/(2*k+2*order+1);total+=value
            if abs(value)<=2e-17*abs(total):break
        values.append((2.**(order+1)/ROOT_PI)*total)
    return tuple(values)


def _tail(x):
    if x>80:return Fraction(0),Fraction(0)
    if x<20:
        value=float(x);return Fraction(erfc(value)),Fraction(exp(-value*value)/ROOT_PI)
    with localcontext() as context:
        context.prec=90;value=Decimal(x.numerator)/Decimal(x.denominator);square=value*value;term=Decimal(1);total=term
        for k in range(1,160):
            term*=-(2*k-1)/(2*square);total+=term
            if abs(term)<abs(total)*Decimal('1e-80'):break
        gaussian=(-square).exp()/Decimal(ROOT_PI);return Fraction(gaussian*total/value),Fraction(gaussian)


def _kernels(radius,alpha,weight):
    r=Fraction(radius);a=Fraction(alpha);w=Fraction(weight);x=a*r
    if x<Fraction(1,2):
        shapes=_shapes(float(x));multipliers=(1,1,3,15)
        if not r:
            if w:raise ValueError('screened electrostatic centers overlap')
            return tuple(-a**(2*n+1)*Fraction(shape) for n,shape in enumerate(shapes))
        return tuple(w*factor/r**(2*n+1)-a**(2*n+1)*Fraction(shape) for n,(factor,shape) in enumerate(zip(multipliers,shapes)))
    screen,gaussian=_tail(x);x2=x*x;polynomials=(0,2*x,6*x+4*x*x2,30*x+20*x*x2+8*x*x2*x2);multipliers=(1,1,3,15)
    return tuple((factor*(screen+w-1)+poly*gaussian)/r**(2*n+1) for n,(factor,poly) in enumerate(zip(multipliers,polynomials)))


def _dot(a,b):return sum((x*y for x,y in zip(a,b)),Fraction(0))


def _cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _selection(model,state):
    if model.special_bonds is not None:model.special_bonds._validate_ids(state.ids)
    lookup={pid:i for i,pid in enumerate(state.ids)}
    if len(state.ids)>model.max_atoms:raise ValueError('real Ewald owners exceed max_atoms')
    if getattr(state,'_sum_periodic_images',False) and state.cell is not None and any(state.cell.periodic):
        def rows():
            for n,(i,j,delta,_) in enumerate(image_pairs(state,model.cutoff,limit=state._image_limit)):
                if n>=model.max_pairs:raise ValueError('real Ewald image pairs exceed max_pairs')
                yield ZeroPairNeighbor(state.ids[i],state.ids[j],delta,hypot(*delta),model.cutoff,1.,1.)
        return lookup,rows()
    return lookup,ZeroPair(model.cutoff,search=model.search,max_atoms=model.max_atoms,max_pairs=model.max_pairs).neighbors(state)


@dataclass(frozen=True)
class EwaldReal(_VirialPotential):
    """erfc(alpha*r)/r plus source bare-pair molecular corrections within cutoff."""
    cutoff: float
    alpha: float = .8
    dielectric: float = 1.
    special_bonds: object = None
    search: str = 'auto'
    max_atoms: int = 1000000
    max_pairs: int = 1000000
    uses_charges=True

    def __post_init__(self):
        _number(self.alpha,'real Ewald alpha',nonnegative=True);_number(self.dielectric,'dielectric',positive=True);probe=ZeroPair(self.cutoff,search=self.search,max_atoms=self.max_atoms,max_pairs=self.max_pairs)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('real Ewald requires a SpecialBonds graph')
        for name in ('cutoff','max_atoms','max_pairs'):object.__setattr__(self,name,getattr(probe,name))
        object.__setattr__(self,'alpha',float(self.alpha));object.__setattr__(self,'dielectric',float(self.dielectric))

    def _evaluate(self,state,tally):
        lookup,neighbors=_selection(self,state);forces=[[Fraction(0)]*3 for _ in state.ids];energy=Fraction(0);virial=[Fraction(0)]*6
        for row in neighbors:
            i,j=lookup[row.first],lookup[row.second];charge=Fraction(state.charges[i])*Fraction(state.charges[j])/Fraction(self.dielectric)
            if not charge:continue
            weight=_pair_weight(state,self.special_bonds,i,j,row.displacement,coul=True);b0,b1,_,_=_kernels(row.distance,self.alpha,weight);energy+=charge*b0;delta=tuple(Fraction(v) for v in row.displacement);force=tuple(charge*b1*v for v in delta)
            for k,value in enumerate(force):forces[i][k]+=value;forces[j][k]-=value
            if tally is not None:
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):virial[k]+=delta[a]*force[b]
        if tally is not None:
            for k,value in enumerate(virial):tally[k]+=_finite(value,'real Ewald virial')
        return Evaluation(_finite(energy,'real Ewald energy'),tuple(tuple(_finite(v,'real Ewald force') for v in row) for row in forces))


@dataclass(frozen=True)
class DipoleEwaldReal(DipoleCut):
    """Screened real-space permanent multipoles, with source intrapair corrections."""
    alpha: float = .8
    search: str = 'auto'
    max_atoms: int = 1000000
    max_pairs: int = 1000000

    def __post_init__(self):
        super().__post_init__();_number(self.alpha,'real dipole Ewald alpha',nonnegative=True);probe=ZeroPair(self.cutoff,search=self.search,max_atoms=self.max_atoms,max_pairs=self.max_pairs)
        for name in ('max_atoms','max_pairs'):object.__setattr__(self,name,getattr(probe,name))
        object.__setattr__(self,'alpha',float(self.alpha))

    def _evaluate(self,state,tally):
        lookup,neighbors=_selection(self,state);moments=tuple(tuple(Fraction(v) for v in row) for row in self.space_dipoles(state));forces=[[Fraction(0)]*3 for _ in state.ids];torques=[[Fraction(0)]*3 for _ in state.ids];energy=Fraction(0);virial=[Fraction(0)]*9;scale=Fraction(1)/Fraction(self.dielectric)
        for row in neighbors:
            i,j=lookup[row.first],lookup[row.second];qi,qj=Fraction(state.charges[i]),Fraction(state.charges[j]);mi,mj=moments[i],moments[j];qq=qi*qj if self.include_charge_charge else Fraction(0)
            if not (qq or (any(mi) and any(mj)) or (qi and any(mj)) or (qj and any(mi))):continue
            delta=tuple(Fraction(v) for v in row.displacement);weight=_pair_weight(state,self.special_bonds,i,j,row.displacement,coul=True);b0,b1,b2,b3=_kernels(row.distance,self.alpha,weight);first,second=_dot(mi,delta),_dot(mj,delta);angular=_dot(mi,mj)+qi*second-qj*first;energy+=scale*(qq*b0+angular*b1-first*second*b2);radial=qq*b1+angular*b2-first*second*b3;force=tuple(scale*(radial*d-b1*(qi*b-qj*a)+b2*(second*a+first*b)) for d,a,b in zip(delta,mi,mj));field_i=tuple(scale*((qj*b1+b2*second)*d-b1*b) for d,b in zip(delta,mj));field_j=tuple(scale*((-qi*b1+b2*first)*d-b1*a) for d,a in zip(delta,mi));first_torque,second_torque=_cross(mi,field_i),_cross(mj,field_j)
            for k,value in enumerate(force):forces[i][k]+=value;forces[j][k]-=value;torques[i][k]+=first_torque[k];torques[j][k]+=second_torque[k]
            if tally is not None:
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):virial[k]+=delta[a]*force[b]
        if tally is not None:
            for k,value in enumerate(virial[:6]):tally[k]+=_finite(value,'real dipolar Ewald virial')
        return _result(_finite(energy,'real dipolar Ewald energy'),[[_finite(v,'real dipolar Ewald force') for v in row] for row in forces],[[_finite(v,'real dipolar Ewald torque') for v in row] for row in torques],None if tally is None else [_finite(v,'real dipolar Ewald lower virial') for v in virial[6:]])
