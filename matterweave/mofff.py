"""MOF-FF damped dispersion, Gaussian electrostatics and endpoint bending."""

from dataclasses import dataclass
from itertools import product
from math import atan2,cos,erf,exp,fsum,hypot,isfinite,log,pi,sin,sqrt
from numbers import Integral
from types import MappingProxyType

from .angle_models import _AngleLaw
from .core import Cell,Evaluation,particle_type
from .electrostatics import _ewald_state
from .interactions import _number,_RadialPair,_Typed,_typed_terms
from .neighbors import neighbor_pairs,_check_search
from .potentials import HarmonicAngles,_VirialPotential
from .pressure import _add_outer,_COMPONENTS
from .special_bonds import SpecialBonds,_pair_weight


def _switch(r,cutoff,smooth):
    if smooth==1 or r<=smooth*cutoff:return 1.,0.
    if r>=cutoff:return 0.,0.
    width=(1-smooth)*cutoff;x=(r-smooth*cutoff)/width;y=(cutoff-r)/width
    return y*y*y*(1+3*x+6*x*x),-30*x*x*y*y/width


def _signed_exp(coefficient,exponent):
    if not coefficient:return 0.
    value=exp(log(abs(coefficient))+exponent)
    return value if coefficient>0 else -value


@dataclass(frozen=True)
class DampedBuckingham(_RadialPair):
    """A exp(-k r) - C r^8/(r^14+D), with optional quintic smoothing."""
    amplitude: float = 1.
    decay: float = 2.
    dispersion: float = .1
    damping: float = .5
    cutoff: float = 3.
    smooth: float = .9
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        for name in ('amplitude','dispersion'):_number(getattr(self,name),'damped Buckingham '+name)
        _number(self.decay,'damped Buckingham decay',positive=True);_number(self.damping,'dispersion damping',nonnegative=True)
        _number(self.smooth,'smoothing onset',nonnegative=True)
        if self.smooth>1:raise ValueError('smoothing onset must lie between zero and one')
        for name in ('amplitude','decay','dispersion','damping','cutoff','smooth'):object.__setattr__(self,name,float(getattr(self,name)))

    def radial(self,r):
        _number(r,'damped Buckingham distance',nonnegative=True)
        if self.smooth<1 and r>=self.cutoff:return 0.,0.
        try:
            repulsion=_signed_exp(self.amplitude,-self.decay*r)
            repulsive_force=self.decay*repulsion
            if (not repulsive_force and self.amplitude) or not isfinite(repulsive_force):
                repulsive_force=_signed_exp(self.amplitude,log(self.decay)-self.decay*r)
            attraction=derivative=0.
            if self.dispersion:
                if not r:
                    if not self.damping:raise ValueError('undamped dispersion is undefined at zero distance')
                else:
                    lr=log(r)
                    if self.damping:
                        x=14*lr-log(self.damping)
                        if x<=0:
                            ratio=exp(x);fraction=ratio/(1+ratio)
                            exponent=8*lr-log(self.damping)-log(1+ratio)
                            attraction=_signed_exp(self.dispersion,exponent)
                        else:
                            ratio=exp(-x);fraction=1/(1+ratio)
                            exponent=-6*lr-log(1+ratio)
                            attraction=_signed_exp(self.dispersion,exponent)
                        factor=8-14*fraction
                        derivative=attraction*factor/r
                        if factor and (not derivative or not isfinite(derivative)):
                            derivative=_signed_exp(self.dispersion,exponent-lr+log(abs(factor)))*(1 if factor>0 else -1)
                    else:
                        attraction=_signed_exp(self.dispersion,-6*lr);derivative=-6*attraction/r
                        if not derivative or not isfinite(derivative):derivative=-_signed_exp(self.dispersion,log(6.)-7*lr)
            value=repulsion-attraction;force=repulsive_force+derivative
            switch,slope=_switch(r,self.cutoff,self.smooth)
            result=(value*switch,force*switch-value*slope)
        except (OverflowError,ZeroDivisionError) as exc:raise ValueError('damped Buckingham energy or force exceeds the finite range') from exc
        if not all(map(isfinite,result)):raise ValueError('damped Buckingham energy or force exceeds the finite range')
        return result


def _gaussian(alpha,r):
    """erf(alpha*r)/r and its negative radial derivative, including r=0."""
    if not alpha:return 0.,0.
    x=alpha*r
    if x<.1:
        term=1.;energy=1.;work=0.;power=1.
        for n in range(1,16):
            term*=-x*x/n;energy+=term/(2*n+1);work+=power*2*x/(2*n+1);power*=-x*x/n
        scale=2*alpha/sqrt(pi)
        return scale*energy,(scale*work)*alpha
    value=erf(x)/r
    if x>27:return value,value/r
    return value,(value-2*alpha/sqrt(pi)*exp(-x*x))/r


def _parameters(rows,cutoff,smooth):
    normalized=[];parameters={}
    for row in rows:
        if len(row) not in (7,8):raise ValueError('MOF-FF pair rows require two types, A, decay, C, D, Gaussian width and optional cutoff')
        a,b=sorted(map(particle_type,row[:2]));amplitude,decay,dispersion,damping,alpha=row[2:7];radius=row[7] if len(row)==8 else cutoff
        if (a,b) in parameters:raise ValueError('duplicate MOF-FF type pair')
        _number(alpha,'Gaussian charge width',nonnegative=True)
        pair=DampedBuckingham(amplitude,decay,dispersion,damping,radius,smooth)
        parameters[a,b]=parameters[b,a]=(pair,float(alpha));normalized.append((a,b,float(amplitude),float(decay),float(dispersion),float(damping),float(alpha),float(radius)))
    if not parameters:raise ValueError('MOF-FF requires explicit type pairs')
    return tuple(sorted(normalized)),MappingProxyType(parameters)


@dataclass(frozen=True)
class MOFFFPairs(_VirialPotential):
    """Explicit damped Buckingham and Gaussian-charge DSF or direct Ewald."""
    coefficients: tuple
    cutoff: float = 3.
    smooth: float = .9
    coulomb_cutoff: object = None
    method: str = 'dsf'
    coulomb_smooth: float = 1.
    alpha: float = .5
    kmax: int = 9
    dielectric: float = 1.
    neutralizing_background: bool = False
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True

    def __post_init__(self):
        _number(self.cutoff,'MOF-FF cutoff',positive=True);_number(self.dielectric,'dielectric',positive=True)
        radius=self.cutoff if self.coulomb_cutoff is None else self.coulomb_cutoff
        _number(radius,'Gaussian charge cutoff',positive=True)
        for value in (self.smooth,self.coulomb_smooth):
            _number(value,'MOF-FF smoothing onset',nonnegative=True)
            if value>1:raise ValueError('MOF-FF smoothing onsets must lie between zero and one')
        if self.method not in ('dsf','long'):raise ValueError('MOF-FF charge method must be dsf or long')
        if self.method=='dsf' and self.coulomb_smooth!=1:raise ValueError('DSF charges already have their own force shift; coulomb_smooth must be one')
        _number(self.alpha,'Ewald splitting',positive=True)
        if isinstance(self.kmax,bool) or not isinstance(self.kmax,Integral) or self.kmax<1:raise ValueError('kmax must be a positive integer')
        if type(self.neutralizing_background) is not bool:raise ValueError('neutralizing_background must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('MOF-FF molecular weights require a SpecialBonds topology')
        for name in ('cutoff','smooth','coulomb_smooth','alpha','dielectric'):object.__setattr__(self,name,float(getattr(self,name)))
        rows,parameters=_parameters(self.coefficients,self.cutoff,self.smooth);search_cut=max(radius,max(pair.cutoff for pair,width in parameters.values()));_check_search(search_cut,self.search)
        if not 0<search_cut*search_cut<float('inf'):raise ValueError('MOF-FF cutoff squared exceeds the finite range')
        object.__setattr__(self,'coefficients',rows);object.__setattr__(self,'coulomb_cutoff',float(radius));object.__setattr__(self,'kmax',int(self.kmax))
        object.__setattr__(self,'_parameters',parameters);object.__setattr__(self,'_search_cutoff',search_cut)

    def _reciprocal(self,state,forces,tally):
        # Same point-charge reciprocal/self convention as source KSpace. The
        # finite Gaussian difference replaces its singular real-space kernel.
        qsum=_ewald_state(state,self.neutralizing_background);cell=Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)))
        a=self.alpha;prefactor=2*pi/(cell.volume*self.dielectric);energy=0.
        fractional=[tuple(f%1. for f in cell.fractional(pos)) for pos in state.positions]
        for indices in product(range(-self.kmax,self.kmax+1),repeat=3):
            if indices==(0,0,0) or next(n for n in indices if n)<0:continue
            k=cell.reciprocal(indices);squared=sum(v*v for v in k);phase=[2*pi*sum(n*f for n,f in zip(indices,pos)) for pos in fractional]
            re=fsum(q*cos(t) for q,t in zip(state.charges,phase));im=fsum(q*sin(t) for q,t in zip(state.charges,phase))
            coefficient=2*prefactor*exp(-squared/(4*a*a))/squared;contribution=coefficient*(re*re+im*im);energy+=contribution
            for i,(q,t) in enumerate(zip(state.charges,phase)):
                scale=2*coefficient*q*(re*sin(t)-im*cos(t))
                for axis in range(3):forces[i][axis]+=scale*k[axis]
            if tally is not None:
                for index,(i,j) in enumerate(_COMPONENTS):tally[index]+=contribution*((1. if i==j else 0.)-2*k[i]*k[j]*(1/squared+1/(4*a*a)))
        energy-=a/sqrt(pi)*fsum(q*q for q in state.charges)/self.dielectric
        background=-pi*qsum*qsum/(2*a*a*cell.volume*self.dielectric);energy+=background
        if tally is not None:
            for axis in range(3):tally[axis]+=background
        return energy

    def _evaluate(self,state,tally):
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):raise ValueError('MOF-FF requires explicit coefficients for every evaluated type pair')
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        if self.method=='long':energies.append(self._reciprocal(state,forces,tally))
        for i,j,delta,squared in neighbor_pairs(state,self._search_cutoff,self.search):
            r=sqrt(squared);pair,width=self._parameters[state.types[i],state.types[j]];energy=radial=0.
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            coul_weight=_pair_weight(state,self.special_bonds,i,j,delta,coul=True)
            # Source finite-range lists omit pairs when both weights are zero.
            # Ewald lists retain them to cancel their reciprocal interaction.
            if self.method=='dsf' and not weight and not coul_weight:continue
            if weight and r<pair.cutoff:
                value,force=pair.radial(r);energy+=weight*value;radial+=weight*force
            charge=state.charges[i]*state.charges[j]/self.dielectric
            if charge and r<self.coulomb_cutoff:
                weight=coul_weight;value,force=_gaussian(width,r)
                if self.method=='dsf':
                    edge,edge_force=_gaussian(width,self.coulomb_cutoff)
                    value=value-edge+(r-self.coulomb_cutoff)*edge_force;force-=edge_force
                    if weight!=1:
                        if not r:raise ValueError('DSF special-pair point correction is undefined at overlap')
                        value-=(1-weight)/r;force-=(1-weight)/r**2
                else:
                    other,other_force=_gaussian(self.alpha,r);switch,slope=_switch(r,self.coulomb_cutoff,self.coulomb_smooth)
                    value,force=(value-other)*switch,(force-other_force)*switch-(value-other)*slope
                    if weight!=1:
                        correction,correction_force=_gaussian(width,r)
                        value-=(1-weight)*correction;force-=(1-weight)*correction_force
                energy+=charge*value;radial+=charge*force
            if not r and radial:raise ValueError('MOF-FF radial force is undefined at overlapping centers')
            addition=tuple(radial*x/r if r else 0. for x in delta);energies.append(energy)
            if i!=j:
                for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('MOF-FF energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


class _CosineBuckLaw(_AngleLaw):
    def __init__(self,angles,k,m,phase,pairs):
        self.angles=HarmonicAngles(angles,1.,pi).angles
        _number(k,'MOF-FF angle strength');_number(phase,'MOF-FF phase')
        if isinstance(m,bool) or not isinstance(m,Integral) or not 0<m<=2147483647:raise ValueError('MOF-FF multiplicity must be a positive 32-bit integer')
        self.k,self.m,self.phase,self.pairs=float(k),int(m),float(phase),pairs

    def radial(self,c,s):
        if not self.k:return 0.,0.
        if not s:
            if self.phase%pi:raise ValueError('MOF-FF cosine phase has an undefined angular force at collinear arms')
            sign=1. if self.phase%(2*pi)==0 else -1.;parity=1. if c>0 or self.m%2==0 else -1.
            return self.k*(1+sign*parity),self.k*self.m*self.m*sign*(1 if c>0 else -parity)
        phase=self.m*atan2(s,c)-self.phase
        value=2*self.k*cos(phase/2)**2 if cos(phase)<0 else self.k*(1+cos(phase))
        return value,self.k*self.m*sin(phase)/s

    def _evaluate(self,state,tally):
        a=super()._evaluate(state,tally) if self.k else Evaluation(0.,((0.,)*3,)*len(state.ids));forces=[list(row) for row in a.forces];energy=a.energy;index={pid:i for i,pid in enumerate(state.ids)}
        for first,center,last in self.angles:
            if any(pid not in index for pid in (first,center,last)):raise ValueError('unknown MOF-FF angle particle ID')
            i,j,k=(index[pid] for pid in (first,center,last));pair=self.pairs.get((state.types[i],state.types[k]))
            if pair is None:raise ValueError('MOF-FF angle needs explicit endpoint type-pair parameters')
            pair=pair[0];left,right=state.displacement(i,j),state.displacement(k,j);delta=tuple(a-b for a,b in zip(left,right));r=hypot(*delta)
            if r>=pair.cutoff:continue
            value,radial=pair.radial(r);energy+=value
            if not r and radial:raise ValueError('MOF-FF endpoint radial force is undefined at overlap')
            addition=tuple(radial*x/r if r else 0. for x in delta)
            for axis,value in enumerate(addition):forces[i][axis]+=value;forces[k][axis]-=value
            if tally is not None:_add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('MOF-FF angle energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class CosineBuckinghamAngles(_Typed):
    """Coefficients (type,K,positive_integer_m,phase_radians), plus endpoint pairs."""
    angles: tuple
    coefficients: tuple
    pairs: tuple
    cutoff: float = 3.
    smooth: float = .9

    def __post_init__(self):
        _number(self.cutoff,'MOF-FF angle endpoint cutoff',positive=True)
        for name in ('cutoff','smooth'):
            _number(getattr(self,name),'MOF-FF angle '+name)
            object.__setattr__(self,name,float(getattr(self,name)))
        rows,parameters=_parameters(self.pairs,self.cutoff,self.smooth)
        topology,coefficients,terms=_typed_terms(self.angles,self.coefficients,3,lambda angles,k,m,phase:_CosineBuckLaw(angles,k,m,phase,parameters))
        coefficients=tuple((label,float(k),int(m),float(phase)) for label,k,m,phase in coefficients)
        object.__setattr__(self,'angles',topology);object.__setattr__(self,'coefficients',coefficients);object.__setattr__(self,'pairs',rows);object.__setattr__(self,'_terms',terms)
