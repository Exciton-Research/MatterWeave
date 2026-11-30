"""Nonlinear, shifted, generalized FENE and Gaussian effective bonds."""

from dataclasses import dataclass
from math import exp,expm1,fsum,isfinite,log,log1p,pi,sqrt

from .core import Evaluation
from .interactions import _number,_Typed,_typed_terms
from .potentials import HarmonicBonds,_VirialPotential
from .pressure import _add_outer


def repulsive_nm(r,depth,minimum,n,m):
    """Shifted generalized LJ core with a stable minimum and close powers."""
    if not depth or r>=minimum:return 0.,0.
    if not r:raise ValueError('generalized FENE repulsive cores overlap')
    n,m=max(n,m),min(n,m)
    length=log1p((minimum-r)/r) if r>=minimum/2 else log(minimum)-log(r)
    a,b=n*length,m*length
    difference=(n-m)*length;relative=expm1(difference)/difference if difference else 1.
    force=depth*n*m/r*exp(b)*length*relative
    if a<.05:
        total=.5;homogeneous=1.;power=1.;factorial=2.
        for j in range(1,32):
            power*=b;homogeneous=a*homogeneous+power;factorial*=j+2
            term=homogeneous/factorial;total+=term
            if abs(term)<1e-19*abs(total):break
        return depth*a*b*total,force
    energy=depth*(exp(b)*(m*length*relative-1)+1)
    return energy,force


class _BondLaw(_VirialPotential):
    def __init__(self,bonds,*parameters):
        self.bonds=HarmonicBonds(bonds,1.,1.).bonds
        count=6 if self.form=='fene_nm' else 2 if self.form=='gaussian' else 3
        if len(parameters)!=count:raise ValueError('invalid '+self.form+' bond coefficient count')
        if self.form=='gaussian':
            temperature,rows=parameters;_number(temperature,'Gaussian thermal energy',nonnegative=True)
            groups=[]
            for row in rows:
                if len(row)!=3:raise ValueError('Gaussian bond components require amplitude, width and center')
                a,w,r=row;_number(a,'Gaussian amplitude',positive=True);_number(w,'Gaussian width',positive=True)
                _number(r,'Gaussian center',nonnegative=True);groups.append(tuple(map(float,row)))
            if not groups:raise ValueError('Gaussian bonds need at least one component')
            self.parameters=(float(temperature),tuple(groups));return
        for value in parameters:_number(value,'bond coefficient')
        if self.form=='fene_nm':
            k,maximum,depth,minimum,n,m=parameters
            for value,name in ((k,'stiffness'),(maximum,'maximum'),(minimum,'core minimum'),(n,'power'),(m,'power')):
                _number(value,'generalized FENE '+name,positive=True)
            _number(depth,'generalized FENE well depth',nonnegative=True)
            if n==m:raise ValueError('generalized FENE powers must differ')
        elif self.form=='nonlinear':
            depth,length,extension=parameters
            _number(depth,'nonlinear well depth',nonnegative=True);_number(length,'nonlinear equilibrium length',nonnegative=True)
            _number(extension,'nonlinear maximum extension',positive=True)
        else:
            depth,length,cutoff=parameters
            _number(depth,'shifted harmonic well depth',nonnegative=True);_number(length,'shifted harmonic length',nonnegative=True)
            _number(cutoff,'shifted harmonic reference distance',positive=True)
            if cutoff==length:raise ValueError('shifted harmonic reference distance must differ from equilibrium length')
        self.parameters=tuple(map(float,parameters))

    def radial(self,r):
        if self.form=='fene_nm':
            k,maximum,depth,minimum,n,m=self.parameters;ratio=(r/maximum)**2
            if ratio>=1:raise ValueError('generalized FENE bond reached its maximum extension')
            energy=-.5*k*maximum**2*log1p(-ratio);force=-k*r/(1-ratio)
            core,repulsion=repulsive_nm(r,depth,minimum,n,m)
            return energy+core,force+repulsion
        if self.form=='nonlinear':
            depth,length,extension=self.parameters;difference=r-length;ratio=difference/extension
            if abs(ratio)>=1:raise ValueError('nonlinear bond reached its maximum deviation from equilibrium')
            denominator=(1-ratio)*(1+ratio)
            return depth*ratio*ratio/denominator,-2*depth*ratio/extension/denominator**2
        if self.form=='gaussian':
            temperature,groups=self.parameters
            if not temperature:return 0.,0.
            logs=[log(a)-log(w)-.5*log(pi/2)-2*((r-center)/w)**2 for a,w,center in groups]
            largest=max(logs);weights=[exp(v-largest) for v in logs];total=fsum(weights)
            energy=-temperature*(largest+log(total))
            force=-4*temperature*fsum(weight*(r-center)/w/w for weight,(a,w,center) in zip(weights,groups))/total
            return energy,force
        depth,length,cutoff=self.parameters
        if self.form=='shift_cut' and r>cutoff:return 0.,0.
        difference=r-length;reference=cutoff-length
        return depth*(difference/reference-1)*(difference/reference+1),-2*depth*difference/reference**2

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)};energies=[];forces=[[0.,0.,0.] for _ in state.ids]
        for first,second in self.bonds:
            try:i,j=index[first],index[second]
            except KeyError as exc:raise ValueError('unknown bond particle ID') from exc
            delta=state.displacement(i,j);r=sqrt(fsum(v*v for v in delta))
            try:energy,radial=self.radial(r)
            except (OverflowError,ZeroDivisionError) as exc:raise ValueError('bond energy or force exceeds the finite range') from exc
            if not r and radial:raise ValueError('bond force is undefined at overlapping centers')
            if not isfinite(energy) or not isfinite(radial):raise ValueError('bond energy or force exceeds the finite range')
            addition=tuple(radial*v/r if r else 0. for v in delta);energies.append(energy)
            for a,f in enumerate(addition):forces[i][a]+=f;forces[j][a]-=f
            if tally is not None:_add_outer(tally,delta,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(f) for row in forces for f in row):
            raise ValueError('bond energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


class _FENENM(_BondLaw):form='fene_nm'
class _Nonlinear(_BondLaw):form='nonlinear'
class _Shifted(_BondLaw):form='shift'
class _CutShifted(_BondLaw):form='shift_cut'
class _Gaussian(_BondLaw):form='gaussian'


class _TypedBonds(_Typed):
    def __post_init__(self):
        topology,coefficients,terms=_typed_terms(self.bonds,self.coefficients,2,self.law)
        if self.law is _Gaussian:
            coefficients=tuple((row[0],float(row[1]),tuple(tuple(map(float,g)) for g in row[2])) for row in coefficients)
        object.__setattr__(self,'bonds',topology);object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)


@dataclass(frozen=True)
class GeneralizedFENEBonds(_TypedBonds):
    """Coefficients (type,K,Rmax,E0,r_min,n,m); conservative shifted repulsive core."""
    bonds: tuple
    coefficients: tuple
    law=_FENENM


@dataclass(frozen=True)
class NonlinearBonds(_TypedBonds):
    """Coefficients (type,epsilon,r0,lambda), E=epsilon*dr^2/(lambda^2-dr^2)."""
    bonds: tuple
    coefficients: tuple
    law=_Nonlinear


@dataclass(frozen=True)
class ShiftedHarmonicBonds(_TypedBonds):
    """Coefficients (type,Umin,r0,r_ref), shifted harmonic at every distance."""
    bonds: tuple
    coefficients: tuple
    law=_Shifted


@dataclass(frozen=True)
class CutShiftedHarmonicBonds(_TypedBonds):
    """Coefficients (type,Umin,r0,rc), zero beyond rc, with retained topology."""
    bonds: tuple
    coefficients: tuple
    law=_CutShifted


@dataclass(frozen=True)
class GaussianBonds(_TypedBonds):
    """Coefficients (type,kBT,((A,width,center),...)); stable log-sum Gaussian energy."""
    bonds: tuple
    coefficients: tuple
    law=_Gaussian
