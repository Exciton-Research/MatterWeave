"""CHARMM force switching with an energy integrated from the actual force."""

from dataclasses import dataclass
from math import expm1,fsum,log1p,sqrt

from .charmm import CharmmDihedrals,CharmmLennardJones
from .core import Evaluation
from .electrostatics import _add_pair
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


def _moment(z,gap,power):
    """Integral of t**(-power)*S(t*t), from 1-z to one.

    Near the outer edge integrate the convergent series in 1-t. This
    preserves the cubic vanishing of energy and narrow switching windows.
    Elsewhere the finite power/logarithm primitive is well conditioned.
    """
    if z==0.:return 0.
    if z < .05:
        weights=(12.*gap,(-12.*gap-16.)*z,(3.*gap+24.)*z*z,-12.*z**3,2.*z**4)
        moments=[1./(k+1) for k in range(2,7)]
        term=1.
        for n in range(1,65):
            term*=z*(power+n-1)/n
            for k in range(5):moments[k]+=term/(n+k+3)
            if term < 1e-20:break
        return (z/gap)**3*fsum(a*b for a,b in zip(weights,moments))
    logarithm=log1p(-z)
    coefficients=(-2.+3.*gap,6.-6.*gap,-6.+3.*gap,2.)
    terms=[]
    for k,coefficient in enumerate(coefficients):
        exponent=1-power+2*k
        integral=-expm1(exponent*logarithm)/exponent if exponent else -logarithm
        terms.append(coefficient*integral)
    return fsum(terms)/gap**3


@dataclass(frozen=True)
class CharmmForceSwitch(CharmmLennardJones):
    """CHARMM LJ force switch, with a conservative zero-at-cutoff energy.

    The pinned LAMMPS source multiplies its LJ force by the ordinary
    squared-distance switch, but reports a different energy primitive.
    This model retains that force and integrates it, including its log term.
    """
    def __post_init__(self):
        super().__post_init__()
        _number(self.inner,'CHARMM force-switch inner cutoff',positive=True)
        gap=((self.cutoff-self.inner)/self.cutoff)*(1.+self.inner/self.cutoff)
        if not gap > 0.:raise ValueError('CHARMM force-switch interval must be positive')
        z=(self.cutoff-self.inner)/self.cutoff
        object.__setattr__(self,'_gap',gap)
        object.__setattr__(self,'_inner_moments',(_moment(z,gap,13),_moment(z,gap,7)))

    def _integral_energy(self,epsilon,sigma_squared,moments):
        q=(sigma_squared/(self.cutoff*self.cutoff))**3
        return 48.*epsilon*q*q*moments[0]-24.*epsilon*q*moments[1]

    def _radial(self,squared,epsilon,sigma_squared):
        if squared >= self.cutoff**2:return 0.,0.
        radius=sqrt(squared)
        q=(sigma_squared/squared)**3
        scale=24.*epsilon*q*(2.*q-1.)/squared
        if radius > self.inner:
            z=(self.cutoff-radius)/self.cutoff
            energy=self._integral_energy(epsilon,sigma_squared,(_moment(z,self._gap,13),_moment(z,self._gap,7)))
            y=((self.cutoff-radius)/self.cutoff)*(1.+radius/self.cutoff)/self._gap
            return energy,scale*y*y*(3.-2.*y)
        # Preserve accuracy when approaching the inner edge from below.
        q_inner=(sigma_squared/(self.inner*self.inner))**3
        logarithm=log1p((squared-self.inner*self.inner)/(self.inner*self.inner))
        difference=4.*epsilon*(q_inner*q_inner*expm1(-6.*logarithm)-q_inner*expm1(-3.*logarithm))
        return self._integral_energy(epsilon,sigma_squared,self._inner_moments)+difference,scale

    def _evaluate(self,state,tally):
        self._ordinary._check_types(state.types)
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        return self._scalar(state,tally)


@dataclass(frozen=True)
class CoulombShiftedForce(_VirialPotential):
    """Pair-only Coulomb force shift, including exact molecular/image weights."""
    cutoff: float = 10.
    dielectric: float = 1.
    special_bonds: object = None
    uses_charges = True

    def __post_init__(self):
        _number(self.cutoff,'shifted Coulomb cutoff',positive=True)
        _number(self.dielectric,'dielectric',positive=True)
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('shifted Coulomb special_bonds requires a SpecialBonds topology')

    def _evaluate(self,state,tally):
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        energy=0.;forces=[[0.,0.,0.] for _ in state.ids]
        rc=self.cutoff
        for i,j,delta,squared in neighbor_pairs(state,rc):
            weight=_pair_weight(state,self.special_bonds,i,j,delta,coul=True)
            charge=weight*state.charges[i]*state.charges[j]/self.dielectric
            if charge==0.:continue
            r=sqrt(squared)
            if not r:raise ValueError('charged particles overlap')
            distance=rc-r
            energy+=charge*distance*distance/(r*rc*rc)
            radial=charge*distance*(rc+r)/(squared*rc*rc)
            _add_pair(forces,tally,i,j,delta,radial)
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class CharmmForceSwitchDihedrals(CharmmDihedrals):
    """CHARMMFSW torsions and uncut 1-4 forces with their source energy offsets.

    Set coulomb_cutoff for short-range CHARMM force-shifted 1-4 charges;
    None retains bare 1-4 Coulomb for composition with Ewald/PPPM.
    The source intentionally leaves 1-4 LJ forces unswitched at any distance.
    """
    inner: float = 8.
    cutoff: float = 10.
    coulomb_cutoff: float = None

    def __post_init__(self):
        super().__post_init__()
        _number(self.inner,'CHARMM 1-4 inner cutoff',positive=True)
        _number(self.cutoff,'CHARMM 1-4 outer cutoff',positive=True)
        if self.inner >= self.cutoff:raise ValueError('CHARMM 1-4 inner cutoff must be smaller than outer cutoff')
        if self.coulomb_cutoff is not None:_number(self.coulomb_cutoff,'CHARMM 1-4 Coulomb cutoff',positive=True)

    def _evaluate(self,state,tally):
        result=super()._evaluate(state,tally)
        energy=result.energy;forces=[list(row) for row in result.forces]
        index={pid:i for i,pid in enumerate(state.ids)}
        for a,middle1,middle2,b,label in self.dihedrals:
            weight=self._params[label][3]
            if not weight:continue
            i,j=index[a],index[b]
            if self._pair is not None:
                epsilon,sigma_squared,_,_=self._pair._fourteen._parameters[state.types[i],state.types[j]]
                if epsilon:
                    q=sigma_squared/(self.inner*self.cutoff)
                    energy+=weight*4.*epsilon*(q**3-q**6)
            if self.coulomb_cutoff is not None:
                charge=weight*state.charges[i]*state.charges[j]/self.dielectric
                if not charge:continue
                m,n=index[middle1],index[middle2]
                left,axis,right=state.displacement(i,m),state.displacement(n,m),state.displacement(j,n)
                delta=tuple(a-b-c for a,b,c in zip(left,axis,right));r=sqrt(sum(d*d for d in delta))
                rc=self.coulomb_cutoff
                energy+=charge*(r/(rc*rc)-2./rc)
                addition=tuple(-charge*d/(rc*rc*r) for d in delta)
                for k in range(3):forces[i][k]+=addition[k];forces[j][k]-=addition[k]
                if tally is not None:_add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))
