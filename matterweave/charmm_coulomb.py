"""CHARMM switched explicit/implicit charges and conservative implicit 1-4s."""

from dataclasses import dataclass
from math import fsum,isfinite

from .charmm import CharmmDihedrals
from .charmm_force_switch import _moment
from .interactions import _number,_RadialPair


@dataclass(frozen=True)
class CharmmCoulomb(_RadialPair):
    """Source CHARMM charge forces, with their conservative cutoff energy.

    Explicit charges integrate S(r)/r^2. Implicit solvent uses the source
    energy S(r)/r^2 and its full derivative, including the switching term.
    """
    inner: float = 8.
    cutoff: float = 10.
    dielectric: float = 1.
    implicit: bool = False
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True
    coulomb_weights = True
    variable_inputs = True

    def __post_init__(self):
        self._validate();_number(self.inner,'CHARMM Coulomb inner cutoff',nonnegative=True)
        _number(self.dielectric,'CHARMM dielectric',positive=True)
        if type(self.implicit) is not bool:raise ValueError('CHARMM implicit must be a boolean')
        if self.inner>=self.cutoff:raise ValueError('CHARMM Coulomb inner cutoff must be below outer cutoff')
        gap=((self.cutoff-self.inner)/self.cutoff)*(1.+self.inner/self.cutoff)
        if not gap>0.:raise ValueError('CHARMM Coulomb switch interval must be positive')
        object.__setattr__(self,'_gap',gap)
        object.__setattr__(self,'_inner_energy',self._explicit_energy(self.inner) if self.inner and not self.implicit else 0.)

    def _explicit_energy(self,r):
        ratio=r/self.cutoff;gap=self._gap
        if ratio<.5:
            # Direct r avoids losing 1-r/rc when r/rc is tiny. This branch
            # has gap > 3/4 and no narrow-window cancellation.
            coefficients=(-2.+3*gap,6.-6*gap,-6.+3*gap,2.)
            return fsum((coefficients[0]*(1.-ratio)/r,coefficients[1]*(1.-ratio)/self.cutoff,
                coefficients[2]*(1.-ratio**3)/(3*self.cutoff),coefficients[3]*(1.-ratio**5)/(5*self.cutoff)))/gap**3
        return _moment((self.cutoff-r)/self.cutoff,gap,2)/self.cutoff

    def radial(self,r):
        if r<=0.:raise ValueError('CHARMM charged centers must have positive separation')
        if r>=self.cutoff:return 0.,0.
        if r<=self.inner:
            if self.implicit:energy=1./r/r;force=2.*energy/r
            else:energy=self._inner_energy+((self.inner-r)/self.inner)/r;force=1./r/r
        else:
            ratio=r/self.cutoff;y=((self.cutoff-r)/self.cutoff)*(1.+ratio)/self._gap
            switch=y*y*(3.-2*y)
            if self.implicit:
                energy=switch/r/r
                slope=-12*ratio*y*(1.-y)/(self.cutoff*self._gap)
                force=(2*switch/r-slope)/r/r
            else:energy=self._explicit_energy(r);force=switch/r/r
        energy/=self.dielectric;force/=self.dielectric
        if not isfinite(energy) or not isfinite(force):raise ValueError('CHARMM Coulomb energy or force exceeds the finite range')
        return energy,force

    def _particle_radial(self,state,i,j,r):
        charge=state.charges[i]*state.charges[j]
        if not charge:return 0.,0.
        energy,force=self.radial(r)
        return charge*energy,charge*force


@dataclass(frozen=True)
class CharmmImplicitDihedrals(CharmmDihedrals):
    """Implicit CHARMM 1-4 charge forces with E=q_i*q_j/(2*dielectric*r^2).

    The source torsion uses half the derivative of its reported q_i*q_j/r^2
    energy. Integrating that actual force supplies the conservative half.
    """
    def _charge14(self,charge,radius,squared):
        energy=.5*charge/(self.dielectric*squared)
        return energy,2.*energy/squared
