"""Distance-dependent dielectric correction for implicit-solvent charge pairs."""

from dataclasses import dataclass
from math import exp,isfinite,log

from .interactions import _number,_RadialPair
from .special_radial import _log_plus,_from_log


_CONTACT=5.2


@dataclass(frozen=True)
class DielectricCorrection(_RadialPair):
    """q_i*q_j/(dielectric*r)*(bulk/epsilon_D(r)-1).

    epsilon_D connects contact-side 5.2 to bulk with a tanh profile centered
    at center, with positive width. This is a correction, not full Coulomb.
    """
    bulk: float = 78.
    center: float = 1.375
    width: float = .112
    cutoff: float = 3.5
    dielectric: float = 1.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True
    coulomb_weights = True
    variable_inputs = True

    def __post_init__(self):
        self._validate()
        for name in ('bulk','width','dielectric'):_number(getattr(self,name),'dielectric correction '+name,positive=True)
        _number(self.center,'dielectric profile center')
        for name in ('bulk','center','width','cutoff','dielectric'):object.__setattr__(self,name,float(getattr(self,name)))
        object.__setattr__(self,'_log_bulk',log(self.bulk));object.__setattr__(self,'_log_width',log(self.width))
        difference=self.bulk-_CONTACT
        object.__setattr__(self,'_sign',1 if difference>0 else -1 if difference<0 else 0)
        object.__setattr__(self,'_log_difference',log(abs(difference)) if difference else float('-inf'))

    def _argument(self,r):
        gap=r-self.center
        # A difference of large opposite-sign lengths can overflow although
        # their ratio to a similarly large width is ordinary and finite.
        scaled=gap/self.width if isfinite(gap) else r/self.width-self.center/self.width
        return 2*scaled

    def permittivity(self,r):
        _number(r,'dielectric profile distance',nonnegative=True);r=float(r);z=self._argument(r)
        if z>=0:
            t=exp(-z);return (self.bulk+_CONTACT*t)/(1+t)
        t=exp(z);return (_CONTACT+self.bulk*t)/(1+t)

    def _kernel(self,r,charge_log=0.,charge_sign=1):
        if not self._sign or not charge_sign:return 0.,0.
        _number(r,'dielectric correction distance',positive=True);r=float(r);z=self._argument(r)
        if z==float('inf'):return 0.,0.
        component=self._log_bulk+z;denominator=_log_plus(log(_CONTACT),component)
        probability=component-denominator;lr=log(r)
        energy=self._log_difference-denominator-log(self.dielectric)-lr+charge_log
        force=energy+_log_plus(-lr,log(2.)-self._log_width+probability)
        sign=self._sign*charge_sign
        return _from_log(sign,energy),_from_log(sign,force)

    def radial(self,r):return self._kernel(r)

    def _particle_radial(self,state,i,j,r):
        first,second=state.charges[i],state.charges[j]
        if not first or not second:return 0.,0.
        sign=1 if (first>0)==(second>0) else -1
        return self._kernel(r,log(abs(first))+log(abs(second)),sign)

    def _particle_cutoff(self,state,i,j):return self._particle_radial(state,i,j,self.cutoff)
