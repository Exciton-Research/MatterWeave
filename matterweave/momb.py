"""Morse and damped Grimme dispersion pair law from the MOMB force field."""

from dataclasses import dataclass
from math import exp,isfinite,log

from .fluid_radial import Pedone,_term
from .interactions import _number,_RadialPair
from .special_radial import _log_plus,_log_abs_expm1,_signed_plus,_from_log,_normalize


@dataclass(frozen=True)
class MOMB(_RadialPair):
    """Morse(depth,alpha,length)-scale*dispersion/r^6/(1+exp(-damping*(r/radius-1)))."""
    depth: float = .2
    alpha: float = 2.
    length: float = 1.1
    dispersion: float = .1
    radius: float = 1.5
    cutoff: float = 3.5
    scale: float = .75
    damping: float = 20.
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        for name in ('depth','alpha','dispersion','scale','damping'):_number(getattr(self,name),'MOMB '+name,nonnegative=True)
        _number(self.radius,'MOMB dispersion radius',positive=True);_number(self.length,'MOMB Morse length')
        _normalize(self,('depth','alpha','length','dispersion','radius','cutoff','scale','damping'))
        object.__setattr__(self,'_morse',Pedone(self.depth,self.alpha,self.length,0.,self.cutoff))

    def radial(self,r):
        _number(r,'MOMB pair distance',nonnegative=True);r=float(r);e,f=self._morse.radial(r)
        if not self.dispersion or not self.scale:return e,f
        _number(r,'MOMB dispersion distance',positive=True);lr=log(r)
        if self.damping:
            ld=log(self.damping);ratio=r/self.radius
            if isfinite(ratio):
                gap=(r-self.radius)/self.radius if .5<ratio<1.5 else ratio-1.
                argument=self.damping*gap
            else:
                try:argument=exp(ld+lr-log(self.radius))-self.damping
                except OverflowError:argument=float('inf')
            log_profile=-_log_plus(0.,-argument)
            log_derivative=(ld+lr-log(self.radius)-_log_plus(0.,argument)) if isfinite(argument) else float('-inf')
        else:log_profile=-log(2.);log_derivative=float('-inf')
        magnitude=log(self.scale)+log(self.dispersion)-6*lr+log_profile
        sign,remainder=_log_abs_expm1(log_derivative-log(6.))
        energy=_signed_plus(*_term(e),-1,magnitude);force=_signed_plus(*_term(f),sign,magnitude-lr+log(6.)+remainder)
        return _from_log(*energy),_from_log(*force)
