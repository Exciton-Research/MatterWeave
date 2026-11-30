"""Direct Ewald electrostatics with the finite source Slater charge kernel."""

from dataclasses import dataclass
from math import erfc,exp,fsum,log,pi,sqrt
from numbers import Integral

from .core import Evaluation
from .interactions import _number
from .mofff import MOFFFPairs,_gaussian
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .slater_coulomb import SlaterCoulomb
from .special_bonds import SpecialBonds,_pair_weight
from .special_radial import _normalize


@dataclass(frozen=True)
class SlaterEwald(_VirialPotential):
    """Point reciprocal/self/background sum plus finite Slater real-space kernel.

    Real energy is qi*qj/dielectric*(w*G_slater(r)-erf(alpha*r)/r),
    truncated at cutoff. G_slater is the full softened pair kernel, and
    w is the image-specific Coulomb molecular weight. The regular finite
    overlap is retained. This direct solver requires a fully periodic cell.
    """
    decay_length: float = 1.
    cutoff: float = 3.5
    alpha: float = .5
    kmax: int = 9
    dielectric: float = 1.
    neutralizing_background: bool = False
    search: str = 'auto'
    special_bonds: object = None
    uses_charges = True

    def __post_init__(self):
        for name in ('decay_length','cutoff','alpha','dielectric'):_number(getattr(self,name),'Slater Ewald '+name,positive=True)
        if isinstance(self.kmax,bool) or not isinstance(self.kmax,Integral) or self.kmax<1:raise ValueError('Slater Ewald kmax must be a positive integer')
        if type(self.neutralizing_background) is not bool:raise ValueError('neutralizing_background must be a boolean')
        if self.search not in ('auto','all','cell'):raise ValueError('Slater Ewald search must be auto, all or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):raise ValueError('Slater Ewald molecular weights require a SpecialBonds topology')
        _normalize(self,('decay_length','cutoff','alpha','dielectric'));object.__setattr__(self,'kmax',int(self.kmax))
        object.__setattr__(self,'_slater',SlaterCoulomb(self.decay_length,self.cutoff))

    _reciprocal=MOFFFPairs._reciprocal

    def _real(self,r,weight=1.):
        gaussian=_gaussian(self.alpha,r)
        if not weight:return -gaussian[0],-gaussian[1]
        x=r/self.decay_length;ar=self.alpha*r
        if not r or (x<.5 and ar<.5):
            e,f=self._slater.radial(r);return fsum((weight*e,-gaussian[0])),fsum((weight*f,-gaussian[1]))
        # The two full finite kernels both tend to 1/r. Evaluate their
        # complementary tails directly rather than subtracting that limit.
        screened=erfc(ar)/r;screened_force=(erfc(ar)+2*ar/sqrt(pi)*exp(-ar*ar))/r**2 if ar<28 else screened/r
        if x>400:correction,correction_force=0.,0.
        else:
            t=exp(-2*x);correction=(1+x)*t/r;correction_force=(1+2*x*(1+x))*t/r**2
        return fsum((screened,-weight*correction,-(1-weight)/r)),fsum((screened_force,-weight*correction_force,-(1-weight)/r**2))

    def _evaluate(self,state,tally):
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        forces=[[0.,0.,0.] for _ in state.ids];energies=[self._reciprocal(state,forces,tally)]
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff,self.search):
            charge=state.charges[i]*state.charges[j]/self.dielectric
            if not charge:continue
            r=sqrt(squared);weight=_pair_weight(state,self.special_bonds,i,j,delta,coul=True);energy,radial=self._real(r,weight)
            energies.append(charge*energy);addition=tuple(charge*radial*d/r if r else 0. for d in delta)
            if i!=j:
                for axis,x in enumerate(addition):forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:_add_outer(tally,delta,addition)
        return Evaluation(fsum(energies),tuple(map(tuple,forces)))
