"""Absolute-step activation paths for explicit alchemical pair compositions."""

from bisect import bisect_right
from dataclasses import dataclass,replace
from fractions import Fraction
from numbers import Integral

from .charge_sites import TIP4PCharges
from .gapsys_coulomb import GapsysCoulomb
from .gapsys_lj import GapsysLennardJones,GapsysClass2LennardJones
from .interactions import _number
from .periodic_images import PeriodicImages
from .potentials import _VirialPotential
from .radial_mixture import RadialMixture
from .softcore_charmm import SoftCoreCharmmLennardJones
from .softcore_class2 import SoftCoreClass2LennardJones
from .softcore_coulomb import SoftCoreCoulomb
from .softcore_ewald_real import SoftCoreEwaldReal
from .softcore_lj import SoftCoreLennardJones
from .softcore_numpy import NumpySoftCoreLennardJones
from .softcore_morse import SoftCoreMorse


_MODELS=(SoftCoreCharmmLennardJones,SoftCoreClass2LennardJones,SoftCoreLennardJones,NumpySoftCoreLennardJones,
    SoftCoreCoulomb,SoftCoreEwaldReal,SoftCoreMorse,GapsysCoulomb,
    GapsysLennardJones,GapsysClass2LennardJones)


def _step(value,name):
    if isinstance(value,bool) or not isinstance(value,Integral) or not 0<=value<=2**63-1:
        raise ValueError(name+' must be a nonnegative 64-bit integer')
    return int(value)


def _supported(model):
    if type(model) in _MODELS:return True
    if type(model) is TIP4PCharges:return _supported(model.electrostatics)
    if type(model) is PeriodicImages:return _supported(model.pair)
    if type(model) is RadialMixture:return all(type(row[2]) in _MODELS for row in model.pairs)
    return False


def _activate(model,value):
    if type(model) is TIP4PCharges:return replace(model,electrostatics=_activate(model.electrostatics,value))
    if type(model) is PeriodicImages:return replace(model,pair=_activate(model.pair,value))
    if type(model) is RadialMixture:return replace(model,pairs=tuple((a,b,replace(child,activation=value)) for a,b,child in model.pairs))
    return replace(model,activation=value)


@dataclass(frozen=True)
class ActivationSchedule(_VirialPotential):
    """Piecewise linear activation, sampled on an absolute-step update grid.

    points contains (step,activation), starting at step zero. every=0
    holds the initial value forever; after delays positive update multiples
    by one step, as for source fix adapt/fep after yes.
    """
    model: object
    points: tuple
    every: int = 1
    after: bool = False
    step_offset: int = 0
    protocol_absolute_steps=True

    def __post_init__(self):
        if not _supported(self.model):raise ValueError('activation schedules require supported soft-core/Gapsys kernels or explicit typed, image or TIP4P compositions')
        every=_step(self.every,'activation update interval');offset=_step(self.step_offset,'activation step offset')
        if type(self.after) is not bool:raise ValueError('activation after must be Boolean')
        rows=[]
        try:source=iter(self.points)
        except TypeError as exc:raise ValueError('activation points require a sequence of step/value rows') from exc
        for row in source:
            if len(rows)>=65536:raise ValueError('activation points exceed 65536')
            if not isinstance(row,(list,tuple)) or len(row)!=2:raise ValueError('activation points require step and value')
            step=_step(row[0],'activation point step');value=row[1];_number(value,'scheduled activation',nonnegative=True)
            if value>1:raise ValueError('scheduled activation must be between zero and one')
            if rows and step<=rows[-1][0]:raise ValueError('activation point steps must increase strictly')
            rows.append((step,float(value)))
        if not rows or rows[0][0]!=0:raise ValueError('activation points must start at step zero')
        object.__setattr__(self,'points',tuple(rows));object.__setattr__(self,'every',every);object.__setattr__(self,'step_offset',offset)

    @property
    def uses_charges(self):return getattr(self.model,'uses_charges',False)

    @property
    def cutoff(self):return getattr(self.model,'cutoff',None)

    def activation_at(self,step):
        absolute=_step(_step(step,'activation observation step')+self.step_offset,'absolute activation step');every=self.every
        if not every:sample=0
        elif self.after and every>1:sample=((absolute-1)//every)*every+1 if absolute>every else 0
        else:sample=absolute//every*every
        index=bisect_right(self.points,(sample,2.))-1
        if index==len(self.points)-1:return self.points[index][1]
        first,left=self.points[index];last,right=self.points[index+1];return float(Fraction(left)+(Fraction(right)-Fraction(left))*Fraction(sample-first,last-first))

    def model_at(self,step):return _activate(self.model,self.activation_at(step))

    def _evaluate(self,state,tally):
        model=self.model_at(state.step);result=model.evaluate(state) if tally is None else model.evaluate_with_virial(state)
        if tally is not None:
            for k,value in enumerate(result.virial):tally[k]+=value
        return result
