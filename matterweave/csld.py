"""CSLD normalized Gaussian velocity mixing with retained thermal bias."""

from dataclasses import dataclass,replace
from fractions import Fraction
from random import Random
from typing import NamedTuple

from .canonical_rescale import CanonicalVelocityRescale,_decay,_root,_velocity
from .interactions import _number
from .kinetic_analysis import kinetic_analysis
from .region_kinetics import region_particle_ids


class CSLDResponse(NamedTuple):
    state: object
    applied: bool
    target: object
    carry_factor: float
    noise_factor: float
    before: object
    after: object
    energy_removed: float
    noise_energy: object


@dataclass(frozen=True)
class CSLDTemperature(CanonicalVelocityRescale):
    """Mix old thermal velocity with normalized mass-metric Gaussian noise.

    Unlike CSVR, this operation can heat initially stationary particles.
    Its noise is normalized per action, matching the source CSLD convention.
    """

    def response(self,state,dt):return self._response_bias(state,dt)

    def _response_bias(self,state,dt,*,bias_provider=None):
        _number(dt,'CSLD timestep',positive=True);ids=self._control._selector._selection(state)
        if self.region is not None and ids:ids=region_particle_ids(state,self.region,ids=ids,step=state.step+self.step_offset,max_atoms=self.max_atoms)
        options=dict(ids=ids,axes=self.axes,remove_com=self.remove_com,extra_dof=self.extra_dof,boltzmann=self.boltzmann,max_atoms=self.max_atoms)
        noise_options=options.copy()
        if bias_provider is not None:options['bias']=bias_provider(state,ids)
        before=kinetic_analysis(state,**options)
        if before.degrees_of_freedom<1:return CSLDResponse(state,False,None,1.,0.,before,before,0.,None)
        target=self.target(state.step+self.step_offset);rng=Random('matterweave-csld/'+str(self.seed)+'/'+str(state.step+self.step_offset));selected=set(before.ids);noise=[(0.,)*3]*len(state.ids)
        for i,pid in enumerate(state.ids):
            if pid in selected:
                root_mass=Fraction(_root(Fraction(float(state.masses[i]))));noise[i]=tuple(_velocity(Fraction(rng.gauss(0.,1.))/root_mass) for _ in range(3))
        drawn=kinetic_analysis(replace(state,velocities=noise),**noise_options)
        if not drawn.energy:raise ValueError('CSLD thermal noise has zero resolvable energy')
        carry,_unused=_decay(Fraction(float(dt))/Fraction(self.damping_time));thermal=1-carry*carry;carry_factor=float(carry);noise_factor=_root(thermal*Fraction(before.degrees_of_freedom)*Fraction(self.boltzmann)*Fraction(target)/(2*Fraction(drawn.energy)));center=before.center_velocity if self.remove_com else (0.,)*3;velocities=list(state.velocities)
        for i,pid in enumerate(state.ids):
            if pid in selected:
                prescribed=options['bias'][i] if bias_provider is not None else (0.,)*3
                velocities[i]=tuple(_velocity(Fraction(float(b))+Fraction(float(c))+carry*Fraction(float(old))+Fraction(noise_factor)*Fraction(float(new))) if active else value for value,old,new,c,b,active in zip(state.velocities[i],before.thermal_velocities[i],drawn.thermal_velocities[i],center,prescribed,self.axes))
        current=replace(state,velocities=velocities);after=kinetic_analysis(current,**options);return CSLDResponse(current,True,target,carry_factor,noise_factor,before,after,before.energy-after.energy,drawn.energy)
