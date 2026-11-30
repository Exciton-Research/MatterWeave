"""Current-step Berendsen translational temperature coupling with retained bias."""

from dataclasses import dataclass,field
from fractions import Fraction

from .core import State
from .interactions import _number
from .temperature_rescale import TemperatureRescale


@dataclass(frozen=True)
class BerendsenTemperature:
    """Relax T by T_new=T+(dt/damping_time)*(target-T) after each step.

    Bias, targets and per-action energy diagnostics follow TemperatureRescale.
    A negative effective temperature is rejected before changing velocities.
    """
    temperature: object
    damping_time: float
    final_temperature: float = None
    ramp_steps: int = None
    start_step: int = 0
    particles: tuple = None
    region: object = None
    axes: tuple = (True,True,True)
    remove_com: bool = False
    extra_dof: float = 3.
    boltzmann: float = 1.
    parameters: tuple = ()
    max_atoms: int = 1000000
    step_offset: int = 0
    _control: object = field(init=False,repr=False,compare=False)
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    requires_end_step_dt=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        _number(self.damping_time,'Berendsen damping time',positive=True)
        control=TemperatureRescale(self.temperature,final_temperature=self.final_temperature,
            ramp_steps=self.ramp_steps,start_step=self.start_step,particles=self.particles,
            region=self.region,axes=self.axes,remove_com=self.remove_com,extra_dof=self.extra_dof,
            boltzmann=self.boltzmann,parameters=self.parameters,max_atoms=self.max_atoms,
            step_offset=self.step_offset)
        for name in ('temperature','final_temperature','ramp_steps','start_step','particles','region','axes','remove_com','extra_dof','boltzmann','parameters','max_atoms','step_offset'):object.__setattr__(self,name,getattr(control,name))
        object.__setattr__(self,'damping_time',float(self.damping_time));object.__setattr__(self,'_control',control)

    def target(self,step):return self._control.target(step)

    def response(self,state,dt):
        _number(dt,'Berendsen timestep',positive=True)
        return self._control._response_fraction(state,Fraction(float(dt))/Fraction(self.damping_time))

    def apply(self,state,*,dt):return self.response(state,dt).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None,dt,types=None,charges=None):
        import numpy as np
        if masses is None:raise ValueError('Berendsen arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step,types=types,charges=charges);result=self.apply(state,dt=dt)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):return self._control.evaluate(state)

    def evaluate_with_virial(self,state):return self._control.evaluate_with_virial(state)
