"""Flow-aware deterministic and stochastic translational temperature controls."""

from dataclasses import dataclass,field,replace
from fractions import Fraction
from numbers import Integral

from .berendsen import BerendsenTemperature
from .cell_flow import CellFlow
from .canonical_rescale import CanonicalVelocityRescale
from .csld import CSLDTemperature
from .core import Cell,State,vector
from .flow_thermal import flow_velocity_bias
from .interactions import _number
from .temperature_rescale import TemperatureRescale


@dataclass(frozen=True)
class FlowTemperatureControl:
    """Apply a supported temperature control to motion relative to CellFlow.

    The embedded control supplies selection, target, cadence and response
    diagnostics. The flow supplies a current-cell streaming field; it does
    not actuate the cell unless also supplied as a separate cell operator.
    """
    control: object
    flow: object
    wrapped: bool = True
    origin_velocity: tuple = None
    step_offset: int = 0
    _controller: object = field(init=False,repr=False,compare=False)
    protocol_absolute_steps=True
    updates_velocities_at_end=True
    requires_end_step_dt=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        if type(self.control) not in (TemperatureRescale,BerendsenTemperature,CanonicalVelocityRescale,CSLDTemperature):raise ValueError('flow temperature control requires a supported rescaling or velocity-mixing temperature model')
        if not isinstance(self.flow,CellFlow):raise ValueError('flow temperature control requires a CellFlow model')
        if type(self.wrapped) is not bool:raise ValueError('flow temperature control wrapped must be a boolean')
        if isinstance(self.step_offset,bool) or not isinstance(self.step_offset,Integral) or self.step_offset<0:raise ValueError('flow temperature control step_offset must be a nonnegative integer')
        origin=None if self.origin_velocity is None else tuple(map(float,vector(self.origin_velocity)));offset=int(self.step_offset);object.__setattr__(self,'origin_velocity',origin);object.__setattr__(self,'step_offset',offset);object.__setattr__(self,'_controller',replace(self.control,step_offset=self.control.step_offset+offset))

    @property
    def particles(self):return self.control.particles

    @property
    def max_atoms(self):return self.control.max_atoms

    def _bias(self,state,ids):
        return flow_velocity_bias(state,self.flow,ids=ids,wrapped=self.wrapped,origin_velocity=self.origin_velocity,max_atoms=self.control.max_atoms)

    def response(self,state,dt=None):
        if not isinstance(state.cell,Cell):raise ValueError('flow temperature control requires a cell')
        _number(state.cell.volume,'flow temperature cell volume',positive=True)
        control=self._controller
        if type(control) in (CanonicalVelocityRescale,CSLDTemperature):
            result=control._response_bias(state,dt,bias_provider=self._bias)
        elif type(control) is BerendsenTemperature:
            _number(dt,'flow Berendsen timestep',positive=True);result=control._control._response_fraction(state,Fraction(float(dt))/Fraction(control.damping_time),bias_provider=self._bias)
        else:result=control._response_fraction(state,Fraction(control.fraction),bias_provider=self._bias)
        # Finite-particle checkpoints restore NumPy doubles. Keep end-step
        # velocity scalars consistent so kinetic reductions also resume exactly.
        prototype=state.masses[0] if state.masses else None;dtype=getattr(prototype,'dtype',None)
        if result.state is not state and getattr(dtype,'kind',None)=='f' and getattr(dtype,'itemsize',0)==8:
            scalar=type(prototype);current=replace(result.state,velocities=tuple(tuple(scalar(value) for value in row) for row in result.state.velocities));result=result._replace(state=current)
        return result

    def apply(self,state,*,dt=None):return self.response(state,dt).state

    def apply_arrays(self,positions,velocities,cell,step,*,masses=None,dt=None,types=None,charges=None):
        import numpy as np
        if masses is None:raise ValueError('flow temperature arrays require particle masses')
        mass=np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),));state=State(range(len(positions)),mass,positions,velocities,cell,step=step,types=types,charges=charges);result=self.apply(state,dt=dt)
        return velocities if result is state else np.asarray(result.velocities,dtype=float)

    def evaluate(self,state):
        if not isinstance(state.cell,Cell):raise ValueError('flow temperature control requires a cell')
        _number(state.cell.volume,'flow temperature cell volume',positive=True)
        return self._controller.evaluate(state)

    def evaluate_with_virial(self,state):
        if not isinstance(state.cell,Cell):raise ValueError('flow temperature control requires a cell')
        _number(state.cell.volume,'flow temperature cell volume',positive=True)
        return self._controller.evaluate_with_virial(state)
