"""Global-pressure Berendsen cell relaxation with retained integration force phase."""

from dataclasses import dataclass,replace
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

from .core import Cell,Evaluation
from .fast_forward_langevin import _finite
from .interactions import _number
from .structure import _positive_integer
from .zero_pair import _root


class BerendsenPressureResponse(NamedTuple):
    state: object
    pressure: tuple
    coupled_pressure: tuple
    target: tuple
    dilation: tuple


@dataclass(frozen=True)
class BerendsenPressure:
    """Relax selected orthogonal cell lengths after ordinary integration.

    Each active length is multiplied by
    [1+dt*(P_current-P_target)/(damping_time*modulus)]**(1/3).
    Velocity and particle shape are retained. Force/energy/virial caches
    remain those evaluated before cell remapping, following the source fix.
    """
    pressure: float
    damping_time: float
    modulus: float = 10.
    axes: tuple = ('x','y','z')
    couple: str = 'xyz'
    axis_controls: tuple = ()
    final_pressure: float = None
    ramp_steps: int = None
    start_step: int = 0
    dilate_particles: tuple = None
    max_atoms: int = 1000000
    step_offset: int = 0
    protocol_absolute_steps=True
    updates_cell_at_end=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        for name in ('pressure','damping_time','modulus'):_number(getattr(self,name),'Berendsen '+name,positive=name!='pressure');object.__setattr__(self,name,float(getattr(self,name)))
        if self.final_pressure is not None:_number(self.final_pressure,'Berendsen final pressure');object.__setattr__(self,'final_pressure',float(self.final_pressure))
        if any(type(v) is not int or v<0 for v in (self.start_step,self.step_offset)):raise ValueError('Berendsen pressure clocks require nonnegative integers')
        try:axes=tuple(self.axes)
        except TypeError as exc:raise ValueError('Berendsen pressure axes must select x,y,z') from exc
        if not axes or any(a not in ('x','y','z') for a in axes) or len(set(axes))!=len(axes):raise ValueError('Berendsen pressure axes must be distinct x,y,z')
        axes=tuple(a for a in ('x','y','z') if a in axes)
        if self.couple not in ('none','xyz','xy','xz','yz') or self.couple!='none' and not set(self.couple)<=set(axes):raise ValueError('Berendsen coupled axes must all be active')
        try:controls=tuple(tuple(row) for row in self.axis_controls)
        except TypeError as exc:raise ValueError('Berendsen axis_controls require axis,initial,final,damping rows') from exc
        normalized=[];seen=set()
        for row in controls:
            if len(row)!=4 or row[0] not in axes or row[0] in seen:raise ValueError('Berendsen axis_controls must cover distinct active axes')
            axis,first,last,damping=row
            for value,label in ((first,'initial pressure'),(last,'final pressure'),(damping,'axis damping')):_number(value,'Berendsen '+label,positive=label=='axis damping')
            normalized.append((axis,float(first),float(last),float(damping)));seen.add(axis)
        if controls and seen!=set(axes):raise ValueError('Berendsen axis_controls must cover every active axis')
        has_ramp=self.final_pressure is not None or any(first!=last for _,first,last,_ in normalized)
        if has_ramp!=(self.ramp_steps is not None) or self.ramp_steps is not None and (type(self.ramp_steps) is not int or self.ramp_steps<1):raise ValueError('Berendsen pressure ramps require final targets and positive ramp_steps')
        settings={a:(self.pressure,self.pressure if self.final_pressure is None else self.final_pressure,self.damping_time) for a in axes};settings.update({a:(first,last,damping) for a,first,last,damping in normalized})
        if self.couple!='none' and len({settings[a] for a in self.couple})!=1:raise ValueError('Berendsen coupled targets and damping times must match')
        limit=_positive_integer(self.max_atoms,'max_atoms');selected=self.dilate_particles
        if selected is not None:
            try:selected=tuple(selected)
            except TypeError as exc:raise ValueError('Berendsen dilate_particles requires known particle IDs') from exc
            if len(selected)>limit or any(isinstance(v,bool) or not isinstance(v,Integral) for v in selected) or len(set(selected))!=len(selected):raise ValueError('Berendsen dilate_particles requires distinct integer IDs within max_atoms')
            selected=tuple(sorted(map(int,selected)))
        object.__setattr__(self,'axes',axes);object.__setattr__(self,'axis_controls',tuple(sorted(normalized)));object.__setattr__(self,'dilate_particles',selected);object.__setattr__(self,'max_atoms',limit)

    def _validate(self,state):
        if not isinstance(state.cell,Cell) or any(state.cell.tilts):raise ValueError('Berendsen pressure requires an orthogonal cell')
        _number(state.cell.volume,'Berendsen cell volume',positive=True)
        if any(not state.cell.periodic['xyz'.index(axis)] for axis in self.axes):raise ValueError('Berendsen pressure controls require periodic axes')
        if len(state.ids)>self.max_atoms:raise ValueError('Berendsen pressure owners exceed max_atoms')
        if self.dilate_particles is not None and set(self.dilate_particles)-set(state.ids):raise ValueError('Berendsen dilation selection contains missing IDs')
        if type(state.step) is not int or state.step<0:raise ValueError('Berendsen pressure requires a nonnegative integer step')

    def _targets(self,step):
        if type(step) is not int or step<0:raise ValueError('Berendsen target step must be nonnegative')
        elapsed=max(0,step+self.step_offset-self.start_step);fraction=Fraction(min(elapsed,self.ramp_steps),self.ramp_steps) if self.ramp_steps is not None else Fraction(0);settings={a:(self.pressure,self.pressure if self.final_pressure is None else self.final_pressure,self.damping_time) for a in self.axes};settings.update({a:(first,last,damping) for a,first,last,damping in self.axis_controls});targets=[];damping=[]
        for axis in 'xyz':
            first,last,period=settings.get(axis,(self.pressure,self.pressure,self.damping_time));targets.append(Fraction(first)*(1-fraction)+Fraction(last)*fraction);damping.append(Fraction(period))
        return tuple(targets),tuple(damping)

    def target(self,step):return tuple(_finite(v,'Berendsen pressure target') for v in self._targets(step)[0])

    def response(self,state,evaluation,dt):
        self._validate(state);_number(dt,'Berendsen timestep',positive=True)
        if evaluation.virial is None or len(evaluation.virial)!=6:raise ValueError('Berendsen pressure requires the cached integration virial')
        volume=Fraction(1)
        for length in state.cell.lengths:volume*=Fraction(length)
        pressure=tuple((Fraction(evaluation.virial[k])+sum((Fraction(m)*Fraction(v[k])**2 for m,v in zip(state.masses,state.velocities)),Fraction(0)))/volume for k in range(3));coupled=list(pressure)
        if self.couple!='none':
            indices=tuple('xyz'.index(a) for a in self.couple);mean=sum((pressure[i] for i in indices),Fraction(0))/len(indices)
            for i in indices:coupled[i]=mean
        target,damping=self._targets(state.step);dilation=[];increments=[]
        for i,axis in enumerate('xyz'):
            factor=Fraction(1)+Fraction(float(dt))*(coupled[i]-target[i])/(damping[i]*Fraction(self.modulus)) if axis in self.axes else Fraction(1)
            if factor<=0:raise ValueError('Berendsen pressure would collapse or reverse a cell length')
            try:scale=_root(factor,3)
            except (OverflowError,ValueError) as exc:raise ValueError('Berendsen cell dilation exceeds the finite range') from exc
            _number(scale,'Berendsen cell dilation',positive=True);s=Fraction(scale);increment=(factor-1)/(s*s+s+1);increments.append(increment);dilation.append(scale)
        lengths=tuple(_finite(Fraction(length)*(1+increment),'Berendsen cell length') for length,increment in zip(state.cell.lengths,increments));cell=Cell(lengths,periodic=state.cell.periodic);selected=set(state.ids if self.dilate_particles is None else self.dilate_particles);positions=[]
        for pid,row in zip(state.ids,state.positions):
            positions.append(tuple(_finite(Fraction(x)*(1+increment) if pid in selected else Fraction(x)+increment*Fraction(length)/2,'Berendsen remapped position') for x,increment,length in zip(row,increments,state.cell.lengths)))
        current=replace(state,positions=positions,cell=cell);self._validate(current)
        return BerendsenPressureResponse(current,tuple(_finite(v,'Berendsen current pressure') for v in pressure),tuple(_finite(v,'Berendsen coupled pressure') for v in coupled),tuple(_finite(v,'Berendsen pressure target') for v in target),tuple(dilation))

    def apply(self,state,*,evaluation,dt):return self.response(state,evaluation,dt).state

    def evaluate(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)
