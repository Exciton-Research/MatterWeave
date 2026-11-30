"""Frozen-reference scheduled cell targets with explicit absolute-step phase."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

from .cell_deformation import _remapped_state,_square_root
from .core import Cell,Evaluation
from .fast_forward_langevin import _finite
from .interactions import _number
from .structure import _positive_integer


def _rows(rows,names,count,label):
    result=[];seen=set()
    try:
        for name,values in rows:
            if name not in names or name in seen:raise ValueError('unknown/repeated component')
            values=tuple(values)
            if len(values)!=count:raise ValueError('one displacement per time required')
            for value in values:_number(value,label+' displacement')
            if values[0]!=0:raise ValueError('the initial displacement must be zero')
            result.append((name,tuple(map(float,values))));seen.add(name)
    except (TypeError,ValueError) as exc:raise ValueError(label+' requires distinct component and finite displacements, initially zero, at every time') from exc
    return tuple(sorted(result))


def _displacement(values,times,time):
    index=bisect_right(times,time)-1
    if index>=len(times)-1:return Fraction(values[-1])
    fraction=(time-times[index])/(times[index+1]-times[index])
    return Fraction(values[index])+(Fraction(values[index+1])-Fraction(values[index]))*fraction


class CellScheduleResponse(NamedTuple):
    state: object
    length_changes: tuple
    tilt_changes: tuple


@dataclass(frozen=True)
class CellSchedule:
    """Piecewise linear source variable targets about an embedded cell.

    Times start at zero and strictly increase; component rows give matching
    displacements, initially zero. Final targets are held after the last time.
    """
    reference_lengths: tuple
    times: tuple
    axial: tuple = ()
    tilt: tuple = ()
    reference_tilts: tuple = (0.,0.,0.)
    periodic: tuple = (True,True,True)
    remap: str = 'x'
    particles: tuple = None
    volume_axes: tuple = ()
    start_step: int = 0
    step_offset: int = 0
    max_atoms: int = 1000000
    protocol_absolute_steps=True
    updates_cell_at_end=True
    changes_cell_tilts=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        try:times=tuple(self.times)
        except TypeError as exc:raise ValueError('cell schedule times require a finite increasing sequence') from exc
        if not 2<=len(times)<=4096:raise ValueError('cell schedule requires two to 4096 time points')
        for value in times:_number(value,'cell schedule time')
        times=tuple(map(float,times))
        if times[0]!=0 or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('cell schedule times must begin at zero and strictly increase')
        object.__setattr__(self,'times',times)
        reference=Cell(self.reference_lengths,self.reference_tilts,self.periodic);_number(reference.volume,'cell schedule reference volume',positive=True);axial=_rows(self.axial,('x','y','z'),len(times),'axial cell schedule');tilt=_rows(self.tilt,('xy','xz','yz'),len(times),'tilt cell schedule')
        if not axial and not tilt:raise ValueError('cell schedule requires an axial or tilt target')
        if self.remap not in ('x','none'):raise ValueError('cell schedule remap must be x or none')
        if any(type(v) is not int or v<0 for v in (self.start_step,self.step_offset)):raise ValueError('cell schedule clocks require nonnegative integers')
        try:free=tuple(self.volume_axes)
        except TypeError as exc:raise ValueError('cell schedule volume_axes requires distinct x,y,z dimensions') from exc
        if len(free)>2 or any(axis not in ('x','y','z') for axis in free) or len(set(free))!=len(free) or set(free)&{name for name,_ in axial} or free and not axial:raise ValueError('cell schedule free dimensions require separate driven axial components')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(ids)
            except TypeError as exc:raise ValueError('cell schedule particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(set(ids))!=len(ids):raise ValueError('cell schedule particles require distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        for name,value in (('reference_lengths',reference.lengths),('reference_tilts',reference.tilts),('periodic',reference.periodic),('axial',axial),('tilt',tilt),('volume_axes',tuple(axis for axis in 'xyz' if axis in free)),('particles',ids),('max_atoms',limit)):object.__setattr__(self,name,value)

    @classmethod
    def from_state(cls,state,times,**options):
        if not isinstance(getattr(state,'cell',None),Cell):raise ValueError('cell schedule reference state requires a cell')
        if any(name in options for name in ('reference_lengths','reference_tilts','periodic')):raise ValueError('choose a reference state or explicit reference geometry')
        options.setdefault('start_step',state.step);return cls(state.cell.lengths,times,reference_tilts=state.cell.tilts,periodic=state.cell.periodic,**options)

    def _parts(self,step,dt):
        if type(step) is not int or step<0:raise ValueError('cell schedule requires a nonnegative integer step')
        _number(dt,'cell schedule timestep',positive=True);elapsed=Fraction(max(0,step+self.step_offset-self.start_step))*Fraction(float(dt));lengths=list(map(Fraction,self.reference_lengths));tilts=list(map(Fraction,self.reference_tilts));times=tuple(map(Fraction,self.times))
        for name,values in self.axial:lengths['xyz'.index(name)]+=_displacement(values,times,elapsed)
        for name,values in self.tilt:tilts[('xy','xz','yz').index(name)]+=_displacement(values,times,elapsed)
        if min(lengths)<=0:raise ValueError('cell schedule would collapse an axial dimension')
        if self.volume_axes:
            free=tuple('xyz'.index(a) for a in self.volume_axes);reference=list(map(Fraction,self.reference_lengths));volume=reference[0]*reference[1]*reference[2];other=Fraction(1)
            for i in range(3):
                if i not in free:other*=lengths[i]
            if len(free)==1:lengths[free[0]]=volume/other
            else:
                scale=_square_root(volume/(other*reference[free[0]]*reference[free[1]]))
                for i in free:lengths[i]=reference[i]*scale
        return lengths,tilts

    def target(self,step,dt):
        lengths,tilts=self._parts(step,dt);return Cell(tuple(_finite(v,'scheduled cell length') for v in lengths),tuple(_finite(v,'scheduled cell tilt') for v in tilts),self.periodic)

    def _validate(self,state):
        if not isinstance(state.cell,Cell) or state.cell.periodic!=self.periodic:raise ValueError('cell schedule requires its reference periodic directions')
        _number(state.cell.volume,'scheduled cell volume',positive=True)
        if len(state.ids)>self.max_atoms:raise ValueError('cell schedule owners exceed max_atoms')
        if self.particles is not None and set(self.particles)-set(state.ids):raise ValueError('cell schedule selection contains missing IDs')

    def response(self,state,dt):
        self._validate(state)
        lengths,tilts=self._parts(state.step,dt)
        try:previous=self._parts(max(0,state.step-1),dt)
        except ValueError:previous=((None,)*3,(None,)*3)
        # Held targets must not remap the same rounding residue every step.
        changes=[Fraction(0) if a==before and _finite(a,'scheduled length')==b else a-Fraction(b) for a,b,before in zip(lengths,state.cell.lengths,previous[0])]
        shears=[Fraction(0) if a==before and _finite(a,'scheduled tilt')==b else a-Fraction(b) for a,b,before in zip(tilts,state.cell.tilts,previous[1])]
        current=_remapped_state(state,changes,shears,self.remap,self.particles)
        self._validate(current)
        return CellScheduleResponse(current,tuple(_finite(v,'scheduled length increment') for v in changes),tuple(_finite(v,'scheduled tilt increment') for v in shears))

    def apply(self,state,*,evaluation=None,dt):return self.response(state,dt).state

    def evaluate(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)
