"""Frozen-reference polynomial cell targets with explicit absolute-step phase."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

from .cell_deformation import _remapped_state,_square_root
from .core import Cell,Evaluation
from .fast_forward_langevin import _finite
from .interactions import _number
from .structure import _positive_integer


def _rows(rows,names,label):
    result=[];seen=set()
    try:
        for name,coefficients in rows:
            if name not in names or name in seen:raise ValueError('unknown/repeated component')
            coefficients=tuple(coefficients)
            if not 1<=len(coefficients)<=16:raise ValueError('one to sixteen coefficients required')
            for value in coefficients:_number(value,label+' coefficient')
            result.append((name,tuple(map(float,coefficients))));seen.add(name)
    except (TypeError,ValueError) as exc:raise ValueError(label+' requires distinct component and one to sixteen finite coefficients') from exc
    return tuple(sorted(result))


def _displacement(coefficients,time):
    result=Fraction(0)
    for coefficient in reversed(coefficients):result=(result+Fraction(coefficient))*time
    return result


class CellPolynomialResponse(NamedTuple):
    state: object
    length_changes: tuple
    tilt_changes: tuple


@dataclass(frozen=True)
class CellPolynomial:
    """Polynomial source variable targets about an embedded reference cell.

    Elapsed time uses (step+step_offset-start_step)*the current dt,
    following an explicit step-based clock. Coefficients multiply t, t**2, ... .
    Coordinates use x/none remapping with continuous unwrapped inactive owners.
    """
    reference_lengths: tuple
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
        reference=Cell(self.reference_lengths,self.reference_tilts,self.periodic);_number(reference.volume,'polynomial deformation reference volume',positive=True);axial=_rows(self.axial,('x','y','z'),'axial polynomial deformation');tilt=_rows(self.tilt,('xy','xz','yz'),'tilt polynomial deformation')
        if not axial and not tilt:raise ValueError('cell polynomial deformation requires an axial or tilt target')
        if self.remap not in ('x','none'):raise ValueError('cell polynomial deformation remap must be x or none')
        if any(type(v) is not int or v<0 for v in (self.start_step,self.step_offset)):raise ValueError('cell polynomial deformation clocks require nonnegative integers')
        try:free=tuple(self.volume_axes)
        except TypeError as exc:raise ValueError('polynomial deformation volume_axes requires distinct x,y,z dimensions') from exc
        if len(free)>2 or any(axis not in ('x','y','z') for axis in free) or len(set(free))!=len(free) or set(free)&{name for name,_ in axial} or free and not axial:raise ValueError('polynomial deformation free dimensions require separate driven axial components')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(ids)
            except TypeError as exc:raise ValueError('polynomial deformation particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(set(ids))!=len(ids):raise ValueError('polynomial deformation particles require distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        for name,value in (('reference_lengths',reference.lengths),('reference_tilts',reference.tilts),('periodic',reference.periodic),('axial',axial),('tilt',tilt),('volume_axes',tuple(axis for axis in 'xyz' if axis in free)),('particles',ids),('max_atoms',limit)):object.__setattr__(self,name,value)

    @classmethod
    def from_state(cls,state,**options):
        if not isinstance(getattr(state,'cell',None),Cell):raise ValueError('cell polynomial deformation reference state requires a cell')
        if any(name in options for name in ('reference_lengths','reference_tilts','periodic')):raise ValueError('choose a reference state or explicit reference geometry')
        options.setdefault('start_step',state.step);return cls(state.cell.lengths,reference_tilts=state.cell.tilts,periodic=state.cell.periodic,**options)

    def _parts(self,step,dt):
        if type(step) is not int or step<0:raise ValueError('cell polynomial deformation requires a nonnegative integer step')
        _number(dt,'cell polynomial deformation timestep',positive=True);elapsed=Fraction(max(0,step+self.step_offset-self.start_step))*Fraction(float(dt));lengths=list(map(Fraction,self.reference_lengths));tilts=list(map(Fraction,self.reference_tilts))
        for name,coefficients in self.axial:lengths['xyz'.index(name)]+=_displacement(coefficients,elapsed)
        for name,coefficients in self.tilt:tilts[('xy','xz','yz').index(name)]+=_displacement(coefficients,elapsed)
        if min(lengths)<=0:raise ValueError('cell polynomial deformation would collapse an axial dimension')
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
        lengths,tilts=self._parts(step,dt);return Cell(tuple(_finite(v,'polynomial cell length') for v in lengths),tuple(_finite(v,'polynomial cell tilt') for v in tilts),self.periodic)

    def _validate(self,state):
        if not isinstance(state.cell,Cell) or state.cell.periodic!=self.periodic:raise ValueError('cell polynomial deformation requires its reference periodic directions')
        _number(state.cell.volume,'polynomial cell volume',positive=True)
        if len(state.ids)>self.max_atoms:raise ValueError('cell polynomial deformation owners exceed max_atoms')
        if self.particles is not None and set(self.particles)-set(state.ids):raise ValueError('cell polynomial deformation selection contains missing IDs')

    def response(self,state,dt):
        self._validate(state);lengths,tilts=self._parts(state.step,dt);changes=[a-Fraction(b) for a,b in zip(lengths,state.cell.lengths)];shears=[a-Fraction(b) for a,b in zip(tilts,state.cell.tilts)];current=_remapped_state(state,changes,shears,self.remap,self.particles);self._validate(current);return CellPolynomialResponse(current,tuple(_finite(v,'polynomial length increment') for v in changes),tuple(_finite(v,'polynomial tilt increment') for v in shears))

    def apply(self,state,*,evaluation=None,dt):return self.response(state,dt).state

    def evaluate(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)
