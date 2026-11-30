"""Prescribed axial/tilt velocity and true-rate cell deformation at each step."""

from dataclasses import dataclass,replace
from fractions import Fraction
from math import expm1,sqrt
from numbers import Integral
from typing import NamedTuple

from .core import Cell,Evaluation
from .fast_forward_langevin import _finite
from .interactions import _number
from .structure import _positive_integer


def _increment(exponent):
    if abs(exponent)<Fraction(1,10000):
        term=total=exponent
        for k in range(2,12):term*=exponent/k;total+=term
        return total
    try:value=expm1(float(exponent))
    except (OverflowError,ValueError) as exc:raise ValueError('cell true-rate factor exceeds the finite range') from exc
    _number(value,'cell true-rate increment');result=Fraction(value)
    if result<=-1:raise ValueError('cell true-rate factor is not positive and representable')
    return result


def _square_root(value):
    if value<=0:raise ValueError('volume deformation requires a positive length ratio')
    exponent=(value.numerator.bit_length()-value.denominator.bit_length())//2
    normalized=value/Fraction(1<<(2*exponent)) if exponent>=0 else value*(1<<(-2*exponent))
    estimate=Fraction(sqrt(float(normalized)))
    estimate=estimate*(1<<exponent) if exponent>=0 else estimate/Fraction(1<<(-exponent))
    return (estimate+value/estimate)/2


def _rates(rows,names,label):
    result=[];seen=set()
    try:
        for name,mode,rate in rows:
            if name not in names or name in seen or mode not in ('vel','trate','erate'):raise ValueError('unknown or repeated component/rate style')
            _number(rate,label+' rate');result.append((name,mode,float(rate)));seen.add(name)
    except (TypeError,ValueError) as exc:raise ValueError(label+' requires distinct component, vel/trate/erate and finite rate rows') from exc
    return tuple(sorted(result))


def _remapped_state(state,changes,shears,remap,particles):
    lengths=list(map(Fraction,state.cell.lengths));tilts=list(map(Fraction,state.cell.tilts))
    new_lengths=tuple(_finite(a+b,'deformed cell length') for a,b in zip(lengths,changes));new_tilts=tuple(_finite(a+b,'deformed cell tilt') for a,b in zip(tilts,shears));cell=Cell(new_lengths,new_tilts,state.cell.periodic);selected=set(state.ids if particles is None else particles);positions=[];lx,ly,lz=lengths;xy,xz,yz=tilts;dx,dy,dz=changes;dxy,dxz,dyz=shears
    for pid,row in zip(state.ids,state.positions):
        x,y,z=map(Fraction,row)
        if remap=='x' and pid in selected:
            fz=z/lz;fy=(y-yz*fz)/ly;fx=(x-xy*fy-xz*fz)/lx;position=(x+fx*dx+fy*dxy+fz*dxz,y+fy*dy+fz*dyz,z+fz*dz)
        else:position=(x+dx/2,y+dy/2,z+dz/2)
        positions.append(tuple(_finite(v,'deformed position') for v in position))
    return replace(state,positions=positions,cell=cell)


class CellDeformationResponse(NamedTuple):
    state: object
    length_changes: tuple
    tilt_changes: tuple


@dataclass(frozen=True)
class CellDeformation:
    """Prescribed per-step cell rates with source x/none coordinate remapping.

    vel is length or tilt change per unit time. trate multiplies the current
    component by exp(rate*dt). Particles retain velocity and finite shape.
    Native positions remain continuous and unwrapped; no box flips occur.
    """
    axial_rates: tuple = ()
    tilt_rates: tuple = ()
    remap: str = 'x'
    particles: tuple = None
    max_atoms: int = 1000000
    reference_lengths: tuple = None
    volume_axes: tuple = ()
    updates_cell_at_end=True
    changes_cell_tilts=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        axial=_rates(self.axial_rates,('x','y','z'),'axial deformation');tilt=_rates(self.tilt_rates,('xy','xz','yz'),'tilt deformation')
        if not axial and not tilt:raise ValueError('cell deformation requires an axial or tilt rate')
        try:volume=tuple(self.volume_axes)
        except TypeError as exc:raise ValueError('volume_axes must select one or two distinct x,y,z dimensions') from exc
        if len(volume)>2 or any(axis not in ('x','y','z') for axis in volume) or len(set(volume))!=len(volume):raise ValueError('volume_axes must select one or two distinct x,y,z dimensions')
        if volume and (not axial or set(volume)&{name for name,_,_ in axial}):raise ValueError('volume-preserving axes require separate driven axial components')
        volume=tuple(axis for axis in 'xyz' if axis in volume);object.__setattr__(self,'volume_axes',volume)
        reference=self.reference_lengths
        if reference is not None:
            try:reference=tuple(reference)
            except TypeError as exc:raise ValueError('engineering deformation reference_lengths requires three positive lengths') from exc
            if len(reference)!=3:raise ValueError('engineering deformation reference_lengths requires three positive lengths')
            for value in reference:_number(value,'engineering deformation reference length',positive=True)
            reference=tuple(map(float,reference))
        if any(mode=='erate' for _,mode,_ in (*axial,*tilt)) and reference is None:raise ValueError('engineering deformation requires reference_lengths or CellDeformation.from_state')
        if volume and reference is None:raise ValueError('volume deformation requires reference_lengths or CellDeformation.from_state')
        if volume:_number(Cell(reference).volume,'volume deformation reference volume',positive=True)
        object.__setattr__(self,'reference_lengths',reference)
        if self.remap not in ('x','none'):raise ValueError('cell deformation remap must be x or none')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(ids)
            except TypeError as exc:raise ValueError('cell deformation particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(set(ids))!=len(ids):raise ValueError('cell deformation particles require distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        object.__setattr__(self,'axial_rates',axial);object.__setattr__(self,'tilt_rates',tilt);object.__setattr__(self,'particles',ids);object.__setattr__(self,'max_atoms',limit)

    @classmethod
    def from_state(cls,state,*args,**options):
        """Capture the initial cell lengths used by engineering strain rates."""
        if not isinstance(getattr(state,'cell',None),Cell):raise ValueError('engineering deformation reference state requires a cell')
        if 'reference_lengths' in options:raise ValueError('choose a reference state or explicit reference_lengths')
        return cls(*args,reference_lengths=state.cell.lengths,**options)

    @classmethod
    def to_cell(cls,state,cell,duration,**options):
        """Choose constant rates reaching a cell after an explicit duration.

        The caller controls the run/protocol duration; rates continue until
        the operator is removed. Periodic masks remain unchanged.
        """
        if not isinstance(getattr(state,'cell',None),Cell) or not isinstance(cell,Cell):raise ValueError('target deformation requires initial and final cells')
        if cell.periodic!=state.cell.periodic:raise ValueError('target deformation retains its periodic directions')
        _number(duration,'target deformation duration',positive=True)
        for name in ('axial_rates','tilt_rates','reference_lengths','volume_axes'):
            if name in options:raise ValueError('target deformation supplies its own rates and reference lengths')
        def rows(names,before,after):
            result=[]
            for name,first,last in zip(names,before,after):
                exact=(Fraction(last)-Fraction(first))/Fraction(float(duration))
                if not exact:continue
                rate=_finite(exact,'target deformation rate')
                if not rate:raise ValueError('target deformation rate is not representable')
                result.append((name,'vel',rate))
            return tuple(result)
        axial=rows('xyz',state.cell.lengths,cell.lengths);tilt=rows(('xy','xz','yz'),state.cell.tilts,cell.tilts)
        if not axial and not tilt:axial=(('x','vel',0.),)
        return cls(axial,tilt,reference_lengths=state.cell.lengths,**options)

    def _validate(self,state):
        if not isinstance(state.cell,Cell):raise ValueError('cell deformation requires a cell')
        _number(state.cell.volume,'deforming cell volume',positive=True)
        if len(state.ids)>self.max_atoms:raise ValueError('cell deformation owners exceed max_atoms')
        if self.particles is not None and set(self.particles)-set(state.ids):raise ValueError('cell deformation selection contains missing IDs')
        for name,mode,_ in self.tilt_rates:
            if mode=='trate' and state.cell.tilts[('xy','xz','yz').index(name)]==0.:raise ValueError('a true-rate tilt requires a nonzero current tilt')

    def response(self,state,dt):
        self._validate(state);_number(dt,'deformation timestep',positive=True);dt=Fraction(float(dt));lengths=list(map(Fraction,state.cell.lengths));tilts=list(map(Fraction,state.cell.tilts));changes=[Fraction(0)]*3;shears=[Fraction(0)]*3
        for name,mode,rate in self.axial_rates:
            i='xyz'.index(name);changes[i]=Fraction(rate)*dt if mode=='vel' else Fraction(rate)*Fraction(self.reference_lengths[i])*dt if mode=='erate' else lengths[i]*_increment(Fraction(rate)*dt)
        if self.volume_axes:
            proposed=[length+change for length,change in zip(lengths,changes)]
            if min(proposed)<=0:raise ValueError('volume deformation would collapse a driven dimension')
            reference=list(map(Fraction,self.reference_lengths));target_volume=reference[0]*reference[1]*reference[2];free=tuple('xyz'.index(axis) for axis in self.volume_axes);other=Fraction(1)
            for i in range(3):
                if i not in free:other*=proposed[i]
            if len(free)==1:proposed[free[0]]=target_volume/other
            else:
                scale=_square_root(target_volume/(other*reference[free[0]]*reference[free[1]]))
                for i in free:proposed[i]=reference[i]*scale
            changes=[new-old for new,old in zip(proposed,lengths)]
        for name,mode,rate in self.tilt_rates:
            i=('xy','xz','yz').index(name);shears[i]=Fraction(rate)*dt if mode=='vel' else Fraction(rate)*Fraction(self.reference_lengths[1 if name=='xy' else 2])*dt if mode=='erate' else tilts[i]*_increment(Fraction(rate)*dt)
        current=_remapped_state(state,changes,shears,self.remap,self.particles);self._validate(current);return CellDeformationResponse(current,tuple(_finite(v,'cell length increment') for v in changes),tuple(_finite(v,'cell tilt increment') for v in shears))

    def apply(self,state,*,evaluation=None,dt):return self.response(state,dt).state

    def evaluate(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)
