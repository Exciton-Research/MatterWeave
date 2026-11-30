"""Exact constant restricted-cell velocity gradients and coupled shear."""

from dataclasses import dataclass
from decimal import Decimal,localcontext
from fractions import Fraction
from functools import lru_cache
from numbers import Integral
from typing import NamedTuple

from .cell_deformation import _remapped_state
from .core import Cell,Evaluation
from .fast_forward_langevin import _finite
from .interactions import _number
from .structure import _positive_integer


def _product(a,b):
    return tuple(tuple(sum((a[i][k]*b[k][j] for k in range(j,i+1)),Decimal(0)) if j<=i else Decimal(0) for j in range(3)) for i in range(3))


@lru_cache(maxsize=128)
def _increment(axial,shear,dt):
    values=tuple(Fraction(value)*Fraction(dt) for value in (*axial,*shear));bound=max(map(abs,values[:3]))
    if bound>1500:raise ValueError('cell flow axial exponential exceeds the representable cell range')
    scale=0
    while bound>Fraction(1,8):bound/=2;scale+=1
    exact=((values[0],0,0),(values[3],values[1],0),(values[4],values[5],values[2]))
    with localcontext() as context:
        # Five binary64 factors can span about 1,540 decimal orders. This
        # precision retains physical cancellations down to subnormal lengths.
        context.prec=2048;D=Decimal;matrix=tuple(tuple(D(Fraction(value).numerator)/D(Fraction(value).denominator)/D(2**scale) for value in row) for row in exact);term=total=matrix;epsilon=D('1e-2100')
        for order in range(2,1025):
            term=tuple(tuple(value/order for value in row) for row in _product(term,matrix));total=tuple(tuple(a+b for a,b in zip(first,second)) for first,second in zip(total,term))
            if all(abs(term[i][j])<=epsilon*max(D(1),abs(total[i][j])) for i in range(3) for j in range(i+1)):break
        else:raise ValueError('cell flow exponential did not converge')
        for _ in range(scale):
            square=_product(total,total);total=tuple(tuple(2*a+b for a,b in zip(first,second)) for first,second in zip(total,square))
        return tuple(tuple(Fraction(value) for value in row) for row in total)


def _rates(values,label):
    try:values=tuple(values)
    except TypeError as exc:raise ValueError(label+' requires three finite rates') from exc
    if len(values)!=3:raise ValueError(label+' requires three finite rates')
    for value in values:_number(value,label)
    return tuple(map(float,values))


class CellFlowResponse(NamedTuple):
    state: object
    length_changes: tuple
    tilt_changes: tuple


@dataclass(frozen=True)
class CellFlow:
    """Evolve row cell vectors by H_new = H_old exp(gradient*dt).

    The lower-triangular gradient has axial diagonal x,y,z and shear
    components xy,xz,yz. Coordinates use source x/none remapping.
    """
    axial_rates: tuple = (0.,0.,0.)
    shear_rates: tuple = (0.,0.,0.)
    remap: str = 'x'
    particles: tuple = None
    max_atoms: int = 1000000
    updates_cell_at_end=True
    changes_cell_tilts=True
    dynamics_only=True
    velocity_dependent=True

    def __post_init__(self):
        axial=_rates(self.axial_rates,'cell flow axial rates');shear=_rates(self.shear_rates,'cell flow shear rates')
        if self.remap not in ('x','none'):raise ValueError('cell flow remap must be x or none')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(ids)
            except TypeError as exc:raise ValueError('cell flow particles require integer IDs') from exc
            if len(ids)>limit or any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(set(ids))!=len(ids):raise ValueError('cell flow particles require distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        object.__setattr__(self,'axial_rates',axial);object.__setattr__(self,'shear_rates',shear);object.__setattr__(self,'particles',ids);object.__setattr__(self,'max_atoms',limit)

    @property
    def velocity_gradient(self):
        x,y,z=self.axial_rates;xy,xz,yz=self.shear_rates;return ((x,0.,0.),(xy,y,0.),(xz,yz,z))

    def _validate(self,state):
        if not isinstance(state.cell,Cell):raise ValueError('cell flow requires a cell')
        _number(state.cell.volume,'cell flow volume',positive=True)
        if len(state.ids)>self.max_atoms:raise ValueError('cell flow owners exceed max_atoms')
        if self.particles is not None and set(self.particles)-set(state.ids):raise ValueError('cell flow selection contains missing IDs')

    def response(self,state,dt):
        self._validate(state);_number(dt,'cell flow timestep',positive=True);increment=_increment(self.axial_rates,self.shear_rates,float(dt));x,y,z=map(Fraction,state.cell.lengths);xy,xz,yz=map(Fraction,state.cell.tilts);changes=(x*increment[0][0],y*increment[1][1],z*increment[2][2]);shears=(xy*increment[0][0]+y*increment[1][0],xz*increment[0][0]+yz*increment[1][0]+z*increment[2][0],yz*increment[1][1]+z*increment[2][1]);current=_remapped_state(state,changes,shears,self.remap,self.particles);self._validate(current);return CellFlowResponse(current,tuple(_finite(v,'cell flow length increment') for v in changes),tuple(_finite(v,'cell flow tilt increment') for v in shears))

    def apply(self,state,*,evaluation=None,dt):return self.response(state,dt).state

    def evaluate(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids))

    def evaluate_with_virial(self,state):
        self._validate(state);return Evaluation(0.,((0.,)*3,)*len(state.ids),(0.,)*6)
