"""Immutable volume-preserving test-area perturbations of periodic cells."""

from dataclasses import dataclass,replace
from decimal import Decimal,localcontext
from fractions import Fraction
from math import sqrt

from .core import State,Cell,evaluate
from .free_energy import PerturbationObservation,free_energy_difference,_finite
from .interactions import _number
from .structure import _positive_integer


@dataclass(frozen=True)
class TestAreaObservation:
    state: object
    reference_energy: float
    perturbed_energy: float
    delta_energy: float
    temperature: float
    boltzmann: float
    plane: str
    scale_factor: float
    area: float
    delta_area: float
    log_factor: float
    boltzmann_factor=PerturbationObservation.boltzmann_factor


def test_area_perturbation(state,potentials,temperature,*,plane='xy',
                           scale_factor=1.0005,boltzmann=1.,max_atoms=1000000):
    """Scale two lattice vectors by sqrt(s), the other by 1/s.

    Fractional owner coordinates and every other physical field are held.
    The returned State is the perturbed copy; the input is unchanged.
    """
    if not isinstance(state,State) or state.cell is None or not all(state.cell.periodic):raise ValueError('test-area perturbation requires a fully periodic State')
    if plane not in ('xy','xz','yz'):raise ValueError('test-area plane must be xy, xz or yz')
    for value,name in ((temperature,'test-area temperature'),(boltzmann,'Boltzmann constant'),(scale_factor,'test-area scale factor')):_number(value,name,positive=True)
    max_atoms=_positive_integer(max_atoms,'test-area max_atoms')
    if len(state.ids)>max_atoms:raise ValueError('test-area owners exceed max_atoms')
    models=tuple(potentials);tangent=tuple('xyz'.index(axis) for axis in plane);normal=next(i for i in range(3) if i not in tangent);scale=Fraction(float(scale_factor));factors=tuple(Fraction(1)/scale if i==normal else Fraction(sqrt(float(scale_factor))) for i in range(3));lengths=tuple(map(Fraction,state.cell.lengths));xy,xz,yz=map(Fraction,state.cell.tilts);cell=Cell(tuple(_finite(value*factor) for value,factor in zip(lengths,factors)),(_finite(xy*factors[1]),_finite(xz*factors[2]),_finite(yz*factors[2])));positions=[]
    for row in state.positions:
        x,y,z=map(lambda value:Fraction(float(value)),row);fz=z/lengths[2];fy=(y-yz*fz)/lengths[1];fx=(x-xy*fy-xz*fz)/lengths[0];positions.append((_finite(fx*lengths[0]*factors[0]+fy*xy*factors[1]+fz*xz*factors[2]),_finite(fy*lengths[1]*factors[1]+fz*yz*factors[2]),_finite(fz*lengths[2]*factors[2])))
    other=replace(state,positions=tuple(positions),cell=cell);first=sum((Fraction(float(evaluate(state,(p,)).energy)) for p in models),Fraction(0));second=sum((Fraction(float(evaluate(other,(p,)).energy)) for p in models),Fraction(0));delta=second-first;vectors=tuple(tuple(Fraction(float(value)) for value in row) for row in state.cell.vectors);a,b=(vectors[i] for i in tangent);cross=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);square=sum((value*value for value in cross),Fraction(0));ratio=delta/(Fraction(float(temperature))*Fraction(float(boltzmann)))
    with localcontext() as ctx:
        ctx.prec=120;area=(Decimal(square.numerator)/Decimal(square.denominator)).sqrt();difference=area*Decimal((scale-1).numerator)/Decimal((scale-1).denominator);log_factor=-Decimal(ratio.numerator)/Decimal(ratio.denominator)
    return TestAreaObservation(other,_finite(first),_finite(second),_finite(delta),float(temperature),float(boltzmann),plane,float(scale_factor),_finite(area),_finite(difference),_finite(log_factor))


def test_area_tension(delta_energies,temperature,delta_area,*,boltzmann=1.,
                       interfaces=1,weights=None):
    """Divide the exponential-average free-energy change by interface area.

    A common signed delta_area is required for all samples. interfaces is
    the explicitly chosen positive number of equivalent interfaces.
    """
    _number(delta_area,'test-area change')
    if not delta_area:raise ValueError('test-area change must be nonzero')
    interfaces=_positive_integer(interfaces,'test-area interfaces');free_energy=free_energy_difference(delta_energies,temperature,boltzmann=boltzmann,weights=weights)
    return _finite(Fraction(free_energy)/(Fraction(float(delta_area))*interfaces))
