"""Heat-current contraction of explicit primary-particle energies and stresses."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import fsum,isfinite
from sys import float_info

from .interactions import _number
from .mass_means import _ratio
from .structure import _group,_positive_integer


def _field(values,count,name,nonnegative=False):
    if values is None:return None
    try:rows=tuple(islice(iter(values),count+1))
    except TypeError as exc:raise ValueError(name+' requires one value per State particle') from exc
    if len(rows)!=count:raise ValueError(name+' count does not match State particles')
    for value in rows:_number(value,name,nonnegative=nonnegative)
    return tuple(map(float,rows))


def _stress(values,count):
    if values is None:return ((0.,)*6,)*count,6
    try:rows=tuple(islice(iter(values),count+1))
    except TypeError as exc:raise ValueError('heat stress requires six- or nine-component rows') from exc
    if len(rows)!=count:raise ValueError('heat stress count does not match State particles')
    result=[];width=None
    for row in rows:
        try:row=tuple(islice(iter(row),10))
        except TypeError as exc:raise ValueError('heat stress requires six- or nine-component rows') from exc
        if len(row) not in (6,9) or width is not None and len(row)!=width:raise ValueError('heat stress requires a consistent width of six or nine')
        for value in row:_number(value,'heat stress component')
        width=len(row);result.append(tuple(map(float,row)))
    return tuple(result),width or 6


def _contract(factory,denominator):
    subnormal=False
    def terms():
        nonlocal subnormal
        for values in factory():
            value=_ratio(values,denominator)
            if abs(value)<float_info.min and all(values):subnormal=True
            yield value
    try:
        result=fsum(terms())
        if not subnormal and isfinite(result):return result
    except (OverflowError,ValueError):pass
    # Rare cancellation/range fallback: sum exact dimensional products
    # before the final rounding and normalization.
    exact=Fraction(0)
    for values in factory():
        term=Fraction(1)
        for value in values:term*=Fraction(float(value))
        exact+=term
    for value in denominator:exact/=Fraction(float(value))
    try:result=float(exact)
    except OverflowError as exc:raise ValueError('heat current component is not representable') from exc
    if not isfinite(result):raise ValueError('heat current component is not finite')
    return result


@dataclass(frozen=True)
class HeatFlux:
    """Selected IDs, total/convective/conductive current and volume factors.

    Default currents are extensive energy*velocity. Nonempty normalization
    contains the positive volume factors applied to all components.
    vector is the source six-vector: total followed by convective.
    """
    ids: tuple
    total: tuple
    convective: tuple
    conductive: tuple
    normalization: tuple
    stress_components: int

    @property
    def vector(self):return self.total+self.convective


def heat_flux(state,potential_energies=None,stress=None,*,kinetic_energies=None,
              ids=None,volume=None,stress_scale=1.,max_atoms=1000000):
    """Sum (KE_i+PE_i)*v_i - stress_scale*S_i*v_i for selected owners.

    Energies and stress rows use full State order. Missing PE/stress are
    zero; missing KE uses .5*m*|v|^2 in consistent State units. Six stress
    components are xx,yy,zz,xy,xz,yz. Nine add yx,zx,zy. Stress is negative
    virial (stress times volume), with an explicit positive units factor.
    No per-particle potential/stress decomposition is inferred from forces.
    volume=None leaves extensive currents; a positive scalar or 'cell'
    divides by that volume without prematurely multiplying cell lengths.
    """
    limit=_positive_integer(max_atoms,'max_atoms');_number(stress_scale,'heat stress conversion',positive=True)
    if ids is not None:
        try:ids=tuple(islice(iter(ids),limit+1))
        except TypeError as exc:raise ValueError('heat selection requires particle IDs') from exc
    chosen=_group(state,ids)
    if len(chosen)>limit:raise ValueError('heat selected group exceeds max_atoms')
    count=len(state.ids);potential=_field(potential_energies,count,'per-particle potential energy');kinetic=_field(kinetic_energies,count,'per-particle kinetic energy',True);stress,width=_stress(stress,count);normalization=()
    if isinstance(volume,str):
        if volume!='cell' or state.cell is None:raise ValueError('heat volume=cell requires a current cell')
        normalization=tuple(state.cell.lengths)
    elif volume is not None:_number(volume,'heat normalization volume',positive=True);normalization=(float(volume),)
    indices=tuple(i for i,pid in enumerate(state.ids) if pid in chosen);tensor=((0,3,4),(3,1,5),(4,5,2)) if width==6 else ((0,3,4),(6,1,5),(7,8,2));convective=[];conductive=[];total=[]
    for axis in range(3):
        def energy_terms():
            for i in indices:
                velocity=state.velocities[i][axis]
                if potential is not None:yield (potential[i],velocity)
                if kinetic is None:
                    for value in state.velocities[i]:yield (.5,state.masses[i],value,value,velocity)
                else:yield (kinetic[i],velocity)
        def stress_terms():
            for i in indices:
                for component,velocity in zip(tensor[axis],state.velocities[i]):yield (-float(stress_scale),stress[i][component],velocity)
        def total_terms():
            yield from energy_terms()
            yield from stress_terms()
        convective.append(_contract(energy_terms,normalization));conductive.append(_contract(stress_terms,normalization));total.append(_contract(total_terms,normalization))
    return HeatFlux(tuple(state.ids[i] for i in indices),tuple(total),tuple(convective),tuple(conductive),normalization,width)
