"""Muller-Plathe exchanges between low and middle orthogonal-cell slabs."""

from dataclasses import dataclass,replace
from itertools import islice
from fractions import Fraction
from math import isfinite

from .heat_flux import _contract
from .mass_means import mass_mean
from .structure import _group,_positive_integer


def _products(factory,quantity):
    try:return _contract(factory,())
    except ValueError as exc:raise ValueError('thermal swap '+quantity+' is not representable') from exc


def _measured(factory,quantity):
    # Differences of laboratory energy/momentum can be tiny beside their
    # individual terms. Keep exact products through subtraction, then round.
    total=Fraction(0)
    for values in factory():
        term=Fraction(1)
        for value in values:term*=Fraction(float(value))
        total+=term
    try:result=float(total)
    except OverflowError as exc:raise ValueError('thermal swap '+quantity+' is not representable') from exc
    if not isfinite(result):raise ValueError('thermal swap '+quantity+' is not representable')
    return result


def _reflect(first,second,masses):
    if masses[0]==masses[1]:return second,first
    anchor=first if masses[0]>=masses[1] else second;offsets=tuple(tuple(v-a for v,a in zip(row,anchor)) for row in (first,second))
    if not all(isfinite(v) for row in offsets for v in row):anchor=(0.,)*3;offsets=(first,second)
    center=mass_mean(offsets,masses)
    return tuple(tuple(_products(lambda:iter(((anchor[k],),(2.,center[k]),(-row[k],))),'velocity') for k in range(3)) for row in offsets)


@dataclass(frozen=True)
class ThermalSwap:
    """One event's corrected State, selected ID pairs and measured transfers."""
    state: object
    pairs: tuple
    pair_transfers: tuple
    energy_transfer: float
    kinetic_change: float
    momentum_change: tuple
    axis: str
    bins: int


def thermal_swap(state,axis='z',bins=20,*,swaps=1,ids=None,wrapped=True,max_atoms=1000000):
    """Reflect selected hot/cold pair velocities about their mass center.

    Rank laboratory translational energies: hottest in zero-based slab 0,
    coldest in slab bins//2. Pair each ranked list once, stopping when
    either is exhausted. Equal energies use ascending particle ID. Slabs
    are half-open. This stateless event does not advance State time or
    maintain a cumulative tally. Orthogonal cells are required.
    """
    if axis not in ('x','y','z'):raise ValueError('thermal swap axis must be x, y or z')
    bins=_positive_integer(bins,'bins');swaps=_positive_integer(swaps,'swaps');limit=_positive_integer(max_atoms,'max_atoms')
    if bins<=2 or bins%2 or bins>2147483646:raise ValueError('thermal swap bins must be even, greater than two and fit a signed 32-bit integer')
    if type(wrapped) is not bool:raise ValueError('thermal swap wrapped flag must be boolean')
    if state.cell is None or any(state.cell.tilts):raise ValueError('thermal swap requires an orthogonal cell')
    if ids is not None:
        try:ids=tuple(islice(iter(ids),limit+1))
        except TypeError as exc:raise ValueError('thermal swap selection requires particle IDs') from exc
    selected=_group(state,ids)
    if len(selected)>limit:raise ValueError('thermal swap selected group exceeds max_atoms')
    k=('x','y','z').index(axis);length=state.cell.lengths[k];low=[];middle=[]
    for i,pid in enumerate(state.ids):
        if pid not in selected:continue
        coord=state.positions[i][k]
        if wrapped and state.cell.periodic[k]:coord%=length
        if not 0.<=coord<length:continue
        # Coordinate division cannot overflow after the primary-cell bound.
        fraction=coord/length
        if fraction<1./bins:owners=low
        elif .5<=fraction<.5+1./bins:owners=middle
        else:continue
        energy=_products(lambda:((.5,state.masses[i],v,v) for v in state.velocities[i]),'ranking energy');owners.append((energy,pid,i))
    low.sort(key=lambda row:(-row[0],row[1]));middle.sort(key=lambda row:(row[0],row[1]));pairs=[];transfers=[];changed=[];velocities=list(state.velocities)
    for first,second in zip(low[:swaps],middle[:swaps]):
        i=first[2];j=second[2];vi,vj=_reflect(state.velocities[i],state.velocities[j],(state.masses[i],state.masses[j]));velocities[i]=vi;velocities[j]=vj;pairs.append((state.ids[i],state.ids[j]));changed.extend((i,j))
        def terms():
            for new,old in zip(vj,state.velocities[j]):
                yield (.5,state.masses[j],new,new)
                yield (-.5,state.masses[j],old,old)
        transfers.append(_measured(terms,'energy transfer'))
    current=replace(state,velocities=tuple(velocities)) if pairs else state
    def energy_terms():
        for i in changed:
            for new,old in zip(current.velocities[i],state.velocities[i]):
                yield (.5,state.masses[i],new,new)
                yield (-.5,state.masses[i],old,old)
    change=_measured(energy_terms,'kinetic change');momentum=[]
    for k in range(3):
        def terms():
            for i in changed:
                yield (state.masses[i],current.velocities[i][k])
                yield (-state.masses[i],state.velocities[i][k])
        momentum.append(_measured(terms,'momentum change'))
    transfer=_products(lambda:((v,) for v in transfers),'total transfer')
    return ThermalSwap(current,tuple(pairs),tuple(transfers),transfer,change,tuple(momentum),axis,bins)
