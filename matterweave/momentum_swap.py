"""Muller-Plathe component exchanges for imposed momentum flux."""

from dataclasses import dataclass,replace
from fractions import Fraction
from itertools import islice

from .interactions import _number
from .structure import _group,_positive_integer
from .thermal_swap import _reflect,_measured,_products


@dataclass(frozen=True)
class MomentumSwap:
    """One event, with source-sign momentum transfer into the low slab."""
    state: object
    pairs: tuple
    pair_transfers: tuple
    momentum_transfer: float
    kinetic_change: float
    momentum_change: tuple
    velocity_axis: str
    axis: str
    bins: int
    target: object


def momentum_swap(state,velocity_axis='x',axis='z',bins=20,*,swaps=1,
                  target=None,ids=None,wrapped=True,max_atoms=1000000):
    """Reflect a velocity component between ranked positive/negative owners.

    Slab 0 supplies nonnegative components; slab bins//2 supplies
    nonpositive ones. target=None chooses largest magnitudes, otherwise
    nearest +/-target. Ties use ascending IDs. Orthogonal cells only.
    Other components, positions and State metadata are preserved. The
    result measures one event without a scheduler or cumulative tally.
    """
    if velocity_axis not in ('x','y','z') or axis not in ('x','y','z'):raise ValueError('momentum swap axes must be x, y or z')
    bins=_positive_integer(bins,'bins');swaps=_positive_integer(swaps,'swaps');limit=_positive_integer(max_atoms,'max_atoms')
    if bins<=2 or bins%2 or bins>2147483646:raise ValueError('momentum swap bins must be even, greater than two and fit a signed 32-bit integer')
    if target is not None:_number(target,'momentum swap target',positive=True);target=float(target)
    if type(wrapped) is not bool:raise ValueError('momentum swap wrapped flag must be boolean')
    if state.cell is None or any(state.cell.tilts):raise ValueError('momentum swap requires an orthogonal cell')
    if ids is not None:
        try:ids=tuple(islice(iter(ids),limit+1))
        except TypeError as exc:raise ValueError('momentum swap selection requires particle IDs') from exc
    selected=_group(state,ids)
    if len(selected)>limit:raise ValueError('momentum swap selected group exceeds max_atoms')
    k=('x','y','z').index(axis);component=('x','y','z').index(velocity_axis);length=state.cell.lengths[k];low=[];middle=[]
    for i,pid in enumerate(state.ids):
        if pid not in selected:continue
        coord=state.positions[i][k]
        if wrapped and state.cell.periodic[k]:coord%=length
        if not 0.<=coord<length:continue
        fraction=coord/length;velocity=state.velocities[i][component]
        if fraction<1./bins and velocity>=0.:owners=low;desired=target;rank=-velocity
        elif .5<=fraction<.5+1./bins and velocity<=0.:owners=middle;desired=-target if target is not None else None;rank=velocity
        else:continue
        if target is not None:rank=abs(Fraction(velocity)-Fraction(desired))
        owners.append((rank,pid,i))
    low.sort();middle.sort();pairs=[];transfers=[];changed=[];velocities=list(state.velocities)
    for first,second in zip(low[:swaps],middle[:swaps]):
        i=first[2];j=second[2];vi=state.velocities[i][component];vj=state.velocities[j][component];reflected=_reflect((vi,0.,0.),(vj,0.,0.),(state.masses[i],state.masses[j]));rows=[]
        for owner,row in zip((i,j),reflected):
            velocity=list(state.velocities[owner]);velocity[component]=row[0];rows.append(tuple(velocity))
        velocities[i],velocities[j]=rows;pairs.append((state.ids[i],state.ids[j]));changed.extend((i,j));transfers.append(_measured(lambda:iter(((state.masses[i],rows[0][component]),(-state.masses[i],vi))),'momentum transfer'))
    current=replace(state,velocities=tuple(velocities)) if pairs else state
    def energy_terms():
        for i in changed:
            new=current.velocities[i][component];old=state.velocities[i][component]
            yield (.5,state.masses[i],new,new)
            yield (-.5,state.masses[i],old,old)
    energy=_measured(energy_terms,'kinetic change');momentum=[]
    for k in range(3):
        def terms():
            for i in changed:
                yield (state.masses[i],current.velocities[i][k])
                yield (-state.masses[i],state.velocities[i][k])
        momentum.append(_measured(terms,'momentum change'))
    transfer=_products(lambda:((v,) for v in transfers),'total momentum transfer')
    return MomentumSwap(current,tuple(pairs),tuple(transfers),transfer,energy,tuple(momentum),velocity_axis,axis,bins,target)
