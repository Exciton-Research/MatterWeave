"""Independent harmonic tethers to captured unwrapped particle positions."""

from dataclasses import dataclass
from itertools import islice
from numbers import Integral

from .chunk_springs import _outer
from .core import Evaluation
from .gyration_spring import _particles
from .interactions import _number
from .mass_rotation import _product,_sum
from .potentials import _VirialPotential
from .structure import _positive_integer


@dataclass(frozen=True)
class ParticleSprings(_VirialPotential):
    """U=K*sum(projected displacement**2)/2 about fixed per-ID origins.

    from_state captures unwrapped primary centers. The default xyz
    direction can be x, y, z, xy, xz or yz. Default virial is excluded;
    position includes full affine work about the fixed reference origins.
    """
    stiffness: float
    reference_positions: tuple
    direction: str = 'xyz'
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    def __post_init__(self):
        _number(self.stiffness,'particle spring stiffness',nonnegative=True);limit=_positive_integer(self.max_atoms,'max_atoms')
        if self.direction not in ('xyz','xy','xz','yz','x','y','z'):raise ValueError('particle spring direction must be xyz, xy, xz, yz, x, y or z')
        if self.virial_mode not in ('none','position'):raise ValueError('particle spring virial_mode must be none or position')
        try:rows=tuple(islice(iter(self.reference_positions),limit+1))
        except TypeError as exc:raise ValueError('particle springs require reference ID,x,y,z rows') from exc
        if len(rows)>limit:raise ValueError('particle spring reference exceeds max_atoms')
        normalized=[]
        for row in rows:
            try:row=tuple(islice(iter(row),5))
            except TypeError as exc:raise ValueError('particle spring reference requires ID,x,y,z rows') from exc
            if len(row)!=4 or isinstance(row[0],bool) or not isinstance(row[0],Integral):raise ValueError('particle spring reference requires ID,x,y,z rows')
            for value in row[1:]:_number(value,'particle spring reference coordinate')
            normalized.append((int(row[0]),*map(float,row[1:])))
        if len({row[0] for row in normalized})!=len(normalized):raise ValueError('particle spring reference requires distinct IDs')
        object.__setattr__(self,'reference_positions',tuple(sorted(normalized)));object.__setattr__(self,'stiffness',float(self.stiffness));object.__setattr__(self,'max_atoms',limit)

    @classmethod
    def from_state(cls,state,*,stiffness,particles=None,direction='xyz',virial_mode='none',max_atoms=1000000):
        limit=_positive_integer(max_atoms,'max_atoms');selected=_particles(particles,limit);lookup={pid:i for i,pid in enumerate(state.ids)}
        if selected is None:selected=state.ids
        if len(selected)>limit:raise ValueError('particle spring reference exceeds max_atoms')
        if any(pid not in lookup for pid in selected):raise ValueError('particle spring capture contains missing particle IDs')
        return cls(stiffness,tuple((pid,*state.positions[lookup[pid]]) for pid in selected),direction,virial_mode,limit)

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[(0.,)*3]*len(state.ids);energies=[];components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=[[] for pair in components] if tally is not None and self.virial_mode=='position' else None
        for pid,*origin in self.reference_positions:
            if pid not in lookup:raise ValueError('particle spring reference contains missing particle IDs')
            if not self.stiffness:continue
            i=lookup[pid];position=state.positions[i];delta=tuple(_sum((v,-before)) if axis in self.direction else 0. for axis,v,before in zip('xyz',position,origin));forces[i]=tuple(_product(-self.stiffness,value) for value in delta);energies.extend(_product(.5,self.stiffness,value,value) for value in delta)
            if moments is not None:
                for values,(a,b) in zip(moments,components):values.append(_outer(self.stiffness,delta[b],position[a],0.))
        lower=None
        if moments is not None:
            values=tuple(_sum(row) for row in moments)
            for k,value in enumerate(values[:6]):tally[k]+=value
            lower=values[6:]
        return Evaluation(_sum(energies),tuple(forces),virial_lower=lower)
