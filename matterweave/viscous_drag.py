"""Laboratory-frame translational Stokes drag for selected particle centers."""

from dataclasses import dataclass
from itertools import islice

from .core import Evaluation,particle_type
from .gyration_spring import _particles
from .heat_flux import _contract
from .interactions import _number
from .mass_rotation import _sum
from .potentials import _VirialPotential
from .structure import _positive_integer


@dataclass(frozen=True)
class ViscousDrag(_VirialPotential):
    """Apply F=-gamma*type_scale*v, without spin damping or potential energy.

    Coefficients follow source viscous's signed force/velocity convention.
    Default virial excludes the external bath; position includes the full
    applied-force moment about the origin. This is a dynamics-only model.
    """
    gamma: float
    particles: tuple = None
    type_scales: tuple = ()
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    dynamics_only = True
    velocity_dependent = True

    def __post_init__(self):
        _number(self.gamma,'viscous drag');limit=_positive_integer(self.max_atoms,'max_atoms')
        if self.virial_mode not in ('none','position'):raise ValueError('viscous drag virial_mode must be none or position')
        try:rows=tuple(islice(iter(self.type_scales),limit+1))
        except TypeError as exc:raise ValueError('viscous drag type scales require type/ratio rows') from exc
        if len(rows)>limit:raise ValueError('viscous drag type scales exceed max_atoms')
        normalized=[]
        for row in rows:
            try:row=tuple(islice(iter(row),3))
            except TypeError as exc:raise ValueError('viscous drag type scales require type/ratio rows') from exc
            if len(row)!=2:raise ValueError('viscous drag type scales require type/ratio rows')
            kind=particle_type(row[0]);_number(row[1],'viscous drag type ratio');normalized.append((kind,float(row[1])))
        if len({kind for kind,value in normalized})!=len(normalized):raise ValueError('viscous drag type scales must be unique')
        object.__setattr__(self,'gamma',float(self.gamma));object.__setattr__(self,'type_scales',tuple(sorted(normalized)));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _owners(self,state):
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('viscous drag selected group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('viscous drag selection contains missing particle IDs')
        return tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]))

    def _evaluate(self,state,tally):
        indices=self._owners(state);table=dict(self.type_scales);forces=[(0.,)*3]*len(state.ids)
        if self.gamma:
            for i in indices:
                scale=table.get(state.types[i],1.);forces[i]=tuple(_contract(lambda:iter(((-self.gamma,scale,v),)),()) for v in state.velocities[i])
        lower=None
        if tally is not None and self.virial_mode=='position':
            components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=tuple(_contract(lambda:((state.positions[i][a],forces[i][b]) for i in indices),()) for a,b in components)
            for k,value in enumerate(moments[:6]):tally[k]+=value
            lower=moments[6:]
        return Evaluation(0.,tuple(forces),virial_lower=lower)

    def total_force(self,state):
        result=self.evaluate(state)
        return tuple(_sum(row[k] for row in result.forces) for k in range(3))

    def dissipation_rate(self,state):
        """Positive translational power removed; negative means active drive."""
        indices=self._owners(state);table=dict(self.type_scales)
        if not self.gamma:return 0.
        return _contract(lambda:((self.gamma,table.get(state.types[i],1.),v,v) for i in indices for v in state.velocities[i]),())
