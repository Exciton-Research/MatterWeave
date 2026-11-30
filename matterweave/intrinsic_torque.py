"""Constant space-frame torques on selected finite-size particles."""

from dataclasses import dataclass
from itertools import islice

from .core import Evaluation
from .gyration_spring import _particles
from .interactions import _number
from .mass_rotation import _sum
from .potentials import _VirialPotential
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer


@dataclass(frozen=True)
class IntrinsicTorque(_VirialPotential):
    """Add a constant per-owner world torque on scheduled force evaluations.

    Source addtorque/atom constant-field convention. Regions use primary
    coordinates and State.step; every gates the force evaluation itself.
    No collective force couple, potential energy or virial is supplied.
    """
    torque: tuple
    particles: tuple = None
    every: int = 1
    region: object = None
    max_atoms: int = 1000000

    dynamics_only = True

    def __post_init__(self):
        try:values=tuple(islice(iter(self.torque),4))
        except TypeError as exc:raise ValueError('intrinsic torque requires three components') from exc
        if len(values)!=3:raise ValueError('intrinsic torque requires three components')
        for value in values:_number(value,'intrinsic torque component')
        limit=_positive_integer(self.max_atoms,'max_atoms');every=_positive_integer(self.every,'torque interval');region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        object.__setattr__(self,'torque',tuple(map(float,values)));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'every',every);object.__setattr__(self,'particles',_particles(self.particles,limit));object.__setattr__(self,'region',region)

    def _evaluate(self,state,tally):
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('intrinsic torque selected group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('intrinsic torque selection contains missing particle IDs')
        forces=((0.,)*3,)*len(state.ids)
        if state.step%self.every or not selected or not any(self.torque):return Evaluation(0.,forces)
        if self.region is not None:selected=set(region_particle_ids(state,self.region,ids=selected,max_atoms=self.max_atoms))
        torques=[]
        for i,pid in enumerate(state.ids):
            active=pid in selected
            if active and (state.radii is None and (state.semiaxes is None or not any(state.semiaxes[i]))):raise ValueError('intrinsic torque requires selected finite-size particles')
            torques.append(self.torque if active else (0.,)*3)
        return Evaluation(0.,forces,torques=tuple(torques) if selected else None)

    def total_torque(self,state):
        result=self.evaluate(state)
        return tuple(_sum(row[k] for row in result.torques) for k in range(3)) if result.torques is not None else (0.,)*3
