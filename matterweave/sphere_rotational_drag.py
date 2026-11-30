"""Viscous sphere-spin damping with dimensional torque and power products."""

from dataclasses import dataclass,field
from itertools import islice

from .core import Evaluation,particle_type
from .expressions import RadialExpression
from .gyration_spring import _particles
from .heat_flux import _contract
from .interactions import _number
from .mass_rotation import _sum
from .potentials import _VirialPotential
from .structure import _positive_integer
from .velocity_initialization import _position


@dataclass(frozen=True)
class SphereRotationalDrag(_VirialPotential):
    """Apply per-owner torque -gamma*scale*omega without a potential energy.

    Source viscous/sphere scaling permits signed coefficients. Positive
    products drain spin energy; negative products amplify it. Coefficients
    may use a type table or a bounded scalar expression, exclusively.
    """
    gamma: float
    particles: tuple = None
    type_scales: tuple = ()
    scale: object = None
    parameters: tuple = ()
    max_atoms: int = 1000000
    max_operations: int = 10000000
    _formula: object = field(init=False,repr=False,compare=False)

    dynamics_only = True
    velocity_dependent = True
    requires_spheres = True

    def __post_init__(self):
        _number(self.gamma,'sphere rotational drag');limit=_positive_integer(self.max_atoms,'max_atoms');budget=_positive_integer(self.max_operations,'max_operations')
        try:rows=tuple(islice(iter(self.type_scales),limit+1));parameters=tuple(islice(iter(self.parameters),257))
        except TypeError as exc:raise ValueError('rotational drag scales/parameters require rows') from exc
        if len(rows)>limit or len(parameters)>256:raise ValueError('rotational drag scale/parameter count exceeds its bound')
        normalized=[]
        for row in rows:
            try:row=tuple(islice(iter(row),3))
            except TypeError as exc:raise ValueError('rotational drag type scales require type/ratio rows') from exc
            if len(row)!=2:raise ValueError('rotational drag type scales require type/ratio rows')
            kind=particle_type(row[0]);_number(row[1],'rotational drag type ratio');normalized.append((kind,float(row[1])))
        if len({row[0] for row in normalized})!=len(normalized):raise ValueError('rotational drag type scales must be unique')
        if rows and self.scale is not None:raise ValueError('choose type scales or a particle scale for rotational drag')
        inputs=('x','y','z','xu','yu','zu','vx','vy','vz','id','type','mass','q','radius');parameter_rows=[]
        for row in parameters:
            try:row=tuple(islice(iter(row),3))
            except TypeError as exc:raise ValueError('drag parameters require name/value rows') from exc
            if len(row)!=2:raise ValueError('drag parameters require name/value rows')
            parameter_rows.append(row)
        parameters=RadialExpression('0',parameter_rows,coordinate='s',inputs=inputs).parameters;formula=None;scale=self.scale
        if isinstance(scale,str):
            formula=RadialExpression(scale,parameters,coordinate='s',inputs=inputs)
            if any(op=='rc' for op,args in formula.instructions):raise ValueError('drag scale expressions do not define rc')
        elif scale is not None:_number(scale,'rotational drag scale');scale=float(scale)
        object.__setattr__(self,'gamma',float(self.gamma));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'max_operations',budget);object.__setattr__(self,'type_scales',tuple(sorted(normalized)));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formula',formula);object.__setattr__(self,'scale',scale);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _owners(self,state):
        if state.radii is None:raise ValueError('rotational drag requires finite-size spheres')
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('rotational drag selected group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('rotational drag selection contains missing particle IDs')
        if self.gamma and self._formula is not None and len(selected)*len(self._formula.instructions)>self.max_operations:raise ValueError('rotational drag expression work exceeds max_operations')
        return tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]))

    def _scale_at(self,state,index,table):
        if self.type_scales:return table.get(state.types[index],1.)
        if self._formula is None:return 1. if self.scale is None else self.scale
        names={args for op,args in self._formula.instructions if op=='input'};point=state.positions[index]
        if names.intersection(('x','y','z')):wrapped=tuple(v%length if active else v for v,length,active in zip(point,state.cell.lengths,state.cell.periodic)) if state.cell is not None and not any(state.cell.tilts) else _position(state,index,True)
        else:wrapped=point
        values=dict(zip(('x','y','z'),wrapped));values.update(zip(('xu','yu','zu'),point));values.update(zip(('vx','vy','vz'),state.velocities[index]));values.update(id=state.ids[index],type=state.types[index],mass=state.masses[index],q=state.charges[index],radius=state.radii[index])
        try:step=float(state.step) if any(op=='r' for op,args in self._formula.instructions) else 0.
        except OverflowError as exc:raise ValueError('drag expression step is not representable') from exc
        return self._formula.at(step,0.,differentiate=False,variables=values)[0]

    def _evaluate(self,state,tally):
        indices=self._owners(state);forces=((0.,)*3,)*len(state.ids)
        if not self.gamma or not indices:return Evaluation(0.,forces)
        table=dict(self.type_scales);torques=[(0.,)*3]*len(state.ids)
        for i in indices:
            scale=self._scale_at(state,i,table);torques[i]=tuple(_contract(lambda:iter(((-self.gamma,scale,v),)),()) for v in state.angular_velocities[i])
        return Evaluation(0.,forces,torques=tuple(torques))

    def total_torque(self,state):
        result=self.evaluate(state)
        return tuple(_sum(row[k] for row in result.torques) for k in range(3)) if result.torques is not None else (0.,)*3

    def dissipation_rate(self,state):
        """Positive spin power removed; negative values represent active drive."""
        indices=self._owners(state);table=dict(self.type_scales)
        if not self.gamma:return 0.
        scales=tuple(self._scale_at(state,i,table) for i in indices)
        return _contract(lambda:((self.gamma,scale,v,v) for i,scale in zip(indices,scales) for v in state.angular_velocities[i]),())
