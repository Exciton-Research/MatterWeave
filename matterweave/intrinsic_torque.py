"""Prescribed space-frame torques on selected finite-size particles."""

from dataclasses import dataclass,field
from itertools import islice

from .expressions import RadialExpression

from .core import Evaluation
from .gyration_spring import _particles
from .interactions import _number
from .mass_rotation import _sum
from .potentials import _VirialPotential
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer
from .velocity_initialization import _position


@dataclass(frozen=True)
class IntrinsicTorque(_VirialPotential):
    """Add prescribed per-owner world torque on scheduled force evaluations.

    Source addtorque/atom field convention. Regions use primary
    coordinates and State.step; every gates the force evaluation itself.
    No collective force couple, potential energy or virial is supplied.
    """
    torque: tuple
    particles: tuple = None
    every: int = 1
    region: object = None
    max_atoms: int = 1000000
    parameters: tuple = ()
    max_operations: int = 10000000
    _formulas: object = field(init=False,repr=False,compare=False)

    dynamics_only = True

    def __post_init__(self):
        try:values=tuple(islice(iter(self.torque),4))
        except TypeError as exc:raise ValueError('intrinsic torque requires three components') from exc
        if len(values)!=3:raise ValueError('intrinsic torque requires three components')
        inputs=('x','y','z','xu','yu','zu','vx','vy','vz','id','type','mass','q')
        try:parameters=tuple(islice(iter(self.parameters),257))
        except TypeError as exc:raise ValueError('torque parameters require name/value pairs') from exc
        if len(parameters)>256:raise ValueError('torque expressions allow at most 256 parameters')
        rows=[]
        for row in parameters:
            try:row=tuple(islice(iter(row),3))
            except TypeError as exc:raise ValueError('torque parameters require name/value pairs') from exc
            if len(row)!=2:raise ValueError('torque parameters require name/value pairs')
            rows.append(row)
        parameters=RadialExpression('0',rows,coordinate='s',inputs=inputs).parameters;formulas=[]
        for value in values:
            if isinstance(value,str):
                formula=RadialExpression(value,parameters,coordinate='s',inputs=inputs)
                if any(op=='rc' for op,args in formula.instructions):raise ValueError('torque expressions do not define rc')
                formulas.append(formula)
            else:_number(value,'intrinsic torque component');formulas.append(None)
        limit=_positive_integer(self.max_atoms,'max_atoms');every=_positive_integer(self.every,'torque interval');region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        object.__setattr__(self,'torque',tuple(v if isinstance(v,str) else float(v) for v in values));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formulas',tuple(formulas));object.__setattr__(self,'max_operations',_positive_integer(self.max_operations,'max_operations'));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'every',every);object.__setattr__(self,'particles',_particles(self.particles,limit));object.__setattr__(self,'region',region)

    def _evaluate(self,state,tally):
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('intrinsic torque selected group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('intrinsic torque selection contains missing particle IDs')
        forces=((0.,)*3,)*len(state.ids)
        if state.step%self.every or not selected or not any(self.torque):return Evaluation(0.,forces)
        if self.region is not None:selected=set(region_particle_ids(state,self.region,ids=selected,max_atoms=self.max_atoms))
        cost=sum(len(f.instructions) for f in self._formulas if f is not None)
        if len(selected)*cost>self.max_operations:raise ValueError('torque expression work exceeds max_operations')
        torques=[]
        for i,pid in enumerate(state.ids):
            active=pid in selected
            value=self._values(state,i) if active else (0.,)*3
            if any(value) and (state.radii is None and (state.semiaxes is None or not any(state.semiaxes[i]))):raise ValueError('intrinsic torque requires selected finite-size particles')
            torques.append(value)
        return Evaluation(0.,forces,torques=tuple(torques) if any(any(row) for row in torques) else None)

    def _values(self,state,index):
        if not any(self._formulas):return self.torque
        names={args for formula in self._formulas if formula is not None for op,args in formula.instructions if op=='input'};point=state.positions[index]
        if names.intersection(('x','y','z')):
            wrapped=tuple(v%length if active else v for v,length,active in zip(point,state.cell.lengths,state.cell.periodic)) if state.cell is not None and not any(state.cell.tilts) else _position(state,index,True)
        else:wrapped=point
        variables=dict(zip(('x','y','z'),wrapped));variables.update(zip(('xu','yu','zu'),point));variables.update(zip(('vx','vy','vz'),state.velocities[index]));variables.update(id=state.ids[index],type=state.types[index],mass=state.masses[index],q=state.charges[index])
        try:step=float(state.step) if any(op=='r' for f in self._formulas if f is not None for op,args in f.instructions) else 0.
        except OverflowError as exc:raise ValueError('torque expression step is not representable') from exc
        return tuple(formula.at(step,0.,differentiate=False,variables=variables)[0] if formula is not None else value for value,formula in zip(self.torque,self._formulas))

    def total_torque(self,state):
        result=self.evaluate(state)
        return tuple(_sum(row[k] for row in result.torques) for k in range(3)) if result.torques is not None else (0.,)*3
