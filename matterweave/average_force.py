"""Ordered arithmetic averaging of group forces with equal-style offsets."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice

from .core import Evaluation
from .cundall_damping import _rounded as _products
from .expressions import RadialExpression
from .force_override import _forces
from .gyration_spring import _particles
from .interactions import _number
from .region_kinetics import region_particle_ids
from .regions import region_from_spec,region_spec
from .structure import _positive_integer


def _rounded(terms,quantity):return _products(terms,quantity,prefix='average force')


def _mean(values):
    values=tuple(values)
    if not values:return Fraction(0)
    return sum((Fraction(float(v)) for v in values),Fraction(0))/len(values)


def _value(exact,quantity):
    try:return float(exact)
    except OverflowError as exc:raise ValueError('average force '+quantity+' is not representable') from exc


@dataclass(frozen=True)
class AverageForceResponse:
    """Averaged arrays, active IDs, pre/post totals, mean, offsets and work."""
    forces: tuple
    ids: tuple
    original_force: tuple
    mean_force: tuple
    offsets: tuple
    resulting_force: tuple
    force_change: tuple
    mechanical_power_change: float


@dataclass(frozen=True)
class AverageForce:
    """Replace selected components by group mean plus an equal-style offset.

    None preserves a component; zero averages without an added offset.
    The mean is arithmetic per owner, without mass weighting. In an ordered
    native sequence only preceding forces are averaged. Torques are intact.
    """
    force: tuple
    particles: tuple = None
    region: object = None
    parameters: tuple = ()
    max_atoms: int = 1000000
    max_operations: int = 10000000
    _formulas: object = field(init=False,repr=False,compare=False)

    dynamics_only=True
    velocity_dependent=True
    force_modifier=True

    def __post_init__(self):
        try:values=tuple(islice(iter(self.force),4));parameters=tuple(islice(iter(self.parameters),257))
        except TypeError as exc:raise ValueError('average force requires three components and parameter rows') from exc
        if len(values)!=3 or len(parameters)>256:raise ValueError('average force requires three components and at most 256 parameters')
        rows=[]
        for row in parameters:
            try:row=tuple(islice(iter(row),3))
            except TypeError as exc:raise ValueError('average force parameters require name/value rows') from exc
            if len(row)!=2:raise ValueError('average force parameters require name/value rows')
            rows.append(row)
        inputs=('lx','ly','lz','volume');parameters=RadialExpression('0',rows,coordinate='s',inputs=inputs).parameters;formulas=[]
        for value in values:
            if isinstance(value,str):
                formula=RadialExpression(value,parameters,coordinate='s',inputs=inputs)
                if any(op=='rc' for op,args in formula.instructions):raise ValueError('average force offsets do not define rc')
                formulas.append(formula)
            else:
                if value is not None:_number(value,'average force offset')
                formulas.append(None)
        region=region_from_spec(self.region) if isinstance(self.region,dict) else self.region
        if region is not None:region_spec(region)
        limit=_positive_integer(self.max_atoms,'max_atoms');object.__setattr__(self,'force',tuple(v if v is None or isinstance(v,str) else float(v) for v in values));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formulas',tuple(formulas));object.__setattr__(self,'region',region);object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'max_operations',_positive_integer(self.max_operations,'max_operations'));object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _offsets(self,state):
        names={args for f in self._formulas if f is not None for op,args in f.instructions if op=='input'};variables={}
        if names:
            if state.cell is None:raise ValueError('average force geometry offsets require a cell')
            for k,name in enumerate(('lx','ly','lz')):
                if name in names:variables[name]=state.cell.lengths[k]
            if 'volume' in names:variables['volume']=state.cell.volume
        try:step=float(state.step) if any(op=='r' for f in self._formulas if f is not None for op,args in f.instructions) else 0.
        except OverflowError as exc:raise ValueError('average force step is not representable') from exc
        return tuple(f.at(step,0.,differentiate=False,variables=variables)[0] if f is not None else value for value,f in zip(self.force,self._formulas))

    def _arrays(self,state,forces):
        if len(state.ids)>self.max_atoms:raise ValueError('average force particle count exceeds max_atoms')
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('average force selection contains missing particle IDs')
        if self.region is not None:selected=set(region_particle_ids(state,self.region,ids=selected,max_atoms=self.max_atoms))
        cost=3*len(selected)+sum(len(f.instructions) for f in self._formulas if f is not None)
        if selected and cost>self.max_operations:raise ValueError('average force work exceeds max_operations')
        old=_forces(forces,len(state.ids));indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);new=list(old);means=tuple(_mean(old[i][k] for i in indices) for k in range(3));offsets=self._offsets(state) if indices else (None,)*3;target=tuple(_value(mean+Fraction(float(offset)),'component') if offset is not None else None for mean,offset in zip(means,offsets))
        for i in indices:new[i]=tuple(value if value is not None else original for value,original in zip(target,old[i]))
        return old,tuple(new),indices,means,offsets

    def apply(self,state,forces=None):
        """Return averaged arrays and explicit extensive work diagnostics."""
        old,new,indices,means,offsets=self._arrays(state,forces);before=tuple(_rounded(((old[i][k],) for i in indices),'original force') for k in range(3));after=tuple(_rounded(((new[i][k],) for i in indices),'resulting force') for k in range(3));change=tuple(_rounded((values for i in indices for values in ((new[i][k],),(-old[i][k],))),'force change') for k in range(3));power=_rounded((values for i in indices for a,b,v in zip(new[i],old[i],state.velocities[i]) for values in ((a,v),(-b,v))),'mechanical power change')
        return AverageForceResponse(new,tuple(state.ids[i] for i in indices),before,tuple(map(float,means)),offsets,after,change,power)

    def _modify_forces(self,state,forces,torques):
        old,new,indices,means,offsets=self._arrays(state,forces)
        return new,torques

    def evaluate(self,state):
        old,new,indices,means,offsets=self._arrays(state,None)
        return Evaluation(0.,new)

    def evaluate_with_virial(self,state):
        old,new,indices,means,offsets=self._arrays(state,None)
        return Evaluation(0.,new,(0.,)*6)
