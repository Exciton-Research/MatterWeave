"""Second-generation COMB energy and complete nonlinear charge response."""

from dataclasses import dataclass,field as dataclass_field,replace
from itertools import product
from math import erfc,exp,fsum,isfinite,pi,sqrt
from types import MappingProxyType

from .comb_energy import Environment
from .comb_parameters import Parameters,read_records
from .core import Evaluation,particle_type,vector
from .differentiation import Scalar,reverse,value
from .interactions import _number
from .nonlinear_charges import minimize_charges
from .potentials import _VirialPotential
from .pressure import _add_outer
from .qeq import ChargeSolution
from .streitz import slater_integral


@dataclass(frozen=True)
class COMB(_VirialPotential):
    """Second-generation element-triplet COMB, with explicit energy conventions.

    Records contain three element names and 46 source COMB coefficients.
    The analytic Slater kernel replaces source interpolation. Cartesian and
    charge forces differentiate the same complete energy. Reduced elements
    select fixed variants of the source's history-dependent pure cutoffs.
    """
    records: tuple
    type_elements: tuple = ()
    coupling: float = 14.399645
    alpha: float = .2
    coulomb_mode: str = 'energy_shift'
    total_charge: float = 0.
    particles: tuple = None
    tolerance: float = 1e-10
    max_iterations: int = 500
    equilibrate_charges: bool = True
    energy_scale: float = 1.
    reduced_elements: tuple = ()
    field: tuple = (0.,0.,0.)
    cutoff: float = dataclass_field(init=False)
    _cache: object = dataclass_field(default=None,init=False,repr=False,compare=False)
    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        for name in ('coupling','alpha','total_charge','tolerance','energy_scale'):
            _number(getattr(self,name),'COMB '+name,positive=name in ('tolerance','energy_scale'),
                nonnegative=name in ('coupling','alpha'))
        if self.coulomb_mode not in ('energy_shift','force_shift'):
            raise ValueError('COMB coulomb_mode must be energy_shift or force_shift')
        if type(self.equilibrate_charges) is not bool or type(self.max_iterations) is not int or self.max_iterations<1:
            raise ValueError('COMB requires a true/false charge switch and positive iteration count')
        records=[]
        for row in self.records:
            if len(row)!=49 or any(not isinstance(e,str) or not e or not e.isascii() or any(c.isspace() for c in e) for e in row[:3]):
                raise ValueError('COMB records require three element names and 46 coefficients')
            for x in row[3:]:_number(x,'COMB coefficient')
            records.append(tuple(row[:3])+tuple(map(float,row[3:])))
        if not records:raise ValueError('COMB requires element-triplet coefficients')
        elements=tuple(dict.fromkeys(e for row in records for e in row[:3]))
        mapping=tuple(self.type_elements) or tuple(enumerate(elements,1))
        labels={};normalized=[]
        for label,element in mapping:
            label=particle_type(label)
            if element=='NULL':element=None
            if label in labels or (element is not None and element not in elements):
                raise ValueError('COMB types must map distinctly to supplied elements or NULL')
            labels[label]=element;normalized.append((label,element))
        active=set(labels.values())-{None}
        if not active:raise ValueError('COMB requires at least one included element')
        reduced=tuple(self.reduced_elements)
        if len(set(reduced))!=len(reduced) or any(e not in active for e in reduced):
            raise ValueError('COMB reduced_elements must name distinct included elements')
        params={}
        for row in records:
            key=row[:3]
            if not set(key)<=active:continue
            if key in params:raise ValueError('duplicate COMB element triplet')
            params[key]=Parameters(key,row[3:],reduced)
        if any(key not in params for key in product(active,repeat=3)):
            raise ValueError('COMB requires every mapped element triplet; select a fitted element subset')
        if self.particles is not None:
            ids=tuple(self.particles)
            if not ids or len(set(ids))!=len(ids) or any(type(i) is not int for i in ids):
                raise ValueError('COMB particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)
        object.__setattr__(self,'field',vector(self.field))
        object.__setattr__(self,'records',tuple(records))
        object.__setattr__(self,'type_elements',tuple(normalized))
        object.__setattr__(self,'reduced_elements',reduced)
        object.__setattr__(self,'_labels',MappingProxyType(labels))
        object.__setattr__(self,'_params',MappingProxyType(params))
        short=max(p.short for p in params.values());coul=max(p.coulcut for p in params.values())
        overlap=max(short,coul)
        object.__setattr__(self,'cutoff',overlap)
        object.__setattr__(self,'_short_cutoff',short)
        object.__setattr__(self,'_coulomb_cutoff',coul)
        object.__setattr__(self,'_overlap_cutoff',overlap)
        object.__setattr__(self,'_coordination_correction',any(p.hfocor>.0001 for p in params.values()))
        point=erfc(self.alpha*coul)/coul
        derivative=(point/coul+2*self.alpha/sqrt(pi)*exp(-(self.alpha*coul)**2)/coul)/coul
        object.__setattr__(self,'_point_edge',point)
        object.__setattr__(self,'_point_force',derivative)
        object.__setattr__(self,'_self_correction',-self.coupling*(self.alpha/sqrt(pi)+.5*point))
        edges={}
        for (a,b,_),p in params.items():
            first,second=p.esm1,params[b,a,a].esm1
            key=tuple(sorted((first,second)))
            v,d=slater_integral(first,second,overlap)
            edges[key]=(v-1/overlap,d+1/overlap**2)
        object.__setattr__(self,'_slater_edges',MappingProxyType(edges))

    @classmethod
    def from_file(cls,path,*,type_elements=(),**options):
        return cls(read_records(path),type_elements=type_elements,**options)

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('COMB includes its complete charge energy; remove additional charge-dependent models')

    def charge_gradient(self,state,charges=None):
        env=self._environment(state)
        return tuple(self.energy_scale*x for x in self._charge_measure(env,
            tuple(state.charges if charges is None else charges))[1])

    def _charge_measure(self,env,charges):
        if len(charges)!=len(env.state.ids):raise ValueError('COMB charges must match the particle count')
        for q in charges:_number(q,'COMB charge')
        tape=[];leaves=tuple(Scalar(q,tape) for q in charges)
        try:
            energy=env.energy(leaves,anchored=True)
            reverse(energy)
            return value(energy),tuple(q.gradient for q in leaves)
        finally:tape.clear()

    def _environment(self,state,geometry=False):
        return Environment(self,state,geometry=geometry)

    def solve(self,state):
        if not self.equilibrate_charges:
            return ChargeSolution(tuple(state.charges),0,0.,0.)
        try:included={i for i,t in enumerate(state.types) if self._labels[t] is not None}
        except KeyError as exc:raise ValueError('particle type has no COMB element mapping') from exc
        if self.particles is None:indices=tuple(sorted(included))
        else:
            selected=set(self.particles)
            if not selected<=set(state.ids):raise ValueError('COMB particles contain unknown IDs')
            indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
            if not set(indices)<=included:raise ValueError('COMB variable charges require included element sites')
        selected=set(indices)
        key=(state.ids,state.types,state.positions,state.cell,tuple(q for i,q in enumerate(state.charges) if i not in selected))
        if self._cache is not None and self._cache[0]==key:return self._cache[1]
        env=self._environment(state)
        solution=minimize_charges(lambda q:self._charge_measure(env,q),state.charges,indices,self.total_charge,
            self.tolerance,self.max_iterations)
        object.__setattr__(self,'_cache',(key,solution))
        return solution

    def equilibrate(self,state):
        return self.solve(state).charges

    def evaluate_equilibrated(self,state,*,virial=False):
        tally=[0.]*6 if virial else None
        result=self._evaluate(state,tally)
        return replace(result,virial=tuple(tally)) if virial else result

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

    def _evaluate(self,state,tally):
        env=self._environment(state,geometry=True)
        energy=env.energy(state.charges)
        reverse(energy)
        env.tape.clear()
        forces=[[0.,0.,0.] for _ in state.ids]
        for i,j,delta,leaves in env.leaves:
            addition=tuple(-self.energy_scale*x.gradient for x in leaves)
            for axis,x in enumerate(addition):
                forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:_add_outer(tally,delta,addition)
        lower=list(tally[3:]) if tally is not None else None
        for i in env.atomic:
            addition=tuple(self.energy_scale*state.charges[i]*x for x in self.field)
            for axis,x in enumerate(addition):forces[i][axis]+=x
            if tally is not None:
                _add_outer(tally,state.positions[i],addition)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k]+=state.positions[i][a]*addition[b]
        energy=self.energy_scale*value(energy)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('COMB energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)),charges=state.charges,
            virial_lower=tuple(lower) if lower is not None else None)
