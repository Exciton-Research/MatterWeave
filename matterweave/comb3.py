"""Third-generation COMB with complete conservative nonlinear charge response."""

from dataclasses import dataclass,field as dataclass_field
from itertools import product
from math import erfc,exp,pi,sqrt
from pathlib import Path
from types import MappingProxyType

from .comb import COMB
from .comb3_energy import Environment
from .comb3_library import Library,read_library
from .comb3_parameters import Parameters,read_records
from .core import particle_type,vector
from .interactions import _number
from .potentials import _VirialPotential
from .streitz import slater_integral


@dataclass(frozen=True)
class COMB3(_VirialPotential):
    """Polar-off COMB3, analytic Slater kernels and embedded C/O/H libraries.

    Cartesian and charge gradients differentiate the full energy, including
    coordination, radical and torsion terms. Complete directed records use
    symmetric endpoint averaging without atom-ID-dependent pair choices.
    """
    records: tuple
    type_elements: tuple = ()
    library: tuple = ()
    coupling: float = 14.399645
    alpha: float = .2
    coulomb_mode: str = 'energy_shift'
    total_charge: float = 0.
    particles: tuple = None
    tolerance: float = 1e-10
    max_iterations: int = 500
    equilibrate_charges: bool = True
    energy_scale: float = 1.
    field: tuple = (0.,0.,0.)
    cutoff: float = dataclass_field(init=False)
    _cache: object = dataclass_field(default=None,init=False,repr=False,compare=False)
    equilibrates_charges=True
    uses_charges=True

    def __post_init__(self):
        for name in ('coupling','alpha','total_charge','tolerance','energy_scale'):
            _number(getattr(self,name),'COMB3 '+name,positive=name in ('tolerance','energy_scale'),
                nonnegative=name in ('coupling','alpha'))
        if self.coulomb_mode not in ('energy_shift','force_shift'):
            raise ValueError('COMB3 coulomb_mode must be energy_shift or force_shift')
        if type(self.equilibrate_charges) is not bool or type(self.max_iterations) is not int or self.max_iterations<1:
            raise ValueError('COMB3 requires a true/false charge switch and positive iteration count')
        records=[]
        for row in self.records:
            if len(row)!=74 or any(not isinstance(e,str) or not e or not e.isascii() or any(c.isspace() for c in e) for e in row[:3]):
                raise ValueError('COMB3 records require three element names and 71 coefficients')
            for v in row[3:]:_number(v,'COMB3 coefficient')
            records.append(tuple(row[:3])+tuple(map(float,row[3:])))
        if not records:raise ValueError('COMB3 requires element-triplet coefficients')
        elements=tuple(dict.fromkeys(e for row in records for e in row[:3]))
        mapping=tuple(self.type_elements) or tuple(enumerate(elements,1));labels={};normalized=[]
        for label,element in mapping:
            label=particle_type(label)
            if element=='NULL':element=None
            if label in labels or (element is not None and element not in elements):
                raise ValueError('COMB3 types must map distinctly to supplied elements or NULL')
            labels[label]=element;normalized.append((label,element))
        active=set(labels.values())-{None}
        if not active:raise ValueError('COMB3 requires at least one included element')
        params={}
        for row in records:
            key=row[:3]
            if not set(key)<=active:continue
            if key in params:raise ValueError('duplicate COMB3 element triplet')
            params[key]=Parameters(key,row[3:])
        if any(key not in params for key in product(active,repeat=3)):
            raise ValueError('COMB3 requires every mapped element triplet')
        library=Library(self.library) if self.library else None
        needed=any(p.ang_flag or p.pcn_flag or p.rad_flag or p.tor_flag>0 for p in params.values())
        if needed and library is None:raise ValueError('COMB3 angular/coordination/radical/torsion terms require an embedded library')
        for p in params.values():
            if p.vdwflag:
                inner=p.short if p.vdwflag==1 else p.bigr-p.bigd
                if not inner<.95*p.vsig:raise ValueError('COMB3 dispersion switch requires an outer radius above the inner radius')
            if p.ielementgp==2 and p.curl>p.curl0 and not p.curlcut1<p.curlcut2:
                raise ValueError('COMB3 core-charge coordination window must increase')
        if self.particles is not None:
            ids=tuple(self.particles)
            if not ids or len(set(ids))!=len(ids) or any(type(i) is not int for i in ids):
                raise ValueError('COMB3 particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)
        object.__setattr__(self,'field',vector(self.field))
        object.__setattr__(self,'records',tuple(records));object.__setattr__(self,'type_elements',tuple(normalized))
        object.__setattr__(self,'library',library.records if library is not None else ())
        object.__setattr__(self,'_library',library)
        object.__setattr__(self,'_labels',MappingProxyType(labels));object.__setattr__(self,'_params',MappingProxyType(params))
        short=max(p.short for p in params.values());coul=max(p.coulcut for p in params.values())
        object.__setattr__(self,'_short_cutoff',short);object.__setattr__(self,'_coulomb_cutoff',coul)
        object.__setattr__(self,'cutoff',max(short,coul))
        point=erfc(self.alpha*coul)/coul
        derivative=(point/coul+2*self.alpha/sqrt(pi)*exp(-(self.alpha*coul)**2)/coul)/coul
        object.__setattr__(self,'_point_edge',point);object.__setattr__(self,'_point_force',derivative)
        edges={}
        for (a,b,_),p in params.items():
            key=tuple(sorted((p.esm,params[b,a,a].esm)))
            v,d=slater_integral(*key,coul);edges[key]=(v-1/coul,d+1/coul**2)
        object.__setattr__(self,'_slater_edges',MappingProxyType(edges))

    @classmethod
    def from_file(cls,path,*,type_elements=(),library_file=None,**options):
        records=read_records(path)
        type_elements=tuple(type_elements)
        active={e for _,e in type_elements if e not in (None,'NULL')} if type_elements else {e for r in records for e in r[:3]}
        needed=any(any(r[3+i] for i in (3,4,5)) or r[9]>0 for r in records if set(r[:3])<=active)
        library=read_library(library_file or Path(path).parent/'lib.comb3') if needed or library_file is not None else ()
        return cls(records,type_elements=type_elements,library=library,**options)

    def _environment(self,state,geometry=False):return Environment(self,state,geometry=geometry)

    validate_companions=COMB.validate_companions
    charge_gradient=COMB.charge_gradient
    _charge_measure=COMB._charge_measure
    solve=COMB.solve
    equilibrate=COMB.equilibrate
    evaluate_equilibrated=COMB.evaluate_equilibrated
    evaluate=COMB.evaluate
    evaluate_with_virial=COMB.evaluate_with_virial
    _evaluate=COMB._evaluate
