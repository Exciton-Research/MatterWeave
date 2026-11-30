"""Embedded-ion charges, screened coupling and source-compatible splines."""

from dataclasses import dataclass,fields
from itertools import combinations,combinations_with_replacement
from math import erfc,exp,fsum,hypot,isfinite,pi,sqrt
from numbers import Integral
from types import MappingProxyType

from .core import Evaluation,particle_type
from .covalent_images import _ActiveSites
from .eam import _Table
from .interactions import _number
from .neighbors import neighbor_pairs,image_pairs,_check_search
from .potentials import _VirialPotential
from .pressure import _add_outer


class _Spline(_Table):
    def __init__(self,values,spacing):
        super().__init__(values,spacing);self.slopes=self.slopes[:-1]+(0.,)

    def at(self,r):
        location=r*(1/self.spacing)+1.;m=min(int(location),len(self.values)-1);t=min(location-m,1.);i=max(0,m-1);values,slopes=self.values,self.slopes
        b=slopes[i];difference=values[i+1]-values[i];c=3*difference-2*b-slopes[i+1];d=b+slopes[i+1]-2*difference
        return ((d*t+c)*t+b)*t+values[i],((3*d/self.spacing*t+2*c/self.spacing)*t+b/self.spacing)


@dataclass(frozen=True)
class _Pair:
    cut_phi_a: float
    cut_phi_r: float
    Eb: float
    r0: float
    alpha: float
    beta: float
    cut_eta: float
    A_eta: float
    start_eta: float
    cut_psi: float
    A_psi: float
    zeta: float
    start_psi: float
    kind: int

    def __post_init__(self):
        for field in fields(self):
            name=field.name;value=getattr(self,name)
            _number(value,'EIM '+name,nonnegative=name not in ('Eb','A_eta','A_psi'))
            object.__setattr__(self,name,float(value))
        if self.kind not in (1.,2.):raise ValueError('EIM pair function kind must be one or two')
        object.__setattr__(self,'kind',int(self.kind))
        if self.Eb and (self.cut_phi_a or self.cut_phi_r):
            if not self.r0 or self.alpha==self.beta or (self.kind==2 and (not self.alpha or not self.beta)):
                raise ValueError('active EIM pair laws require positive r0 and distinct valid exponents')
            for cutoff in (self.cut_phi_a,self.cut_phi_r):
                if cutoff and cutoff<=self.r0:raise ValueError('EIM pair cutoffs must exceed their reference distance')
        for amplitude,start,cutoff in ((self.A_eta,self.start_eta,self.cut_eta),(self.A_psi,self.start_psi,self.cut_psi)):
            if amplitude and cutoff and start>=cutoff:raise ValueError('active EIM taper starts must lie below their cutoffs')

    @property
    def cutoff(self):return max(self.cut_phi_a,self.cut_phi_r,self.cut_eta,self.cut_psi)


@dataclass(frozen=True)
class EIM(_VirialPotential):
    """EIM element metadata and symmetric pair records.

    Element rows: name,Z,mass,chi,atomic_radius,ionic_radius,Ec,q0.
    Pair rows: i,j,cut_phi_a,cut_phi_r,Eb,r0,alpha,beta,cut_eta,A_eta,
    start_eta,cut_psi,A_psi,zeta,start_psi,kind. Default splines follow
    the source's 5000-point grid and .2 core clamp. Analytic mode evaluates
    the underlying functions and their derivatives with the same controls.
    """
    elements: tuple
    pairs: tuple
    global_parameters: tuple = (2.,-1.645,1.645)
    type_elements: tuple = ()
    mode: str = 'spline'
    grid_points: int = 5000
    core_radius: float = .2
    search: str = 'auto'
    max_images: int = 100000
    max_pairs: int = 1000000
    max_table_values: int = 10000000

    def __post_init__(self):
        if self.mode not in ('spline','analytic'):raise ValueError('EIM mode must be spline or analytic')
        for name in ('grid_points','max_images','max_pairs','max_table_values'):
            value=getattr(self,name)
            minimum=5 if name=='grid_points' else 1
            if isinstance(value,bool) or not isinstance(value,Integral) or value<minimum:raise ValueError(f'EIM {name} must be an integer of at least {minimum}')
            object.__setattr__(self,name,int(value))
        _number(self.core_radius,'EIM core radius',nonnegative=True);object.__setattr__(self,'core_radius',float(self.core_radius))
        global_values=tuple(self.global_parameters)
        if len(global_values)!=3:raise ValueError('EIM global parameters require division and two taper arguments')
        for value in global_values:_number(value,'EIM global parameter')
        if global_values[1]>=global_values[2]:raise ValueError('EIM taper arguments must be increasing')
        if erfc(global_values[1])==erfc(global_values[2]):raise ValueError('EIM taper arguments need a representable Gaussian integral')
        object.__setattr__(self,'global_parameters',tuple(map(float,global_values)));metadata={};rows=[]
        for row in self.elements:
            if len(row)!=8 or not isinstance(row[0],str) or not row[0] or not row[0].isascii() or any(c.isspace() for c in row[0]):raise ValueError('EIM elements require a name and seven metadata values')
            if row[0] in metadata:raise ValueError('duplicate EIM element')
            for value in row[1:]:_number(value,'EIM element metadata')
            if row[1]<0 or row[1]!=int(row[1]) or row[2]<=0:raise ValueError('EIM atomic numbers must be nonnegative integers and masses positive')
            values=(int(row[1]),*map(float,row[2:]));metadata[row[0]]=values;rows.append((row[0],*values))
        if not metadata:raise ValueError('EIM requires element metadata')
        params={}
        for row in self.pairs:
            if len(row)!=16 or any(name not in metadata for name in row[:2]):raise ValueError('EIM pair rows require two known elements and fourteen parameters')
            key=tuple(sorted(row[:2]))
            if key in params:raise ValueError('duplicate EIM element pair')
            params[key]=_Pair(*row[2:])
        labels={};mapping=[]
        for t,name in self.type_elements or tuple(enumerate(metadata,1)):
            t=particle_type(t);name=None if name=='NULL' else name
            if t in labels or (name is not None and name not in metadata):raise ValueError('invalid EIM particle type mapping')
            labels[t]=name;mapping.append((t,name))
        active=sorted(set(labels.values())-{None})
        if not active or any(key not in params for key in combinations_with_replacement(active,2)):raise ValueError('EIM requires every active element pair')
        cutoff=max(params[key].cutoff for key in combinations_with_replacement(active,2));_check_search(cutoff or 1.,self.search)
        object.__setattr__(self,'elements',tuple(rows));object.__setattr__(self,'pairs',tuple((*key,*(getattr(p,f.name) for f in fields(p))) for key,p in sorted(params.items())))
        object.__setattr__(self,'type_elements',tuple(mapping));object.__setattr__(self,'_metadata',MappingProxyType(metadata));object.__setattr__(self,'_parameters',MappingProxyType(params));object.__setattr__(self,'_labels',MappingProxyType(labels));object.__setattr__(self,'_cutoff',cutoff)
        tables={}
        if self.mode=='spline' and cutoff:
            keys=tuple(combinations_with_replacement(active,2))
            if 3*len(keys)*self.grid_points>self.max_table_values:raise ValueError('EIM spline samples exceed max_table_values; increase it explicitly')
            spacing=cutoff/(self.grid_points-1.)
            _number(spacing,'EIM spline spacing',positive=True)
            for key in keys:
                samples=tuple(self._raw(k*spacing,*key) for k in range(self.grid_points))
                tables[key]=tuple(_Spline(tuple(row[column] for row in samples),spacing) for column in (0,2,4))
        object.__setattr__(self,'_tables',MappingProxyType(tables))

    @property
    def cutoff(self):return self._cutoff

    @classmethod
    def from_file(cls,path,*,type_elements=(),**kwargs):
        elements=[];pairs=[];global_values=None;pending=''
        with open(path,encoding='ascii') as stream:
            for line in stream:
                text=line.split('#',1)[0].strip()
                if not text:continue
                more=text.endswith('&');pending+=' '+(text[:-1] if more else text)
                if more:continue
                words=pending.split();pending='';kind=words[0]
                try:
                    if kind=='global:' and len(words)==4:
                        if global_values is not None:raise ValueError('duplicate EIM global parameters')
                        global_values=tuple(map(float,words[1:]))
                    elif kind=='element:' and len(words)==9:elements.append((words[1],int(words[2]),*map(float,words[3:])))
                    elif kind=='pair:' and len(words)==17:pairs.append((*words[1:3],*map(float,words[3:])))
                    else:raise ValueError('invalid EIM potential record')
                except (ValueError,OverflowError) as exc:raise ValueError('invalid EIM potential record') from exc
        if pending or global_values is None:raise ValueError('incomplete EIM potential file')
        return cls(tuple(elements),tuple(pairs),global_values,type_elements,**kwargs)

    def masses_for_types(self,types):
        try:return tuple(self._metadata[self._labels[particle_type(t)]][1] for t in types)
        except KeyError as exc:raise ValueError('reference EIM masses require active mapped types') from exc

    def _taper(self,r,start,cutoff):
        if r>=cutoff:return 0.,0.
        low,high=self.global_parameters[1:];slope=(high-low)/(cutoff-start);x=low+slope*(r-start);denominator=erfc(low)-erfc(high)
        return (erfc(x)-erfc(high))/denominator,-2/sqrt(pi)*slope*exp(-x*x)/denominator

    def _raw(self,r,first,second):
        try:return self._raw_values(r,first,second)
        except (OverflowError,ZeroDivisionError) as exc:raise ValueError('EIM radial functions exceed the finite range') from exc

    def _raw_values(self,r,first,second):
        p=self._parameters[tuple(sorted((first,second)))];actual=r;r=max(r,self.core_radius);phi=dphi=eta=deta=psi=dpsi=0.
        if p.Eb and (p.cut_phi_a or p.cut_phi_r):
            a=p.Eb*p.alpha/(p.beta-p.alpha);b=p.Eb*p.beta/(p.beta-p.alpha)
            if p.kind==2:
                if not r:raise ValueError('active inverse-power EIM cores overlap without a core clamp')
                a=p.Eb*p.alpha*pow(p.r0,p.beta)/(p.beta-p.alpha);b=a*p.beta/p.alpha*pow(p.r0,p.alpha-p.beta)
            for coefficient,power,cutoff in ((-a,p.beta,p.cut_phi_a),(b,p.alpha,p.cut_phi_r)):
                if not coefficient or not cutoff or r>=cutoff:continue
                value=coefficient*exp(-power*(r/p.r0-1.)) if p.kind==1 else coefficient/pow(r,power);derivative=-value*power/(p.r0 if p.kind==1 else r);f,df=self._taper(r,p.r0,cutoff);phi+=value*f;dphi+=derivative*f+value*df
        difference=self._metadata[second][2]-self._metadata[first][2]
        if p.A_eta and difference and r<p.cut_eta:
            f,df=self._taper(r,p.start_eta,p.cut_eta);eta=p.A_eta*difference*f;deta=p.A_eta*difference*df
        if p.A_psi and r<p.cut_psi:
            f,df=self._taper(r,p.start_psi,p.cut_psi);value=p.A_psi*exp(-p.zeta*r);psi=value*f;dpsi=value*(df-p.zeta*f)
        if actual<self.core_radius:dphi=deta=dpsi=0.
        result=phi,dphi,eta,deta,psi,dpsi
        if not all(map(isfinite,result)):raise ValueError('EIM radial functions exceed the finite range')
        return result

    def radial_functions(self,r,first=1,second=1):
        """Return (phi,phi',eta_i<-j,eta',psi,psi') for mapped type IDs."""
        _number(r,'EIM distance',nonnegative=True)
        try:a,b=self._labels[particle_type(first)],self._labels[particle_type(second)]
        except KeyError as exc:raise ValueError('EIM radial types require element mappings') from exc
        if a is None or b is None:return (0.,)*6
        p=self._parameters[tuple(sorted((a,b)))]
        if r>=p.cutoff:return (0.,)*6
        if self.mode=='analytic':return self._raw(float(r),a,b)
        key=tuple(sorted((a,b)));values=tuple(table.at(float(r)) for table in self._tables[key]);direction=1. if (a,b)==key else -1.
        return (*values[0],direction*values[1][0],direction*values[1][1],*values[2])

    def ionic_charges(self,state):return self._compute(state,None)[1]

    def electric_potentials(self,state):return self._compute(state,None)[2]

    def atomic_energies(self,state):return self._compute(state,None)[3]

    def _evaluate(self,state,tally):return self._compute(state,tally)[0]

    def _compute(self,state,tally):
        if any(t not in self._labels for t in state.types):raise ValueError('particle type has no EIM element mapping')
        active=tuple(i for i,t in enumerate(state.types) if self._labels[t] is not None);forces=[[0.,0.,0.] for _ in state.ids];parts=[[] for _ in state.ids];charges=[0.]*len(state.ids);potentials=[0.]*len(state.ids);atomic=[0.]*len(state.ids)
        if not active or not self.cutoff:return Evaluation(0.,tuple(map(tuple,forces))),tuple(charges),tuple(potentials),tuple(atomic)
        subset=_ActiveSites(state,active);unique=state.cell is None or all(not flag or height>2*self.cutoff for flag,height in zip(state.cell.periodic,state.cell.face_heights))
        if not unique or getattr(state,'_sum_periodic_images',False):pairs=image_pairs(subset,self.cutoff,limit=min(self.max_images,getattr(state,'_image_limit',self.max_images)))
        elif not 0.<self.cutoff*self.cutoff<float('inf'):pairs=((i,j,subset.displacement(i,j),None) for i,j in combinations(range(len(active)),2))
        else:pairs=neighbor_pairs(subset,self.cutoff,self.search)
        edges=[]
        for a,b,delta,squared in pairs:
            i,j=active[a],active[b];r=hypot(*delta);values=self.radial_functions(r,state.types[i],state.types[j])
            if not any(values):continue
            if len(edges)>=self.max_pairs:raise ValueError('EIM pair count exceeds max_pairs; increase it explicitly')
            edges.append((i,j,delta,r,*values));parts[i].append(values[2]);parts[j].append(-values[2])
        charges=[fsum(row) for row in parts];parts=[[] for _ in state.ids]
        for i,j,delta,r,phi,dphi,eta,deta,psi,dpsi in edges:parts[i].append(charges[j]*psi);parts[j].append(charges[i]*psi)
        potentials=[fsum(row) for row in parts];energies=[];atomic_parts=[[] for _ in state.ids]
        for i,j,delta,r,phi,dphi,eta,deta,psi,dpsi in edges:
            baseline=self._metadata[self._labels[state.types[i]]][-1]*self._metadata[self._labels[state.types[j]]][-1];coupling=charges[i]*charges[j]-baseline;energy=phi+coupling*psi;energies.append(energy);atomic_parts[i].append(.5*(phi-baseline*psi));atomic_parts[j].append(.5*(phi-baseline*psi));derivative=dphi+coupling*dpsi+(potentials[i]-potentials[j])*deta
            if derivative:
                if not r:raise ValueError('active EIM radial force is undefined at overlapping sites')
                addition=tuple(-derivative*(d/r) for d in delta)
                if i!=j:
                    for axis,value in enumerate(addition):forces[i][axis]+=value;forces[j][axis]-=value
                if tally is not None:_add_outer(tally,delta,addition)
        atomic=tuple(fsum(row)+.5*q*v for row,q,v in zip(atomic_parts,charges,potentials));energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('EIM energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces))),tuple(charges),tuple(potentials),atomic


EmbeddedIon=EIM
