"""Periodic molecular tables with conservative cyclic force integrals."""

from bisect import bisect_right
from dataclasses import dataclass
from math import fsum,isfinite,pi
from numbers import Integral
from pathlib import Path

from .bonded_tables import _pieces,_polynomial,_integral
from .core import Evaluation,particle_type
from .interactions import _number,_Typed,_typed_terms
from .potentials import FourierDihedrals,_VirialPotential,_torsion
from .pressure import _add_outer


PERIOD=2*pi


def _tridiagonal(diagonal,offdiagonal,rhs):
    d=list(diagonal);y=list(rhs)
    for i in range(1,len(d)):
        scale=offdiagonal[i-1]/d[i-1];d[i]-=scale*offdiagonal[i-1];y[i]-=scale*y[i-1]
    y[-1]/=d[-1]
    for i in range(len(d)-2,-1,-1):y[i]=(y[i]-offdiagonal[i]*y[i+1])/d[i]
    return y


def _cyclic_seconds(x,y):
    """Symmetric cyclic spline solve via two tridiagonal solves, O(N)."""
    n=len(x);h=[b-a for a,b in zip(x,x[1:])]+[x[0]+PERIOD-x[-1]]
    diagonal=[2*(h[i-1]+h[i]) for i in range(n)]
    rhs=[6*((y[(i+1)%n]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1]) for i in range(n)]
    gamma=-diagonal[0];corner=h[-1];diagonal[0]-=gamma;diagonal[-1]-=corner*corner/gamma
    solution=_tridiagonal(diagonal,h[:-1],rhs);auxiliary=[gamma]+[0.]*(n-2)+[corner]
    correction=_tridiagonal(diagonal,h[:-1],auxiliary)
    scale=(solution[0]+corner*solution[-1]/gamma)/(1+correction[0]+corner*correction[-1]/gamma)
    return tuple(a-scale*b for a,b in zip(solution,correction))


class _CyclicCurve:
    def __init__(self,x,y,interpolation):
        self.knots=tuple(x);self.values=tuple(y);xx=(*x,x[0]+PERIOD);yy=(*y,y[0])
        seconds=_cyclic_seconds(x,y) if interpolation=='spline' else None
        self.pieces=_pieces(xx,yy,(*seconds,seconds[0]) if seconds is not None else None)
        if not all(isfinite(v) for row in self.pieces for v in row):raise ValueError('cyclic spline exceeds the finite range')

    def interval(self,q):
        q=q%PERIOD
        if q<self.knots[0]:q+=PERIOD
        i=min(len(self.knots)-1,max(0,bisect_right(self.knots,q)-1))
        return i,q-self.knots[i]

    def sample(self,q):
        i,t=self.interval(q);p=self.pieces[i]
        return _polynomial(p,t),p[1]+t*(2*p[2]+3*t*p[3])


def _normalized(row):
    if len(row) not in (3,4):raise ValueError('dihedral table coefficients require type, knots, energies and optional forces')
    label=particle_type(row[0]);x=tuple(row[1]);e=tuple(row[2]);f=tuple(row[3]) if len(row)==4 else ()
    if len(x)<3 or len(e)!=len(x) or (f and len(f)!=len(x)):
        raise ValueError('periodic dihedral tables require matching arrays with at least three knots')
    for values in (x,e,f):
        for value in values:_number(value,'dihedral table value')
    x,e,f=(tuple(map(float,values)) for values in (x,e,f))
    if any(b<=a for a,b in zip(x,x[1:])) or not x[-1]-x[0]<PERIOD:
        raise ValueError('dihedral table knots must increase and span strictly less than two pi')
    wrapped=sorted(q%PERIOD for q in x)
    if any(b<=a for a,b in zip(wrapped,wrapped[1:])):raise ValueError('wrapped dihedral table knots overlap')
    return label,x,e,f


class _PeriodicTable:
    def __init__(self,x,e,f,interpolation,resolution,project_mean):
        if interpolation not in ('linear','spline'):raise ValueError('dihedral table interpolation must be linear or spline')
        if type(project_mean) is not bool:raise ValueError('project_mean must be a boolean')
        n=len(x) if resolution is None else resolution
        if isinstance(n,bool) or not isinstance(n,Integral) or n<3:raise ValueError('periodic table resolution must be an integer at least three')
        order=sorted(range(len(x)),key=lambda i:x[i]%PERIOD);x=tuple(x[i]%PERIOD for i in order)
        e=tuple(e[i] for i in order);f=tuple(f[i] for i in order) if f else ()
        grid=tuple(i*(PERIOD/n) for i in range(n));initial_energy=_CyclicCurve(x,e,interpolation)
        energies=tuple(initial_energy.sample(q)[0] for q in grid);self.energy_curve=_CyclicCurve(grid,energies,interpolation)
        self.nof_spline=not f and interpolation=='spline';self.anchor=energies[0];self.mean_force=0.
        if self.nof_spline:
            self.constant=energies[0] if all(not any(p[1:]) for p in self.energy_curve.pieces) else None
            return
        if f:
            initial_force=_CyclicCurve(x,f,interpolation);forces=tuple(initial_force.sample(q)[0] for q in grid)
        else:forces=tuple(-(energies[(i+1)%n]-energies[i-1])/(2*(PERIOD/n)) for i in range(n))
        self.force_curve=_CyclicCurve(grid,forces,interpolation);self.knots=grid
        widths=tuple(b-a for a,b in zip(grid,(*grid[1:],PERIOD)))
        areas=tuple(_integral(p,h) for p,h in zip(self.force_curve.pieces,widths))
        mean=fsum(areas)/PERIOD;constant=all(p[0]==forces[0] and not any(p[1:]) for p in self.force_curve.pieces)
        if constant:mean=forces[0]
        if not project_mean and abs(mean)>2e-12*max(map(abs,forces)):
            raise ValueError('dihedral force table has nonzero cyclic work; set project_mean=True to remove its mean force')
        self.mean_force=mean;prefix=[0.];total=0.;correction=0.
        for area in areas:
            adjusted=area-correction;updated=total+adjusted;correction=(updated-total)-adjusted;total=updated;prefix.append(total)
        self.prefix=tuple(prefix);self.constant=self.anchor if constant else None
        if not all(map(isfinite,(*prefix,mean))):raise ValueError('dihedral force integral exceeds the finite range')

    def sample(self,q):
        if self.nof_spline:
            energy,slope=self.energy_curve.sample(q);force=-slope
        else:
            q=q%PERIOD;i,t=self.force_curve.interval(q)
            energy=fsum((self.anchor,-self.prefix[i],-_integral(self.force_curve.pieces[i],t),self.mean_force*q))
            force=self.force_curve.sample(q)[0]-self.mean_force
        if not isfinite(energy) or not isfinite(force):raise ValueError('dihedral table result exceeds the finite range')
        return energy,force

    def source_energy(self,q):return self.energy_curve.sample(q)[0]


def read_dihedral_table(path,keyword):
    """Read a source cyclic table section; return radians, energies, optional forces.

    DEGREES is the source default. NOF omits forces. CHECKU/CHECKF source
    diagnostic filenames are accepted as metadata and do not write files.
    """
    if not isinstance(keyword,str) or not keyword:raise ValueError('dihedral table keyword must be nonempty text')
    lines=[line.split('#',1)[0].strip() for line in Path(path).read_text(encoding='ascii').splitlines()]
    lines=[line for line in lines if line];cursor=0
    while cursor<len(lines):
        name=lines[cursor].split()[0];cursor+=1
        if cursor>=len(lines):raise ValueError('missing dihedral table parameters')
        tokens=lines[cursor].split();cursor+=1;j=0;parameters={}
        while j<len(tokens):
            key=tokens[j].upper();count=1 if key in ('N','CHECKU','CHECKF') else 0 if key in ('NOF','DEGREES','RADIANS') else None
            if count is None or key in parameters or j+count>=len(tokens):raise ValueError('invalid dihedral table parameter line')
            parameters[key]=tokens[j+1:j+1+count];j+=count+1
        try:n=int(parameters['N'][0])
        except (KeyError,ValueError) as exc:raise ValueError('dihedral table requires integer N') from exc
        if n<3 or cursor+n>len(lines):raise ValueError('invalid dihedral table entry count')
        if 'DEGREES' in parameters and 'RADIANS' in parameters:raise ValueError('choose degrees or radians for dihedral tables')
        if name!=keyword:cursor+=n;continue
        x=[];e=[];f=[];degrees='RADIANS' not in parameters;nof='NOF' in parameters
        for index,line in enumerate(lines[cursor:cursor+n],1):
            values=line.split()
            if len(values)!=(3 if nof else 4) or values[0]!=str(index):raise ValueError('dihedral table rows require consecutive indices, angle, energy and optional force')
            q,energy=map(float,values[1:3]);x.append(q*pi/180 if degrees else q);e.append(energy)
            if not nof:f.append(float(values[3])*180/pi if degrees else float(values[3]))
        return _normalized((1,x,e,f))[1:]
    raise ValueError('dihedral table section not found: '+keyword)


class _TorsionTableLaw(_VirialPotential):
    def __init__(self,dihedrals,curve):
        self.dihedrals=FourierDihedrals(dihedrals,((0.,0,0.),)).dihedrals;self.curve=curve

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for group in self.dihedrals:
            if any(pid not in lookup for pid in group):raise ValueError('unknown tabulated dihedral particle ID')
            if self.curve.constant is not None:energies.append(self.curve.constant);continue
            i,j,k,l=(lookup[pid] for pid in group);left,axis,right=state.displacement(i,j),state.displacement(k,j),state.displacement(l,k)
            energy,additions=_torsion(left,axis,right,(),law=self.curve.sample);energies.append(energy)
            for pid,addition in zip((i,j,k,l),additions):
                for a,value in enumerate(addition):forces[pid][a]+=value
            if tally is not None:
                _add_outer(tally,left,additions[0]);_add_outer(tally,axis,additions[2]);_add_outer(tally,tuple(a+b for a,b in zip(axis,right)),additions[3])
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('tabulated dihedral energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class TabulatedDihedrals(_Typed):
    """Coefficients (type,knots,energies[,forces]); angles/forces use radians.

    NOF spline input differentiates the periodic energy directly. Other
    modes integrate the interpolated force after removing roundoff mean;
    a nonzero physical mean requires explicit project_mean=True.
    """
    dihedrals: tuple
    coefficients: tuple
    interpolation: str = 'spline'
    resolution: object = None
    project_mean: bool = False

    def __post_init__(self):
        if self.interpolation not in ('linear','spline'):raise ValueError('dihedral table interpolation must be linear or spline')
        if type(self.project_mean) is not bool:raise ValueError('project_mean must be a boolean')
        if self.resolution is not None and (isinstance(self.resolution,bool) or not isinstance(self.resolution,Integral) or self.resolution<3):
            raise ValueError('periodic table resolution must be an integer at least three')
        rows=tuple(_normalized(row) for row in self.coefficients)
        def construct(groups,*values):return _TorsionTableLaw(groups,_PeriodicTable(*values,self.interpolation,self.resolution,self.project_mean))
        topology,coefficients,terms=_typed_terms(self.dihedrals,rows,4,construct)
        object.__setattr__(self,'dihedrals',topology);object.__setattr__(self,'coefficients',coefficients);object.__setattr__(self,'_terms',terms)
        if self.resolution is not None:object.__setattr__(self,'resolution',int(self.resolution))
        object.__setattr__(self,'interpolation',str(self.interpolation))

    @classmethod
    def from_files(cls,files,**params):
        if 'coefficients' in params:raise ValueError('choose dihedral table files or explicit coefficients')
        rows=[]
        for row in files:
            if len(row)!=3:raise ValueError('dihedral table files require type, path and section')
            label,path,keyword=row;rows.append((label,*read_dihedral_table(path,keyword)))
        return cls(coefficients=tuple(rows),**params)

    @classmethod
    def from_file(cls,path,*,sections,**params):return cls.from_files(tuple((label,path,keyword) for label,keyword in sections),**params)
