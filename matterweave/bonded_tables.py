"""Conservative integrals of source-compatible bond and angle force tables."""

from bisect import bisect_right
from dataclasses import dataclass
from math import atan2,fsum,hypot,isfinite,pi
from numbers import Integral
from pathlib import Path

from .angle_models import _AngleLaw
from .core import Evaluation,particle_type
from .interactions import _number,_Typed,_typed_terms
from .potentials import HarmonicAngles,HarmonicBonds,_VirialPotential
from .pressure import _add_outer


def _seconds(x,y,endpoints):
    """Clamped cubic spline second derivatives, solved in linear space/time."""
    n=len(x);second=[0.]*n;rhs=[0.]*n
    second[0]=-.5
    rhs[0]=3/(x[1]-x[0])*((y[1]-y[0])/(x[1]-x[0])-endpoints[0])
    for i in range(1,n-1):
        fraction=(x[i]-x[i-1])/(x[i+1]-x[i-1]);pivot=fraction*second[i-1]+2
        second[i]=(fraction-1)/pivot
        slope=(y[i+1]-y[i])/(x[i+1]-x[i])-(y[i]-y[i-1])/(x[i]-x[i-1])
        rhs[i]=(6*slope/(x[i+1]-x[i-1])-fraction*rhs[i-1])/pivot
    last=3/(x[-1]-x[-2])*(endpoints[1]-(y[-1]-y[-2])/(x[-1]-x[-2]))
    second[-1]=(last-.5*rhs[-2])/(.5*second[-2]+1)
    for i in range(n-2,-1,-1):second[i]=second[i]*second[i+1]+rhs[i]
    return second


def _pieces(x,y,second=None):
    result=[]
    for i,(a,b) in enumerate(zip(x,x[1:])):
        h=b-a;slope=(y[i+1]-y[i])/h
        result.append((y[i],slope,0.,0.) if second is None else
            (y[i],slope-h*(2*second[i]+second[i+1])/6,second[i]/2,(second[i+1]-second[i])/(6*h)))
    return tuple(result)


def _polynomial(p,t):return p[0]+t*(p[1]+t*(p[2]+t*p[3]))
def _integral(p,t):return t*(p[0]+t*(p[1]/2+t*(p[2]/3+t*p[3]/4)))


def _normalized(row,angle):
    if len(row) not in (4,5,6):
        raise ValueError('table coefficients require type, knots, energies, forces and optional endpoint derivatives/equilibrium')
    label=particle_type(row[0]);arrays=[]
    for values in row[1:4]:
        values=tuple(values)
        for value in values:_number(value,'bonded table value')
        arrays.append(tuple(map(float,values)))
    x,e,f=arrays
    if len(x)<2 or len(e)!=len(x) or len(f)!=len(x):raise ValueError('bonded tables require equal arrays with at least two entries')
    if any(b<=a for a,b in zip(x,x[1:])):raise ValueError('bonded table knots must strictly increase')
    if angle and (x[0]!=0. or x[-1]!=pi):raise ValueError('native angle tables must span zero to pi radians')
    if not angle and x[0]<0.:raise ValueError('bond table lengths must be nonnegative')
    derivatives=tuple(row[4]) if len(row)>=5 else ((f[1]-f[0])/(x[1]-x[0]),(f[-1]-f[-2])/(x[-1]-x[-2]))
    if len(derivatives)!=2:raise ValueError('bonded force tables require two endpoint force derivatives')
    for value in derivatives:_number(value,'table endpoint force derivative')
    equilibrium=row[5] if len(row)==6 else pi if angle else x[min(range(len(e)),key=e.__getitem__)]
    _number(equilibrium,'table equilibrium coordinate')
    return label,x,e,f,tuple(map(float,derivatives)),float(equilibrium)


class _ForceTable:
    def __init__(self,x,energies,forces,derivatives,equilibrium,interpolation,resolution):
        if interpolation not in ('linear','spline'):raise ValueError('bonded table interpolation must be linear or spline')
        n=len(x) if resolution is None else resolution
        if isinstance(n,bool) or not isinstance(n,Integral) or n<2:raise ValueError('bonded table resolution must be an integer at least two')
        initial_force=_pieces(x,forces,_seconds(x,forces,derivatives))
        initial_energy=_pieces(x,energies,_seconds(x,energies,(-forces[0],-forces[-1])))
        grid=tuple(x[0]+i*((x[-1]-x[0])/(n-1)) for i in range(n-1))+(x[-1],)
        def resample(pieces,values,q):
            if q==x[0]:return values[0]
            if q==x[-1]:return values[-1]
            i=min(len(x)-2,max(0,bisect_right(x,q)-1))
            return _polynomial(pieces[i],q-x[i])
        f=tuple(resample(initial_force,forces,q) for q in grid)
        e=tuple(resample(initial_energy,energies,q) for q in grid)
        self.knots=grid;self.equilibrium=equilibrium
        self.force_values=f;self.energy_values=e
        self.force=_pieces(grid,f,_seconds(grid,f,derivatives) if interpolation=='spline' else None)
        self.energy=_pieces(grid,e,_seconds(grid,e,(-f[0],-f[-1])) if interpolation=='spline' else None)
        areas=[_integral(p,b-a) for p,a,b in zip(self.force,grid,grid[1:])]
        prefix=[0.];total=0.;correction=0.
        for area in areas:
            # Compensated prefix integrals avoid losing small intervals in long tables.
            adjusted=area-correction;updated=total+adjusted;correction=(updated-total)-adjusted;total=updated;prefix.append(total)
        self.prefix=tuple(prefix);self.anchor=energies[0]
        if not all(isfinite(v) for p in (*self.force,*self.energy) for v in p) or not all(map(isfinite,prefix)):
            raise ValueError('bonded table interpolation exceeds the finite range')

    def _interval(self,q):
        if not isfinite(q) or not self.knots[0]<=q<=self.knots[-1]:raise ValueError('bonded coordinate is outside its table range')
        i=min(len(self.knots)-2,max(0,bisect_right(self.knots,q)-1))
        return i,q-self.knots[i]

    def sample(self,q):
        i,t=self._interval(q);p=self.force[i]
        energy=fsum((self.anchor,-self.prefix[i],-_integral(p,t)))
        force=self.force_values[-1] if q==self.knots[-1] else _polynomial(p,t)
        slope=p[1]+t*(2*p[2]+3*t*p[3])
        if not all(map(isfinite,(energy,force,slope))):raise ValueError('bonded table result exceeds the finite range')
        return energy,force,slope

    def source_energy(self,q):
        i,t=self._interval(q)
        return self.energy_values[-1] if q==self.knots[-1] else _polynomial(self.energy[i],t)


def read_bonded_table(path,keyword,*,angle=False):
    """Read one source table section; return native arrays, derivatives and EQ.

    Angle coordinates use degrees in the file; force and force derivatives
    are per degree and per degree squared. Returned quantities use radians.
    """
    if not isinstance(keyword,str) or not keyword:raise ValueError('table keyword must be nonempty text')
    lines=[line.split('#',1)[0].strip() for line in Path(path).read_text(encoding='ascii').splitlines()]
    lines=[line for line in lines if line];cursor=0
    while cursor<len(lines):
        name=lines[cursor].split()[0];cursor+=1
        if cursor>=len(lines):raise ValueError('missing bonded table parameters')
        tokens=lines[cursor].split();cursor+=1;params={};j=0
        while j<len(tokens):
            key=tokens[j];count={'N':1,'FP':2,'EQ':1}.get(key)
            if count is None or key in params or j+count>=len(tokens):raise ValueError('invalid bonded table parameter line')
            params[key]=tokens[j+1:j+1+count];j+=count+1
        try:n=int(params['N'][0])
        except (KeyError,ValueError) as exc:raise ValueError('bonded table requires integer N') from exc
        if n<2 or cursor+n>len(lines):raise ValueError('invalid bonded table entry count')
        if name!=keyword:cursor+=n;continue
        x=[];e=[];f=[]
        for index,line in enumerate(lines[cursor:cursor+n],1):
            values=line.split()
            if len(values)!=4 or values[0]!=str(index):raise ValueError('bonded table rows require consecutive indices, coordinate, energy and force')
            a,b,c=map(float,values[1:]);x.append(a*pi/180 if angle else a);e.append(b);f.append(c*180/pi if angle else c)
        row=[1,x,e,f]
        if 'FP' in params:
            factor=(180/pi)**2 if angle else 1.
            row.append(tuple(float(v)*factor for v in params['FP']))
        if 'EQ' in params:
            if len(row)==4:row.append(((f[1]-f[0])/(x[1]-x[0]),(f[-1]-f[-2])/(x[-1]-x[-2])))
            row.append(float(params['EQ'][0])*(pi/180 if angle else 1.))
        return _normalized(row,angle)[1:]
    raise ValueError('bonded table section not found: '+keyword)


class _BondTableLaw(_VirialPotential):
    def __init__(self,bonds,curve):
        self.bonds=HarmonicBonds(bonds,1.,1.).bonds;self.curve=curve

    def _evaluate(self,state,tally):
        indices={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];values=[]
        for a,b in self.bonds:
            if a not in indices or b not in indices:raise ValueError('unknown tabulated bond particle ID')
            i,j=indices[a],indices[b];w=state.displacement(i,j);r=hypot(*w)
            energy,radial,_=self.curve.sample(r);values.append(energy)
            if not r and radial:raise ValueError('tabulated bond force is undefined at overlapping particles')
            force=tuple(radial*(v/r) if r else 0. for v in w)
            for axis in range(3):forces[i][axis]+=force[axis];forces[j][axis]-=force[axis]
            if tally is not None:_add_outer(tally,w,force)
        energy=fsum(values)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):raise ValueError('tabulated bond result exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


class _AngleTableLaw(_AngleLaw):
    def __init__(self,angles,curve):self.angles=HarmonicAngles(angles,1.,pi).angles;self.curve=curve

    def radial(self,c,s):
        energy,force,slope=self.curve.sample(atan2(s,c))
        if not s:
            if force:raise ValueError('tabulated angle force is undefined at a nonstationary collinear endpoint')
            return energy,c*slope
        derivative=force/s
        if not isfinite(derivative):raise ValueError('tabulated angle force exceeds the finite range')
        return energy,derivative

    def _evaluate(self,state,tally):
        result=super()._evaluate(state,tally)
        if not isfinite(result.energy) or not all(isfinite(v) for row in result.forces for v in row):
            raise ValueError('tabulated angle result exceeds the finite range')
        return result


class _TabulatedBonded(_Typed):
    def __post_init__(self):
        angle=type(self) is TabulatedAngles;field='angles' if angle else 'bonds';law=_AngleTableLaw if angle else _BondTableLaw
        rows=tuple(_normalized(row,angle) for row in self.coefficients)
        def construct(groups,*params):return law(groups,_ForceTable(*params,self.interpolation,self.resolution))
        topology,coefficients,terms=_typed_terms(getattr(self,field),rows,3 if angle else 2,construct)
        object.__setattr__(self,field,topology);object.__setattr__(self,'coefficients',coefficients);object.__setattr__(self,'_terms',terms)
        if self.resolution is not None:object.__setattr__(self,'resolution',int(self.resolution))
        object.__setattr__(self,'interpolation',str(self.interpolation))

    @classmethod
    def from_files(cls,files,**params):
        """Embed rows (type,local_file,section), accepting multiple sections/files."""
        if 'coefficients' in params:raise ValueError('choose bonded table files or explicit coefficients')
        rows=[]
        for row in files:
            if len(row)!=3:raise ValueError('bonded table files require type, local path and section')
            label,path,keyword=row;rows.append((label,*read_bonded_table(path,keyword,angle=cls is TabulatedAngles)))
        return cls(coefficients=tuple(rows),**params)

    @classmethod
    def from_file(cls,path,*,sections,**params):
        return cls.from_files(tuple((label,path,keyword) for label,keyword in sections),**params)


@dataclass(frozen=True)
class TabulatedBonds(_TabulatedBonded):
    """Typed conservative force integrals, coefficients (type,x,E,F[,FP,EQ])."""
    bonds: tuple
    coefficients: tuple
    interpolation: str = 'spline'
    resolution: object = None


@dataclass(frozen=True)
class TabulatedAngles(_TabulatedBonded):
    """Typed force-integrated angle tables; native coordinates use radians."""
    angles: tuple
    coefficients: tuple
    interpolation: str = 'spline'
    resolution: object = None
