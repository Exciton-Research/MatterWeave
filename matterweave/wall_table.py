"""User-supplied planar wall tables, with conservative and reference modes."""

from bisect import bisect_right
from dataclasses import dataclass,field
from math import isfinite
from pathlib import Path

from .interactions import _number
from .walls import _PlanarGeometry


def _seconds(x,y,left,right):
    """Clamped cubic spline second derivatives from a tridiagonal solve."""
    n = len(x)
    diagonal,upper,rhs = [0.]*n,[0.]*n,[0.]*n
    h = x[1]-x[0]
    diagonal[0],upper[0],rhs[0] = 2*h,h,6*((y[1]-y[0])/h-left)
    for i in range(1,n):
        before = x[i]-x[i-1]
        if i == n-1:
            diagonal[i] = 2*before
            rhs[i] = 6*(right-(y[i]-y[i-1])/before)
        else:
            after = x[i+1]-x[i]
            diagonal[i],upper[i] = 2*(before+after),after
            rhs[i] = 6*((y[i+1]-y[i])/after-(y[i]-y[i-1])/before)
        factor = before/diagonal[i-1]
        diagonal[i] -= factor*upper[i-1]
        rhs[i] -= factor*rhs[i-1]
    result = [0.]*n
    result[-1] = rhs[-1]/diagonal[-1]
    for i in range(n-2,-1,-1):
        result[i] = (rhs[i]-upper[i]*result[i+1])/diagonal[i]
    return tuple(result)


def _spline_coefficients(x,y,seconds):
    rows = []
    for i in range(len(x)-1):
        h = x[i+1]-x[i]
        rows.append((y[i],y[i+1]-y[i]-h*h*(2*seconds[i]+seconds[i+1])/6,
                     h*h*seconds[i]/2,h*h*(seconds[i+1]-seconds[i])/6))
    return tuple(rows)


def _value(x,grid,coefficients):
    i = min(len(grid)-2,max(0,bisect_right(grid,x)-1))
    t = (x-grid[i])/(grid[i+1]-grid[i])
    a,b,c,d = coefficients[i]
    return a+t*(b+t*(c+t*d))


@dataclass(frozen=True)
class TabulatedWall(_PlanarGeometry):
    """Distance/energy/inward-force samples for a fixed Cartesian wall.

    Hermite interpolation differentiates one cubic energy. Linear/spline
    reproduce the reference's independently interpolated energy and force.
    """

    distances: tuple
    energies: tuple
    forces: tuple
    face: str = 'zlo'
    position: float = 0.
    cutoff: float = None
    interpolation: str = 'hermite'
    resolution: int = None
    force_derivatives: tuple = None
    cutoff_mode: str = 'energy_shift'
    particles: tuple = None
    virial_mode: str = 'wall'
    allow_periodic: bool = False
    _grid: tuple = field(init=False,repr=False,compare=False)
    _energy: tuple = field(init=False,repr=False,compare=False)
    _force: tuple = field(init=False,repr=False,compare=False)
    _offset: float = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self._validate_geometry()
        for name in ('distances','energies','forces'):
            values = tuple(getattr(self,name))
            for value in values:
                _number(value,'tabulated wall '+name)
            object.__setattr__(self,name,tuple(map(float,values)))
        x,e,f = self.distances,self.energies,self.forces
        if len(x) < 2 or not len(x) == len(e) == len(f):
            raise ValueError('wall tables need at least two distances and one energy and force per distance')
        if x[0] <= 0. or any(a >= b for a,b in zip(x,x[1:])):
            raise ValueError('wall table distances must be positive and strictly increasing')
        cutoff = x[-1] if self.cutoff is None else self.cutoff
        _number(cutoff,'wall cutoff',positive=True)
        cutoff = float(cutoff)
        if not x[0] < cutoff <= x[-1]:
            raise ValueError('wall cutoff must lie above the first and at or below the last table distance')
        object.__setattr__(self,'cutoff',cutoff)
        if self.interpolation not in ('hermite','linear','spline'):
            raise ValueError('wall interpolation must be hermite, linear or spline')
        if self.resolution is not None and (type(self.resolution) is not int or self.resolution < 2):
            raise ValueError('wall table resolution must be an integer of at least two')
        if self.force_derivatives is not None:
            derivatives = tuple(self.force_derivatives)
            if len(derivatives) != 2:
                raise ValueError('force_derivatives requires two endpoint force derivatives')
            for value in derivatives:
                _number(value,'wall force derivative')
            object.__setattr__(self,'force_derivatives',tuple(map(float,derivatives)))
        try:
            if self.interpolation == 'hermite':
                if self.resolution is not None:
                    raise ValueError('Hermite wall tables use the original distances without resampling')
                rows = []
                for i in range(len(x)-1):
                    h,delta = x[i+1]-x[i],e[i+1]-e[i]
                    rows.append((e[i],-h*f[i],3*delta+h*(2*f[i]+f[i+1]),-2*delta-h*(f[i]+f[i+1])))
                energy,force = tuple(rows),()
            else:
                if self.cutoff_mode == 'force_shift':
                    raise ValueError('force_shift requires conservative Hermite wall interpolation')
                derivatives = self.force_derivatives or ((f[1]-f[0])/(x[1]-x[0]),(f[-1]-f[-2])/(x[-1]-x[-2]))
                initial_e = _spline_coefficients(x,e,_seconds(x,e,-f[0],-f[-1]))
                initial_f = _spline_coefficients(x,f,_seconds(x,f,*derivatives))
                count = self.resolution or len(x)
                grid = tuple(x[0]+i*((x[-1]-x[0])/(count-1)) for i in range(count))
                # Preserve the stated endpoint even when repeated spacing rounds.
                grid = grid[:-1]+(x[-1],)
                if any(a >= b for a,b in zip(grid,grid[1:])):
                    raise ValueError('wall table resolution exceeds the distinguishable distances')
                e = tuple(_value(r,x,initial_e) for r in grid)
                f = tuple(_value(r,x,initial_f) for r in grid)
                x = grid
                if self.interpolation == 'linear':
                    energy = tuple((a,b-a,0.,0.) for a,b in zip(e,e[1:]))
                    force = tuple((a,b-a,0.,0.) for a,b in zip(f,f[1:]))
                else:
                    energy = _spline_coefficients(x,e,_seconds(x,e,-f[0],-f[-1]))
                    force = _spline_coefficients(x,f,_seconds(x,f,*derivatives))
            if not all(isfinite(v) for row in energy+force for v in row):
                raise ValueError('wall table coefficients exceed the finite range')
            object.__setattr__(self,'_grid',x)
            object.__setattr__(self,'_energy',energy)
            object.__setattr__(self,'_force',force)
            # The reference always uses linear energy lookup for its offset,
            # even for spline interpolation and an interior cutoff.
            if self.interpolation == 'hermite':
                offset = _value(cutoff,x,energy)
            else:
                i = min(len(x)-2,bisect_right(x,cutoff)-1)
                offset = e[i]+(cutoff-x[i])/(x[i+1]-x[i])*(e[i+1]-e[i])
            if not isfinite(offset):
                raise ValueError('wall table offset exceeds the finite range')
            object.__setattr__(self,'_offset',offset)
        except ArithmeticError as exc:
            raise ValueError('wall table coefficients exceed the finite range') from exc

    def energy_force(self,distance,*,radius=None):
        _number(distance,'distance to wall',positive=True)
        r = float(distance)
        if r >= self.cutoff:
            return 0.,0.
        x = self._grid
        if r < x[0]:
            raise ValueError('particle distance is below the wall table inner cutoff')
        i = min(len(x)-2,bisect_right(x,r)-1)
        h = x[i+1]-x[i]
        t = (r-x[i])/h
        a,b,c,d = self._energy[i]
        energy = a+t*(b+t*(c+t*d))
        force = -(b+t*(2*c+3*t*d))/h if not self._force else _value(r,x,self._force)
        if self.cutoff_mode != 'none':
            if not self._force and self.cutoff <= x[i+1]:
                tc = (self.cutoff-x[i])/h
                gap = (r-self.cutoff)/h
                if self.cutoff_mode == 'force_shift':
                    energy = gap*gap*(c+d*(3*tc+gap))
                    force = -gap*(2*c+3*d*(t+tc))/h
                else:
                    energy = gap*(b+c*(t+tc)+d*(t*t+t*tc+tc*tc))
            else:
                energy -= self._offset
                if self.cutoff_mode == 'force_shift':
                    j = min(len(x)-2,bisect_right(x,self.cutoff)-1)
                    hc = x[j+1]-x[j]
                    tc = (self.cutoff-x[j])/hc
                    _,bc,cc,dc = self._energy[j]
                    fc = -(bc+tc*(2*cc+3*tc*dc))/hc
                    energy += (r-self.cutoff)*fc
                    force -= fc
        if not isfinite(energy) or not isfinite(force):
            raise ValueError('tabulated wall energy or force exceeds the finite range')
        return energy,force

    @classmethod
    def from_file(cls,path,*,section,**options):
        """Read one N/FP section containing index, distance, energy, force."""
        if not isinstance(section,str) or not section or len(section.split()) != 1:
            raise ValueError('wall table section must be a nonempty single word')
        lines = [line.split('#',1)[0].split() for line in Path(path).read_text(encoding='ascii').splitlines()]
        lines = [line for line in lines if line]
        matches = [i for i,line in enumerate(lines) if line[0] == section]
        if len(matches) != 1:
            raise ValueError('wall table section must occur exactly once: '+section)
        try:
            params = iter(lines[matches[0]+1])
            count,derivatives = None,None
            for key in params:
                if key == 'N' and count is None:
                    count = int(next(params))
                elif key == 'FP' and derivatives is None:
                    first = float(next(params).replace('D','e').replace('d','e'))
                    second = float(next(params).replace('D','e').replace('d','e'))
                    derivatives = (first,second)
                else:
                    raise ValueError('wall table parameters accept N and optional FP')
            if count is None or count < 2:
                raise ValueError('wall table N must be at least two')
            rows = []
            for i in range(count):
                row = lines[matches[0]+2+i]
                if len(row) != 4 or int(row[0]) != i+1:
                    raise ValueError('wall table rows need sequential index, distance, energy and force')
                rows.append(tuple(float(v.replace('D','e').replace('d','e')) for v in row[1:]))
        except (StopIteration,IndexError,ValueError) as exc:
            raise ValueError('invalid or incomplete wall table section '+section+': '+str(exc)) from exc
        if derivatives is not None:
            if 'force_derivatives' in options:
                raise ValueError('choose file FP or explicit force_derivatives')
            options['force_derivatives'] = derivatives
        return cls(*zip(*rows),**options)
