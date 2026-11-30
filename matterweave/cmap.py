"""CHARMM five-particle torsion correction maps with bicubic interpolation."""

from dataclasses import dataclass,field
from math import floor,isfinite,pi
from numbers import Real
from pathlib import Path
from types import MappingProxyType

from .core import Evaluation
from .interactions import _number
from .potentials import _VirialPotential,_torsion
from .pressure import _add_outer


def _slopes(values):
    """Nodal slopes in grid units, matching the source's expanded natural spline.

    The 24-periodic values are expanded to 48 points starting half a period
    earlier. Natural boundary conditions lie outside the sampled middle period.
    """
    n=len(values);offset=n//2
    expanded=[values[(i-offset)%n] for i in range(2*n)]
    second=[0.]*(2*n);u=[0.]*(2*n)
    for i in range(1,2*n-1):
        factor=1./(second[i-1]+4.)
        second[i]=-factor
        u[i]=(6.*expanded[i+1]-12.*expanded[i]+6.*expanded[i-1]-u[i-1])*factor
    for i in range(2*n-2,-1,-1):second[i]=second[i]*second[i+1]+u[i]
    return tuple(expanded[i+1]-expanded[i]-(2.*second[i]+second[i+1])/6.
                 for i in range(offset,offset+n))


def _derivatives(grid):
    n=len(grid)
    dy=tuple(_slopes(row) for row in grid)
    dx_columns=tuple(_slopes(tuple(grid[i][j] for i in range(n))) for j in range(n))
    dx=tuple(tuple(dx_columns[j][i] for j in range(n)) for i in range(n))
    mixed_columns=tuple(_slopes(tuple(dy[i][j] for i in range(n))) for j in range(n))
    mixed=tuple(tuple(mixed_columns[j][i] for j in range(n)) for i in range(n))
    return dx,dy,mixed


def _basis(t):
    return ((2*t**3-3*t*t+1.,-2*t**3+3*t*t,t**3-2*t*t+t,t**3-t*t),
            (6*t*t-6*t,-6*t*t+6*t,3*t*t-4*t+1.,3*t*t-2*t))


@dataclass(frozen=True)
class CMAP(_VirialPotential):
    """Typed (a,b,c,d,e,type) overlapping dihedrals and 24 by 24 energy maps.

    Maps contain (type, rows) pairs, starting at (-pi,-pi), with the first
    coordinate indexing rows. Reversing a chain interchanges its map axes;
    chain order is therefore preserved, including for asymmetric maps.
    """
    crossterms: tuple
    maps: tuple
    energy_scale: float = 1.
    _tables: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        _number(self.energy_scale,'CMAP energy scale')
        tables,rows={},[]
        for label,values in self.maps:
            if type(label) is not int or label < 1 or label in tables:
                raise ValueError('CMAP map types must be distinct positive integers')
            grid=tuple(tuple(row) for row in values)
            if (len(grid)!=24 or any(len(row)!=24 for row in grid)
                    or any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) for row in grid for v in row)):
                raise ValueError('CMAP needs a finite 24 by 24 energy grid per type')
            grid=tuple(tuple(map(float,row)) for row in grid)
            tables[label]=(grid,*_derivatives(grid));rows.append((label,grid))
        if not tables:raise ValueError('CMAP requires at least one energy map')
        topology=[];seen=set()
        for row in self.crossterms:
            row=tuple(row)
            if (len(row)!=6 or any(type(v) is not int for v in row) or len(set(row[:5]))!=5
                    or row[-1]<0 or (row[-1] and row[-1] not in tables)):
                raise ValueError('CMAP needs five distinct integer particle IDs and an available map type or zero')
            if row[:5] in seen:raise ValueError('duplicate ordered CMAP cross term')
            seen.add(row[:5]);topology.append(row)
        object.__setattr__(self,'maps',tuple(rows))
        object.__setattr__(self,'crossterms',tuple(topology))
        object.__setattr__(self,'_tables',MappingProxyType(tables))

    @classmethod
    def from_file(cls,path,*,crossterms,energy_scale=1.):
        """Read one to six unchanged CHARMM/LAMMPS coefficient maps."""
        fields=[]
        for line in Path(path).read_text().splitlines():fields.extend(line.split('#',1)[0].split())
        try:values=tuple(map(float,fields))
        except ValueError as exc:raise ValueError('CMAP files require numeric energy grids') from exc
        size=24*24
        if not values or len(values)%size or len(values)>6*size:
            raise ValueError('CMAP files must contain one to six complete 24 by 24 maps')
        maps=tuple((label+1,tuple(tuple(values[label*size+i*24:label*size+(i+1)*24]) for i in range(24)))
                   for label in range(len(values)//size))
        return cls(crossterms,maps,energy_scale)

    def surface(self,label,phi,psi):
        """Return energy and both angular derivatives (angles in radians)."""
        if type(label) is not int or label not in self._tables:
            raise ValueError('unknown CMAP energy map type')
        for angle in (phi,psi):_number(angle,'CMAP angle')
        coordinates=tuple(((angle+pi)%(2*pi))*24./(2*pi) for angle in (phi,psi))
        cells=tuple(min(23,floor(v)) for v in coordinates)
        first,dfirst=_basis(coordinates[0]-cells[0]);second,dsecond=_basis(coordinates[1]-cells[1])
        grid,dx,dy,mixed=self._tables[label]
        energy,derivative_x,derivative_y=0.,0.,0.
        for a in range(2):
            i=(cells[0]+a)%24
            for b in range(2):
                j=(cells[1]+b)%24
                for ax,by,value in ((a,b,grid[i][j]),(a+2,b,dx[i][j]),
                                    (a,b+2,dy[i][j]),(a+2,b+2,mixed[i][j])):
                    energy+=first[ax]*second[by]*value
                    derivative_x+=dfirst[ax]*second[by]*value
                    derivative_y+=first[ax]*dsecond[by]*value
        factor=self.energy_scale*24./(2*pi)
        return self.energy_scale*energy,factor*derivative_x,factor*derivative_y

    def _evaluate(self,state,tally):
        index={pid:i for i,pid in enumerate(state.ids)}
        forces=[[0.,0.,0.] for _ in state.ids];energy=0.
        for row in self.crossterms:
            if not row[-1] or self.energy_scale==0.:continue
            try:ids=tuple(index[pid] for pid in row[:5])
            except KeyError as exc:raise ValueError('unknown CMAP particle ID') from exc
            bonds=tuple(state.displacement(ids[k+1],ids[k]) for k in range(4))
            geometry=[];angles=[]
            for k in range(2):
                left=tuple(-v for v in bonds[k]);axis=bonds[k+1];right=bonds[k+2]
                def record(angle):
                    angles.append(angle)
                    return 0.,1.
                _,gradients=_torsion(left,axis,right,(),law=record)
                geometry.append(gradients)
            value,dphi,dpsi=self.surface(row[-1],*angles);energy+=value
            additions=[[0.,0.,0.] for _ in range(5)]
            for start,(derivative,gradients) in enumerate(zip((dphi,dpsi),geometry)):
                for k,gradient in enumerate(gradients):
                    for axis in range(3):additions[start+k][axis]-=derivative*gradient[axis]
            # _torsion's positive unit torque returns grad(phi), so the
            # negative energy derivative above supplies the physical force.
            for k,(i,addition) in enumerate(zip(ids,additions)):
                for axis in range(3):forces[i][axis]+=addition[axis]
                if tally is not None:
                    displacement=tuple(sum(bonds[b][axis] for b in range(k)) for axis in range(3))
                    _add_outer(tally,displacement,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))
