"""Read text custom-dump snapshots with explicit masses and cell conventions."""

from math import isfinite
from pathlib import Path
from types import MappingProxyType

from .core import Cell,State,particle_type
from .datafile import LammpsData
from .interactions import _number
from .cell_basis import canonical_cell,rotate,rotation_quaternion
from .rotation import multiply,quaternion


def _line(stream,label):
    line = stream.readline()
    if not line:
        raise ValueError('truncated custom dump while reading '+label)
    return line.strip()


def _integer(value,label,minimum=0):
    try:
        result = int(value)
    except (TypeError,ValueError) as exc:
        raise ValueError('dump '+label+' must be an integer') from exc
    if minimum is not None and result < minimum:
        raise ValueError('dump '+label+' is below its permitted range')
    return result


def _float(value):
    try:
        result = float(value)
    except (TypeError,ValueError) as exc:
        raise ValueError('custom dump requires finite numeric coordinates and properties') from exc
    if not isfinite(result):
        raise ValueError('custom dump requires finite numeric coordinates and properties')
    return result


def _group(columns,names):
    present = [name in columns for name in names]
    if any(present) and not all(present):
        raise ValueError('custom dump requires all columns in '+','.join(names))
    return all(present)


def _cell(stream,header):
    options = header.split()[3:]
    tilted = options[:3] == ['xy','xz','yz']
    general = options[:2] == ['abc','origin']
    flags = options[2:] if general else options[3:] if tilted else options
    if (len(flags) != 3 or any(len(f) != 2 or set(f)-set('pfsm') or ('p' in f and f != 'pp') for f in flags)):
        raise ValueError('custom dump requires orthogonal, restricted or abc origin bounds with three boundary flags')
    bounds = [tuple(map(_float,_line(stream,'box bounds').split())) for _ in range(3)]
    if any(len(row) != (4 if general else 3 if tilted else 2) for row in bounds):
        raise ValueError('custom dump box bounds have the wrong number of columns')
    if general:
        cell,rotation = canonical_cell(tuple(row[:3] for row in bounds),tuple(f == 'pp' for f in flags))
        return cell,tuple(row[3] for row in bounds),rotation
    xy,xz,yz = (row[2] for row in bounds) if tilted else (0.,0.,0.)
    origin = (bounds[0][0]-min(0.,xy,xz,xy+xz),bounds[1][0]-min(0.,yz),bounds[2][0])
    high = (bounds[0][1]-max(0.,xy,xz,xy+xz),bounds[1][1]-max(0.,yz),bounds[2][1])
    return Cell(tuple(b-a for a,b in zip(origin,high)),(xy,xz,yz),tuple(f == 'pp' for f in flags)),origin,None


def _dump_options(mass_by_type,orientation_frame):
    if orientation_frame not in ('restricted','general'):
        raise ValueError('dump orientation_frame must be restricted or general')
    masses = {}
    rows = mass_by_type.items() if isinstance(mass_by_type,dict) else mass_by_type
    for label,value in rows:
        label = particle_type(label)
        if label in masses:
            raise ValueError('mass_by_type repeats a particle type')
        _number(value,'dump mass',positive=True)
        masses[label] = float(value)
    return masses


def _iter_lammps_dump_stream(stream,*,mass_by_type=(),orientation_frame='restricted'):
    """Yield LammpsData snapshots from an uncompressed text custom dump.

    Sort positive atom IDs, subtract the source cell origin, retain absolute
    timesteps and unwrap wrapped coordinates when image columns are present.
    Explicit mass_by_type values override per-atom mass columns.
    """
    masses=_dump_options(mass_by_type,orientation_frame)
    while True:
        header = stream.readline()
        if not header:
            return
        if not header.strip():
            continue
        if header.strip() != 'ITEM: TIMESTEP':
            raise ValueError('custom dump frame must start with ITEM: TIMESTEP')
        step = _integer(_line(stream,'timestep'),'timestep')
        if _line(stream,'atom count header') != 'ITEM: NUMBER OF ATOMS':
            raise ValueError('custom dump requires ITEM: NUMBER OF ATOMS')
        count = _integer(_line(stream,'atom count'),'atom count',1)
        header = _line(stream,'box header')
        if not header.startswith('ITEM: BOX BOUNDS '):
            raise ValueError('custom dump requires ITEM: BOX BOUNDS')
        cell,origin,rotation = _cell(stream,header)
        header = _line(stream,'atom columns').split()
        if header[:2] != ['ITEM:','ATOMS']:
            raise ValueError('custom dump requires ITEM: ATOMS column names')
        columns = header[2:]
        if len(set(columns)) != len(columns) or 'id' not in columns:
            raise ValueError('custom dump requires distinct columns including id')
        position = next((names for names in (('xu','yu','zu'),('xsu','ysu','zsu'),('x','y','z'),('xs','ys','zs'))
                         if all(name in columns for name in names)),None)
        if position is None:
            raise ValueError('custom dump requires a complete Cartesian or scaled position triplet')
        scaled = position[0] in ('xs','xsu')
        wrapped = position[0] in ('x','xs')
        images = _group(columns,('ix','iy','iz'))
        velocities = _group(columns,('vx','vy','vz'))
        spin = _group(columns,('omegax','omegay','omegaz'))
        shape = _group(columns,('shapex','shapey','shapez'))
        orientation = _group(columns,('quatw','quati','quatj','quatk'))
        angular = _group(columns,('angmomx','angmomy','angmomz'))
        radii = 'radius' in columns or 'diameter' in columns
        if (shape != orientation or (angular and not shape) or (spin and not radii) or (shape and radii)):
            raise ValueError('custom dump finite particles require consistent radius/spin or shape/quaternion columns')
        records = []
        for _ in range(count):
            values = _line(stream,'atom row').split()
            if len(values) != len(columns):
                raise ValueError('custom dump atom row does not match its column header')
            row = dict(zip(columns,values))
            pid = _integer(row['id'],'atom ID',1)
            label = _integer(row.get('type','1'),'particle type',1)
            mass = masses.get(label)
            if mass is None:
                if 'mass' not in row:
                    raise ValueError('custom dump requires mass columns or mass_by_type for every type')
                mass = _float(row['mass'])
            coordinates = tuple(_float(row[name]) for name in position)
            x = cell.cartesian(coordinates) if scaled else tuple(a-b for a,b in zip(coordinates,origin))
            if rotation is not None and not scaled:
                x = rotate(rotation,x)
            if wrapped and images:
                image = tuple(_integer(row[name],'image flag',None) for name in ('ix','iy','iz'))
                if any(n and not p for n,p in zip(image,cell.periodic)):
                    raise ValueError('dump image flags must be zero along open directions')
                x = tuple(a+b for a,b in zip(x,cell.cartesian(image)))
            v = tuple(_float(row[n]) for n in ('vx','vy','vz')) if velocities else (0.,)*3
            if rotation is not None:
                v = rotate(rotation,v)
            radius = (_float(row['radius']) if 'radius' in row else _float(row['diameter'])/2) if radii else None
            omega = tuple(_float(row[n]) for n in ('omegax','omegay','omegaz')) if spin else (0.,)*3
            axes = tuple(_float(row[n])/2 for n in ('shapex','shapey','shapez')) if shape else None
            q = tuple(_float(row[n]) for n in ('quatw','quati','quatj','quatk')) if orientation else None
            if shape and not any(axes) and not any(q):
                # Source point rows have no stored quaternion. Preserve a
                # valid identity placeholder without assigning a rotor.
                q = (1.,0.,0.,0.)
            moment = tuple(_float(row[n]) for n in ('angmomx','angmomy','angmomz')) if angular else (0.,)*3
            if rotation is not None:
                omega,moment = rotate(rotation,omega),rotate(rotation,moment)
                if shape and any(axes) and orientation_frame == 'general':
                    q = multiply(rotation_quaternion(rotation),quaternion(q))
            records.append((pid,label,mass,x,v,_float(row.get('q','0')),radius,omega,axes,q,moment,
                            _integer(row.get('mol','0'),'molecule ID')))
        records.sort(key=lambda row:row[0])
        data = tuple(zip(*records))
        state = State(data[0],data[2],data[3],data[4],cell,step=step,types=data[1],charges=data[5],
            radii=data[6] if radii else None,angular_velocities=data[7] if radii else None,
            semiaxes=data[8] if shape else None,quaternions=data[9] if shape else None,
            angular_momenta=data[10] if shape else None)
        topology = MappingProxyType(dict(Bonds=(),Angles=(),Dihedrals=(),Impropers=()))
        imported = LammpsData(state,topology,MappingProxyType({}),data[11],origin,'custom_dump')
        if rotation is not None:
            object.__setattr__(imported,'source_to_native',rotation)
        yield imported



def iter_lammps_dump(path,*,mass_by_type=(),orientation_frame='restricted'):
    """Yield sorted, unwrapped snapshots from a text custom dump."""
    masses=_dump_options(mass_by_type,orientation_frame)
    with Path(path).open() as stream:
        yield from _iter_lammps_dump_stream(stream,mass_by_type=masses,orientation_frame=orientation_frame)


def read_lammps_dump(path,*,frame=0,mass_by_type=(),orientation_frame='restricted'):
    """Read one zero-based custom-dump frame; no thermostat state is inferred."""
    if type(frame) is not int or frame < 0:
        raise ValueError('dump frame must be a nonnegative integer')
    for index,snapshot in enumerate(iter_lammps_dump(path,mass_by_type=mass_by_type,orientation_frame=orientation_frame)):
        if index == frame:
            return snapshot
    raise ValueError('requested custom dump frame is not present')
