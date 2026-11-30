"""CHARMM coordinate DCD trajectories with explicit particle metadata."""

from contextlib import closing
from dataclasses import dataclass
from math import cos, floor, hypot, isfinite, pi, sqrt
from numbers import Integral, Real
from pathlib import Path
import struct
from types import MappingProxyType

from .core import Cell, State, particle_type, vector
from .datafile import LammpsData
from .interactions import _number


@dataclass(frozen=True)
class DCDHeader:
    atom_count: int
    frame_count: int
    start: int
    interval: int
    last_step: int
    dt: float
    endian: str
    titles: tuple
    unit_cell: bool
    fixed_atom_count: int = 0
    free_atom_indices: tuple = ()


@dataclass(frozen=True)
class DCDData(LammpsData):
    """Coordinate snapshot, supplied static metadata, and original DCD header."""
    header: object = None
    frame_index: int = 0


def _integer(value, label, minimum=0, maximum=2147483647):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('DCD '+label+' must be an integer from '+str(minimum)+' to '+str(maximum))
    return value


def _record(stream, endian, *, size=None, limit=None):
    first = stream.read(4)
    if len(first) != 4:
        raise ValueError('truncated DCD record marker')
    length = struct.unpack(endian+'I', first)[0]
    if (size is not None and length != size) or (limit is not None and length > limit):
        raise ValueError('unsupported DCD record length')
    payload = stream.read(length)
    if len(payload) != length or stream.read(4) != first:
        raise ValueError('truncated DCD record or mismatched record markers')
    return payload


def _header(stream, max_atoms):
    _integer(max_atoms, 'max_atoms', 1, 1073741823)
    first = stream.read(4)
    endian = '<' if first == struct.pack('<I', 84) else '>' if first == struct.pack('>I', 84) else None
    if endian is None:
        raise ValueError('DCD requires CHARMM CORD with 32-bit record markers')
    stream.seek(0)
    payload = _record(stream, endian, size=84)
    if payload[:4] != b'CORD':
        raise ValueError('DCD requires coordinate CORD records')
    words = struct.unpack(endian+'9if10i', payload[4:])
    count, start, interval, last = words[:4]
    if any(words[11:19]) or words[19] <= 0 or words[10] not in (0, 1):
        raise ValueError('DCD extra dimensions and XPlor headers are unsupported')
    for value, label in ((count, 'frame count'), (start, 'start'), (last, 'last step')):
        _integer(value, label)
    _integer(interval, 'interval', 1 if count > 1 else 0)
    if count and last != start+(count-1)*interval:
        raise ValueError('DCD header requires a constant step interval')
    if not isfinite(words[9]) or words[9] < 0:
        raise ValueError('DCD timestep must be finite and nonnegative')
    title = _record(stream, endian, limit=80004)
    if len(title) < 4:
        raise ValueError('DCD title record is incomplete')
    ntitle = struct.unpack(endian+'i', title[:4])[0]
    if ntitle < 0 or len(title) != 4+80*ntitle:
        raise ValueError('DCD title count does not match its record')
    titles = tuple(title[4+80*i:84+80*i].decode('ascii', errors='replace').rstrip(' \x00')
                   for i in range(ntitle))
    atoms = struct.unpack(endian+'i', _record(stream, endian, size=4))[0]
    _integer(atoms, 'atom count', 1, max_atoms)
    fixed=_integer(words[8],'fixed atom count',0,atoms);free=()
    if fixed:
        count_free=atoms-fixed;values=struct.unpack(endian+str(count_free)+'i',_record(stream,endian,size=4*count_free))
        if len(set(values))!=count_free or any(not 1<=i<=atoms for i in values):raise ValueError('DCD free-atom indices must be distinct one-based file rows')
        free=tuple(i-1 for i in values)
    return DCDHeader(atoms, count, start, interval, last, words[9],
                     'little' if endian == '<' else 'big', titles, bool(words[10]),fixed,free), endian


def read_dcd_header(path, *, max_atoms=1000000):
    """Inspect the header without guessing masses, units, or boundary flags."""
    with Path(path).open('rb') as stream:
        return _header(stream, max_atoms)[0]


def _cell(values, periodic):
    a, gamma, b, beta, alpha, c = values
    if not all(map(isfinite, values)) or min(a, b, c) <= 0:
        raise ValueError('DCD unit cell requires finite positive lengths')
    angles = (alpha, beta, gamma)
    if not all(-1 <= v <= 1 for v in angles):
        if not all(0 < v < 180 for v in angles):
            raise ValueError('DCD cell angles must be cosines or degrees')
        alpha, beta, gamma = (cos(v*pi/180) for v in angles)
    sine2 = (1-gamma)*(1+gamma)
    if sine2 <= 0:
        raise ValueError('DCD unit cell is degenerate')
    sine = sqrt(sine2)
    z = (alpha-beta*gamma)/sine
    height2 = (1-beta)*(1+beta)-z*z
    if height2 <= 0:
        raise ValueError('DCD unit cell angles do not define a positive volume')
    return Cell((a, b*sine, c*sqrt(height2)), (b*gamma, c*beta, c*z), periodic)


def _metadata(count, template, masses, mass_by_type, types, charges, ids):
    if template is not None:
        if any(v is not None for v in (masses, types, charges, ids)) or mass_by_type:
            raise ValueError('choose a DCD template or explicit particle metadata')
        state = template.state if isinstance(template, LammpsData) else template
        if not isinstance(state, State) or state.radii is not None or state.semiaxes is not None:
            raise ValueError('DCD template must be a point-particle State or LammpsData')
        if len(state.ids) != count:
            raise ValueError('DCD atom count differs from its template')
        order = sorted(range(count), key=state.ids.__getitem__)
        return tuple(tuple(getattr(state, name)[i] for i in order)
                     for name in ('ids', 'masses', 'types', 'charges'))
    ids = tuple(range(count)) if ids is None else tuple(ids)
    types = (1,)*count if types is None else tuple(types)
    charges = (0.,)*count if charges is None else tuple(charges)
    if masses is not None and mass_by_type:
        raise ValueError('choose DCD masses or mass_by_type')
    if masses is None:
        mapping = {}
        rows = mass_by_type.items() if isinstance(mass_by_type, dict) else mass_by_type
        for label, mass in rows:
            label = particle_type(label)
            _number(mass, 'DCD mass', positive=True)
            if label in mapping:
                raise ValueError('DCD mass_by_type repeats a type')
            mapping[label] = mass
        try:
            masses = tuple(mapping[t] for t in types)
        except KeyError as exc:
            raise ValueError('DCD requires explicit masses for every particle type') from exc
    elif isinstance(masses, Real):
        masses = (masses,)*count
    masses = tuple(masses)
    for mass in masses:
        _number(mass, 'DCD mass', positive=True)
    # State validates lengths, positive masses, IDs, types, and finite charges.
    check = State(ids, tuple(masses), ((0., 0., 0.),)*count, ((0., 0., 0.),)*count,
                  types=types, charges=charges)
    return check.ids, check.masses, check.types, check.charges


def iter_dcd(path, *, template=None, masses=None, mass_by_type=(), types=None, charges=None,
             ids=None, periodic=None, cell=None, origin=None, max_atoms=1000000):
    """Yield coordinate frames with zero velocities and explicitly supplied masses.

    Template particles follow sorted IDs, matching LAMMPS DCD output. Explicit
    arrays follow file order. Periodicity defaults to the template/fallback cell,
    or all three axes for a recorded cell. No time or length conversion is made.
    """
    base = template.state if isinstance(template, LammpsData) else template
    if base is not None and not isinstance(base, State):
        raise ValueError('DCD template must be a State or LammpsData')
    if cell is not None and not isinstance(cell, Cell):
        raise ValueError('DCD fallback cell must be a Cell')
    fallback = cell if cell is not None else base.cell if base is not None else None
    flags = tuple(periodic) if periodic is not None else fallback.periodic if fallback else (True,)*3
    if len(flags) != 3 or any(type(p) is not bool for p in flags):
        raise ValueError('DCD periodic requires three booleans')
    origin = vector(origin if origin is not None else template.origin if isinstance(template, LammpsData) else (0.,)*3)
    with Path(path).open('rb') as stream:
        header, endian = _header(stream, max_atoms)
        metadata = _metadata(header.atom_count, template, masses, mass_by_type, types, charges, ids)
        topology = template.topology if isinstance(template, LammpsData) else MappingProxyType({})
        coefficients = template.coefficients if isinstance(template, LammpsData) else MappingProxyType({})
        molecules = template.molecule_ids if isinstance(template, LammpsData) else (0,)*header.atom_count
        if isinstance(template, LammpsData):
            index = {pid:i for i,pid in enumerate(template.state.ids)}
            molecules = tuple(molecules[index[pid]] for pid in metadata[0])
        if not header.unit_cell and fallback is None and periodic is not None and any(flags):
            raise ValueError('DCD periodic axes require a recorded or supplied cell')
        coordinate_axes=None
        for frame in range(header.frame_count):
            geometry = _cell(struct.unpack(endian+'6d', _record(stream, endian, size=48)), flags) if header.unit_cell else (
                Cell(fallback.lengths, fallback.tilts, flags) if fallback else None)
            count=header.atom_count if not frame or not header.fixed_atom_count else len(header.free_atom_indices)
            axes=[struct.unpack(endian+str(count)+'f',_record(stream,endian,size=4*count)) for _ in range(3)]
            if frame and header.fixed_atom_count:
                for axis,values in zip(coordinate_axes,axes):
                    for i,value in zip(header.free_atom_indices,values):axis[i]=value
            else:coordinate_axes=[list(axis) for axis in axes]
            positions = tuple(tuple(coordinate_axes[j][i]-origin[j] for j in range(3)) for i in range(header.atom_count))
            state = State(metadata[0], metadata[1], positions, ((0.,)*3,)*header.atom_count,
                          geometry, header.start+frame*header.interval, types=metadata[2], charges=metadata[3])
            result = DCDData(state, topology, coefficients, molecules, origin, 'dcd', header, frame)
            if isinstance(template, LammpsData):
                object.__setattr__(result, 'type_labels', template.type_labels)
            yield result
        if stream.read(1):
            raise ValueError('DCD contains frames or bytes beyond its declared frame count')


def read_dcd(path, *, frame=0, **options):
    """Read a zero-based coordinate frame; this is not a simulation checkpoint."""
    _integer(frame, 'frame')
    with closing(iter_dcd(path, **options)) as frames:
        for index, result in enumerate(frames):
            if index == frame:
                return result
    raise ValueError('DCD does not contain the selected frame')


def _pack_record(endian, payload):
    marker = struct.pack(endian+'I', len(payload))
    return marker+payload+marker


def _cell_values(cell):
    a, ly, lz = cell.lengths
    xy, xz, yz = cell.tilts
    b, c = hypot(xy, ly), hypot(xz, yz, lz)
    values = (a, xy/b, b, xz/c, (xy/b)*(xz/c)+(ly/b)*(yz/c), c)
    _cell(values, cell.periodic)  # Reject geometries lost to angle roundoff.
    return values


class DCDWriter:
    """Create a fixed-cadence DCD, sorting IDs and updating counts per frame.

    Files are created exclusively on the first valid frame. Coordinates are
    unwrapped by default. dt=0 marks unknown physical time (e.g. staged runs).
    """

    def __init__(self, path, *, dt=0., interval=1, unwrap=True, endian='little', title='Written by MatterWeave',fixed_ids=()):
        _integer(interval, 'interval', 1)
        if isinstance(dt, bool) or not isinstance(dt, Real) or not isfinite(dt) or dt < 0:
            raise ValueError('DCD timestep must be finite and nonnegative')
        try:
            stored_dt = struct.unpack('<f', struct.pack('<f', dt))[0]
        except (OverflowError, struct.error) as exc:
            raise ValueError('DCD timestep must fit in a 32-bit float') from exc
        if not isfinite(stored_dt) or (dt > 0 and stored_dt == 0):
            raise ValueError('DCD timestep must fit in a 32-bit float')
        if type(unwrap) is not bool or endian not in ('little', 'big'):
            raise ValueError('DCD requires boolean unwrap and little or big endian')
        if not isinstance(title, str):
            raise ValueError('DCD title must be ASCII text of at most 80 characters')
        try:
            title_bytes = title.encode('ascii')
        except UnicodeError as exc:
            raise ValueError('DCD title must be ASCII text') from exc
        if len(title_bytes) > 80 or any(c < 32 or c > 126 for c in title_bytes):
            raise ValueError('DCD title must be printable ASCII text of at most 80 characters')
        try:fixed_ids=tuple(fixed_ids)
        except TypeError as exc:raise ValueError('DCD fixed IDs must be a sequence of integers') from exc
        if any(type(pid) is not int for pid in fixed_ids) or len(set(fixed_ids))!=len(fixed_ids):raise ValueError('DCD fixed IDs must be distinct integers')
        self.fixed_ids=tuple(sorted(fixed_ids))
        self.path, self.dt, self.interval, self.unwrap = Path(path), float(dt), interval, unwrap
        self.endian, self.title = '<' if endian == 'little' else '>', title_bytes.ljust(80, b' ')
        self._stream, self._count, self._closed = None, 0, False

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()
        if kind is None and not self._count:
            raise ValueError('DCD output requires at least one frame')

    def close(self):
        if self._stream is not None:
            self._stream.close()
        self._closed = True

    def write(self, frame):
        if self._closed:
            raise ValueError('DCD writer is closed')
        if isinstance(frame.step, bool) or not isinstance(frame.step, Integral):
            raise ValueError('DCD step must be an integer')
        step = int(frame.step)
        _integer(step, 'step')
        count = len(frame.positions)
        _integer(count, 'atom count', 1, 1073741823)
        ids = tuple(getattr(frame, 'ids', range(count)))
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError('DCD requires one distinct ID per particle')
        order = sorted(range(count), key=ids.__getitem__)
        sorted_ids = tuple(ids[i] for i in order)
        if not set(self.fixed_ids)<=set(sorted_ids):raise ValueError('DCD fixed IDs contain unknown particle IDs')
        fixed_set=set(self.fixed_ids)
        fixed_indices=tuple(i for i,pid in enumerate(sorted_ids) if pid in fixed_set) if fixed_set else ()
        free_indices=tuple(i for i,pid in enumerate(sorted_ids) if pid not in fixed_set) if fixed_set else ()
        settings = getattr(frame, 'settings', None)
        cell = frame.cell if isinstance(frame, State) else getattr(settings, 'cell', None)
        if cell is None and settings is not None and getattr(settings, 'box', None) is not None:
            cell = Cell(tuple(settings.box))
        if self.dt and settings is not None and settings.dt != self.dt:
            raise ValueError('DCD fixed timestep changed; use dt=0 for unknown physical time')
        if self._count and (sorted_ids != self._ids or step != self._start+self._count*self.interval or
                            (cell is not None) != self._has_cell):
            raise ValueError('DCD requires constant IDs, cell presence, and step interval')
        _integer(self._count+1, 'frame count')
        positions = [vector(frame.positions[i]) for i in order]
        if not self.unwrap and cell is not None:
            positions = [cell.cartesian(tuple(v-floor(v) if flag else v for v, flag in
                                             zip(cell.fractional(p), cell.periodic))) for p in positions]
        records = [_pack_record(self.endian, struct.pack(self.endian+'6d', *_cell_values(cell)))] if cell else []
        stored=[]
        try:
            for axis in range(3):
                values = [p[axis] for p in positions]
                packed = struct.pack(self.endian+str(count)+'f', *values)
                decoded=struct.unpack(self.endian+str(count)+'f',packed)
                if not all(map(isfinite,decoded)):
                    raise ValueError('DCD coordinates must fit in finite 32-bit floats')
                stored.append(tuple(decoded[i] for i in fixed_indices))
                if self._count and self.fixed_ids:packed=struct.pack(self.endian+str(len(free_indices))+'f',*(decoded[i] for i in free_indices))
                records.append(_pack_record(self.endian, packed))
        except (OverflowError, struct.error) as exc:
            raise ValueError('DCD coordinates must fit in finite 32-bit floats') from exc
        fixed_reference=tuple(zip(*stored))
        if self._count and fixed_reference!=self._fixed_reference:raise ValueError('DCD fixed coordinates changed at float32 precision')
        if self._stream is None:
            words = [0, step, self.interval, step]+[0]*4+[len(self.fixed_ids),self.dt, int(cell is not None)]+[0]*8+[24]
            header = _pack_record(self.endian, b'CORD'+struct.pack(self.endian+'9if10i', *words))
            header += _pack_record(self.endian, struct.pack(self.endian+'i', 1)+self.title)
            header += _pack_record(self.endian, struct.pack(self.endian+'i', count))
            if self.fixed_ids:header+=_pack_record(self.endian,struct.pack(self.endian+str(len(free_indices))+'i',*(i+1 for i in free_indices)))
            self._stream = self.path.open('xb')
            self._stream.write(header)
            self._ids, self._start, self._has_cell = sorted_ids, step, cell is not None
            self._fixed_reference=fixed_reference
        self._stream.write(b''.join(records))
        self._count += 1
        self._stream.seek(8)
        self._stream.write(struct.pack(self.endian+'i', self._count))
        self._stream.seek(20)
        self._stream.write(struct.pack(self.endian+'i', step))
        self._stream.seek(0, 2)
        self._stream.flush()


def write_dcd(path, frames, **options):
    """Create a coordinate trajectory from State or NumPy Frame objects."""
    with DCDWriter(path, **options) as writer:
        for frame in frames:
            writer.write(frame)
