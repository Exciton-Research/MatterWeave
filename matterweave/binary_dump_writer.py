"""Streaming revision-two LAMMPS custom binary trajectory export."""

from math import isfinite
from numbers import Integral
from pathlib import Path
import struct

from .core import Cell,State
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


class BinaryDumpWriter:
    """Create binary custom frames exclusively, retaining full double precision.

    Default row IDs are one-based, as for native text dumps. preserve_ids
    instead retains positive State IDs; Frame owners remain one-based.
    Neither a constant frame cadence nor fixed particle count is required.
    """

    def __init__(self,path,*,endian='little',units=None,preserve_ids=False,
                 chunk_atoms=65536,max_atoms=1000000,max_values=10000000):
        if endian not in ('little','big'):raise ValueError('binary dump output endian must be little or big')
        if type(preserve_ids) is not bool:raise ValueError('binary dump preserve_ids must be boolean')
        if units is not None and (not isinstance(units,str) or not 1<=len(units)<=128 or any(not 33<=ord(c)<=126 for c in units)):raise ValueError('binary dump units must be a printable ASCII name of at most 128 characters')
        self.path=Path(path);self.endian='<' if endian=='little' else '>';self.units=units;self.preserve_ids=preserve_ids;self.chunk_atoms=_positive_integer(chunk_atoms,'chunk_atoms');self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_values=_positive_integer(max_values,'max_values');self._stream=None;self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('binary dump output requires at least one frame')

    def close(self):
        if self._stream is not None:self._stream.close()
        self._closed=True

    def write(self,frame,forces=None,*,box=None,time=None):
        if self._closed:raise ValueError('binary dump writer is closed')
        if isinstance(frame,LammpsData):frame=frame.state
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('binary dump step must fit a nonnegative 64-bit integer')
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('binary dump owner count exceeds max_atoms')
        settings=getattr(frame,'settings',None);cell=getattr(frame,'cell',None) or getattr(settings,'cell',None);box=box if box is not None else getattr(settings,'box',None)
        if cell is None and box is not None:cell=Cell(tuple(map(float,box)))
        if not isinstance(cell,Cell):raise ValueError('binary custom dump output requires an explicit cell or box')
        if isinstance(frame,State):masses=frame.masses
        else:
            try:masses=tuple(settings.masses)
            except TypeError:masses=(float(settings.masses),)*count
        ids=tuple(frame.ids) if isinstance(frame,State) and self.preserve_ids else tuple(range(1,count+1));types=getattr(frame,'types',None);charges=getattr(frame,'charges',None);radii=getattr(frame,'radii',None);spin=getattr(frame,'angular_velocities',None);axes=getattr(frame,'semiaxes',None);quaternions=getattr(frame,'quaternions',None);momenta=getattr(frame,'angular_momenta',None)
        if types is None:types=(1,)*count
        if charges is None:charges=(0.,)*count
        if forces is None:forces=getattr(frame,'forces',None)
        if len(ids)!=count or len(set(ids))!=count or any(isinstance(v,bool) or not isinstance(v,Integral) or not 1<=v<=9007199254740991 for v in ids):raise ValueError('binary dump IDs must be distinct positive exact double integers')
        if len(types)!=count or any(isinstance(v,bool) or not isinstance(v,Integral) or not 1<=v<=9007199254740991 for v in types):raise ValueError('binary dump types must be positive exact double integers')
        frame=State(ids,masses,frame.positions,frame.velocities,cell,step=int(frame.step),types=types,charges=charges,radii=radii,angular_velocities=spin,semiaxes=axes,quaternions=quaternions,angular_momenta=momenta)
        masses=frame.masses;types=frame.types;charges=frame.charges;radii=frame.radii;spin=frame.angular_velocities;axes=frame.semiaxes;quaternions=frame.quaternions;momenta=frame.angular_momenta
        columns=['id','type','mass','xu','yu','zu','vx','vy','vz','q']
        if forces is not None:columns.extend(('fx','fy','fz'))
        if radii is not None:columns.extend(('radius','omegax','omegay','omegaz'))
        if axes is not None:columns.extend(('shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz'))
        if count*len(columns)>self.max_values:raise ValueError('binary dump value count exceeds max_values')
        try:
            rows=[]
            for i in range(count):
                row=(ids[i],types[i],masses[i],*frame.positions[i],*frame.velocities[i],charges[i])
                if forces is not None:row+=tuple(forces[i])
                if radii is not None:row+=(radii[i],*spin[i])
                if axes is not None:row+=tuple(2*a for a in axes[i])+tuple(quaternions[i])+tuple(momenta[i])
                if len(row)!=len(columns) or not all(isfinite(v) for v in row):raise ValueError('binary dump output properties must be finite complete rows')
                rows.append(row)
        except (TypeError,IndexError) as exc:raise ValueError('binary dump property counts must match its owners') from exc
        if time is not None:_number(time,'binary dump time')
        lx,ly,lz=cell.lengths;kind=2 if any(cell.tilts) else 0;bounds=tuple(v for row in cell.vectors for v in row)+(0.,)*3 if kind else (0.,lx,0.,ly,0.,lz)
        if not all(map(isfinite,bounds)):raise ValueError('binary dump bounding box exceeds the finite range')
        parts=[]
        def pack(fmt,*values):parts.append(struct.pack(self.endian+fmt,*values))
        def text(value):raw=value.encode('ascii');pack('i',len(raw));parts.append(raw)
        chunk_size=min(self.chunk_atoms,2147483647//len(columns));chunks=(count+chunk_size-1)//chunk_size
        pack('q',-10);parts.append(b'DUMPCUSTOM');pack('2i',1,2);pack('2q',int(frame.step),count);pack('i',kind);pack('6i',*(v for flag in cell.periodic for v in ((0,0) if flag else (1,1))));pack(str(len(bounds))+'d',*bounds);pack('i',len(columns));text(self.units if self.units is not None and not self._count else '');pack('B',int(time is not None))
        if time is not None:pack('d',float(time))
        text(' '.join(columns));pack('i',chunks)
        for start in range(0,count,chunk_size):
            values=tuple(v for row in rows[start:start+chunk_size] for v in row);pack('i',len(values));pack(str(len(values))+'d',*values)
        payload=b''.join(parts)
        if self._stream is None:self._stream=self.path.open('xb')
        self._stream.write(payload);self._stream.flush();self._count+=1


def write_lammps_binary_dump(path,frames,**options):
    """Write an iterable of native snapshots as full-precision binary frames."""
    with BinaryDumpWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
