"""Bounded import of legacy and revisioned LAMMPS binary custom dumps."""

from dataclasses import dataclass
from io import StringIO
from itertools import islice
from math import isfinite
from pathlib import Path
import struct

from .datafile import LammpsData
from .dumpfile import _iter_lammps_dump_stream,_dump_options
from .structure import _positive_integer


_MAGIC=b'DUMPCUSTOM'
_INTEGER_COLUMNS=frozenset(('id','type','mol','ix','iy','iz'))


@dataclass(frozen=True)
class BinaryDumpHeader:
    step: int
    atom_count: int
    columns: tuple
    units: object
    time: object
    endian: str
    revision: int
    bigint_bytes: int
    chunks: int
    cell_kind: int
    boundary: tuple
    bounds: tuple


@dataclass(frozen=True)
class BinaryDumpData(LammpsData):
    """Imported native state and original numeric rows sorted by positive ID.

    Raw values retain source coordinates/basis and every custom column;
    State follows the established origin, image and rotation conventions.
    """
    header: object = None
    values: tuple = ()


def _read(stream,size,label):
    data=stream.read(size)
    if len(data)!=size:raise ValueError('truncated binary custom dump while reading '+label)
    return data


def _columns(values,limit):
    if isinstance(values,str):values=values.split()
    try:values=tuple(islice(iter(values),limit+1))
    except TypeError as exc:raise ValueError('binary dump columns need distinct names') from exc
    if not values or len(values)>limit or any(not isinstance(v,str) or not v or any(not 33<=ord(c)<=126 for c in v) for v in values) or len(set(values))!=len(values):raise ValueError('binary dump columns need bounded distinct ASCII names without spaces')
    return values


def iter_lammps_binary_dump(path,*,columns=None,endian='auto',bigint_bytes=8,
        mass_by_type=(),orientation_frame='restricted',max_atoms=1000000,
        max_values=10000000,max_columns=256,max_chunks=1000000,max_header_bytes=1048576):
    """Yield native imports with original binary header and numeric columns.

    Modern DUMPCUSTOM revision two carries column names and byte order.
    Legacy files require explicit byte order and column names; revision one
    requires column names. Both 32/64-bit timestep/count layouts are explicit.
    """
    if orientation_frame not in ('restricted','general'):raise ValueError('dump orientation_frame must be restricted or general')
    if endian not in ('auto','little','big'):raise ValueError('binary dump endian must be auto, little or big')
    if type(bigint_bytes) is not int or bigint_bytes not in (4,8):raise ValueError('binary dump bigint_bytes must be four or eight')
    limits={name:_positive_integer(value,name) for name,value in (('max_atoms',max_atoms),('max_values',max_values),('max_columns',max_columns),('max_chunks',max_chunks),('max_header_bytes',max_header_bytes))};max_atoms=limits['max_atoms'];max_values=limits['max_values'];max_columns=limits['max_columns'];max_chunks=limits['max_chunks'];max_header_bytes=limits['max_header_bytes'];explicit=None if columns is None else _columns(columns,max_columns);units=None;big='q' if bigint_bytes==8 else 'i';masses=_dump_options(mass_by_type,orientation_frame)
    with Path(path).open('rb') as stream:
        while True:
            first=stream.read(bigint_bytes)
            if not first:return
            if len(first)!=bigint_bytes:raise ValueError('truncated binary custom dump timestep')
            order=('<' if endian=='little' else '>') if endian!='auto' else next((v for v in ('<','>') if struct.unpack(v+big,first)[0]==-len(_MAGIC)),None)
            if order is None:raise ValueError('legacy binary custom dumps require explicit endian and columns')
            def unpack(fmt,label):return struct.unpack(order+fmt,_read(stream,struct.calcsize(order+fmt),label))
            def text(label):
                length=unpack('i',label+' length')[0]
                if not 0<=length<=max_header_bytes:raise ValueError('binary dump '+label+' length exceeds its permitted range')
                try:value=_read(stream,length,label).decode('ascii')
                except UnicodeDecodeError as exc:raise ValueError('binary dump '+label+' must contain ASCII text') from exc
                if any(not 32<=ord(c)<=126 for c in value):raise ValueError('binary dump '+label+' must contain printable ASCII text')
                return value
            step=struct.unpack(order+big,first)[0];revision=0
            if step<0:
                if step!=-len(_MAGIC) or _read(stream,len(_MAGIC),'format magic')!=_MAGIC:raise ValueError('binary dump requires DUMPCUSTOM format magic')
                byte_flag,revision=unpack('2i','byte order and revision')
                if byte_flag!=1 or revision not in (1,2):raise ValueError('unsupported binary dump byte marker or revision')
                step=unpack(big,'timestep')[0]
            if step<0:raise ValueError('binary dump timestep must be nonnegative')
            count=unpack(big,'atom count')[0];kind=unpack('i','cell kind')[0];boundary=unpack('6i','boundary flags')
            if not 1<=count<=max_atoms:raise ValueError('binary dump atom count exceeds its permitted range')
            if kind not in (0,1,2):raise ValueError('binary dump cell kind must be orthogonal, restricted or general')
            if any(v not in (0,1,2,3) for v in boundary):raise ValueError('binary dump has unsupported boundary flags')
            bounds=unpack(str((6,9,12)[kind])+'d','cell bounds')
            if not all(map(isfinite,bounds)):raise ValueError('binary dump cell bounds must be finite')
            fields=unpack('i','column count')[0]
            if not 1<=fields<=max_columns or count*fields>max_values:raise ValueError('binary dump column/value count exceeds its permitted range')
            time=None;names=explicit
            if revision==2:
                current_units=text('units')
                if current_units:units=current_units
                flag=unpack('B','time flag')[0]
                if flag not in (0,1):raise ValueError('binary dump time flag must be zero or one')
                if flag:
                    time=unpack('d','time')[0]
                    if not isfinite(time):raise ValueError('binary dump time must be finite')
                names=_columns(text('columns'),max_columns)
                if explicit is not None and names!=explicit:raise ValueError('explicit binary columns differ from the embedded names')
            if names is None or len(names)!=fields:raise ValueError('binary dump requires explicit matching column names for legacy/revision-one records')
            if 'id' not in names:raise ValueError('binary custom dump import requires an id column')
            chunks=unpack('i','chunk count')[0]
            if not 1<=chunks<=max_chunks:raise ValueError('binary dump chunk count exceeds its permitted range')
            values=[];total=0
            for _ in range(chunks):
                size=unpack('i','chunk length')[0]
                if size<0 or size%fields or total+size>count*fields:raise ValueError('binary dump chunk length does not match its atom/column counts')
                raw=_read(stream,8*size,'numeric chunk');rows=iter(struct.iter_unpack(order+'d',raw))
                for _ in range(size//fields):
                    row=tuple(next(rows)[0] for k in names)
                    if not all(map(isfinite,row)):raise ValueError('binary custom dump properties must be finite')
                    for name,value in zip(names,row):
                        if name in _INTEGER_COLUMNS and (not value.is_integer() or abs(value)>9007199254740991):raise ValueError('binary dump integer properties must be exact double integers within 2^53-1')
                    values.append(row)
                total+=size
            if total!=count*fields:raise ValueError('binary dump chunks do not contain the declared atom count')
            index=names.index('id');values.sort(key=lambda row:row[index]);flags=tuple(''.join('pfsm'[v] for v in boundary[2*k:2*k+2]) for k in range(3));lines=['ITEM: TIMESTEP',str(step),'ITEM: NUMBER OF ATOMS',str(count),'ITEM: BOX BOUNDS '+('xy xz yz ' if kind==1 else 'abc origin ' if kind==2 else '')+' '.join(flags)]
            if kind==2:cell_rows=tuple(bounds[3*k:3*k+3]+(bounds[9+k],) for k in range(3))
            else:cell_rows=tuple(bounds[2*k:2*k+2]+((bounds[6+k],) if kind==1 else ()) for k in range(3))
            lines.extend(' '.join(format(v,'.17g') for v in row) for row in cell_rows);lines.append('ITEM: ATOMS '+' '.join(names));lines.extend(' '.join(str(int(v)) if name in _INTEGER_COLUMNS else format(v,'.17g') for name,v in zip(names,row)) for row in values);snapshot=next(_iter_lammps_dump_stream(StringIO('\n'.join(lines)+'\n'),mass_by_type=masses,orientation_frame=orientation_frame));header=BinaryDumpHeader(step,count,names,units,time,'little' if order=='<' else 'big',revision,bigint_bytes,chunks,kind,boundary,bounds);result=BinaryDumpData(snapshot.state,snapshot.topology,snapshot.coefficients,snapshot.molecule_ids,snapshot.origin,'binary_custom_dump',header,tuple(values));object.__setattr__(result,'source_to_native',snapshot.source_to_native);yield result


def read_lammps_binary_dump(path,*,frame=0,**options):
    """Read one zero-based binary custom-dump frame with explicit mass metadata."""
    if type(frame) is not int or frame<0:raise ValueError('binary dump frame must be a nonnegative integer')
    for index,snapshot in enumerate(iter_lammps_binary_dump(path,**options)):
        if index==frame:return snapshot
    raise ValueError('requested binary custom dump frame is not present')
