"""Bounded GRO coordinates, velocities and restricted triclinic cells."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import isfinite
from numbers import Integral
from pathlib import Path
import re
from types import MappingProxyType

from .core import Cell,State,particle_type
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


@dataclass(frozen=True)
class GROData(LammpsData):
    names: tuple = ()
    residues: tuple = ()
    serials: tuple = ()
    comment: str = ''
    time: object = None


def _name(value,label):
    if not isinstance(value,str) or not 1<=len(value)<=5 or any(not 33<=ord(c)<=126 for c in value):raise ValueError('GRO '+label+' requires an ASCII token of one to five characters')
    return value


def _names(rows,label,convert):
    result={}
    try:
        for key,value in (rows.items() if hasattr(rows,'items') else rows):
            key=_name(key,'atom name')
            if key in result:raise ValueError('repeated atom name')
            result[key]=convert(value)
    except (TypeError,ValueError) as exc:raise ValueError(label+' requires distinct atom-name/value rows: '+str(exc)) from exc
    return result


def _mass(value):
    _number(value,'GRO mapped mass',positive=True);return float(value)


def _scale(value,label):
    _number(value,'GRO '+label,positive=True);return Fraction(float(value))


def _finite(value,label):
    try:result=float(value)
    except OverflowError as exc:raise ValueError('GRO '+label+' exceeds finite range') from exc
    if not isfinite(result):raise ValueError('GRO '+label+' exceeds finite range')
    return result


def _time(title):
    matches=re.findall(r'(?<!\S)t\s*=\s*([^\s]+)',title)
    if len(matches)>1:raise ValueError('GRO title repeats its time')
    return _finite(matches[0],'time') if matches else None


def _box(values,scale,periodic):
    if len(values) not in (3,9):raise ValueError('GRO box requires three or nine finite components')
    values=tuple(_finite(Fraction(_finite(v,'box component'))*scale,'scaled box') for v in values)
    if not any(values):
        if any(periodic):raise ValueError('periodic GRO input requires a positive box')
        return None
    if len(values)==9 and any(values[i]!=0 for i in (3,4,6)):raise ValueError('GRO nonrestricted box vectors require an explicit coordinate conversion')
    return Cell(values[:3],(values[5],values[7],values[8]) if len(values)==9 else (0.,)*3,periodic)


def _records(stream,max_atoms,max_bytes):
    while True:
        title=stream.readline(min(1027,max_bytes+1))
        if not title:return
        if not title.endswith('\n'):raise ValueError('GRO title must be a complete line of at most 1024 characters')
        used=len(title)
        if used>max_bytes:raise ValueError('GRO frame exceeds max_bytes')
        title=title[:-2] if title.endswith('\r\n') else title[:-1]
        if len(title)>1024:raise ValueError('GRO title exceeds 1024 characters')
        if any(not 32<=ord(c)<=126 for c in title):raise ValueError('GRO title requires printable ASCII')
        def line():
            nonlocal used
            row=stream.readline(max_bytes-used+1)
            if not row:raise ValueError('GRO frame ends before its declared records')
            used+=len(row)
            if used>max_bytes:raise ValueError('GRO frame exceeds max_bytes')
            return row.rstrip('\r\n')
        count_line=line()
        if not re.fullmatch(r'\s*[0-9]+\s*',count_line):raise ValueError('GRO second line requires a positive atom count')
        count=int(count_line)
        if not 1<=count<=max_atoms:raise ValueError('GRO atom count exceeds max_atoms')
        records=[];width=None;with_velocity=None
        for _ in range(count):
            row=line();payload=row[20:];dots=[m.start() for m in re.finditer(r'\.',payload)]
            if width is None:
                if len(dots)<3 or dots[1]-dots[0]!=dots[2]-dots[1]:raise ValueError('GRO coordinates require consistent fixed decimal fields')
                width=dots[1]-dots[0]
                if not 6<=width<=17:raise ValueError('GRO coordinate precision must be one to twelve decimals')
            tail=payload[3*width:];velocity=bool(tail.strip())
            if with_velocity is None:with_velocity=velocity
            if velocity!=with_velocity:raise ValueError('GRO frame cannot mix present and missing velocities')
            expected=(6 if velocity else 3)*width
            if len(payload)<expected or payload[expected:].strip():raise ValueError('GRO row has incomplete or extra numeric fields')
            try:residue=int(row[:5]);serial=int(row[15:20])
            except ValueError as exc:raise ValueError('GRO residue and atom numbers require five-column integers') from exc
            if not 0<=residue<=99999 or not 0<=serial<=99999:raise ValueError('GRO residue and atom numbers must be between zero and 99999')
            residue_name=_name(row[5:10].strip(),'residue name');name=_name(row[10:15].strip(),'atom name');values=[]
            for index in range(6 if velocity else 3):
                field=payload[index*width:(index+1)*width];precision=width-5+(index>=3)
                if not re.fullmatch(r'\s*[+-]?[0-9]+\.[0-9]{'+str(precision)+r'}\s*',field):raise ValueError('GRO numeric field does not match its fixed decimal precision')
                values.append(_finite(field,'coordinate or velocity'))
            records.append((name,residue,residue_name,serial,tuple(values[:3]),tuple(values[3:]) if velocity else (0.,)*3))
        box=line().split();_box(box,Fraction(1),(False,)*3);_time(title)
        yield title,records,box


def _assemble(title,records,box,*,mass_by_name,type_by_name,length_scale,velocity_scale,periodic):
    masses=_names(mass_by_name,'mass_by_name',_mass);names=tuple(row[0] for row in records);types=_names(type_by_name,'type_by_name',particle_type) if type_by_name is not None else {name:i+1 for i,name in enumerate(sorted(set(names)))}
    if set(names)-masses.keys() or set(names)-types.keys():raise ValueError('GRO mass/type mappings must cover every selected atom name')
    length=_scale(length_scale,'length_scale');speed=_scale(velocity_scale,'velocity_scale');cell=_box(box,length,periodic);state=State(range(1,len(records)+1),tuple(masses[n] for n in names),tuple(tuple(_finite(Fraction(v)*length,'scaled coordinate') for v in row[4]) for row in records),tuple(tuple(_finite(Fraction(v)*speed,'scaled velocity') for v in row[5]) for row in records),cell,types=tuple(types[n] for n in names));topology=MappingProxyType(dict(Bonds=(),Angles=(),Dihedrals=(),Impropers=()));return GROData(state,topology,MappingProxyType({}),tuple(row[1] for row in records),(0.,)*3,'gro',names,tuple((row[1],row[2]) for row in records),tuple(row[3] for row in records),title,_time(title))


def iter_gro(path,*,mass_by_name,type_by_name=None,length_scale=1.,velocity_scale=1.,periodic=(False,False,False),max_atoms=1000000,max_bytes=134217728):
    """Yield GRO frames with explicit masses and native length/velocity scales."""
    limit=_positive_integer(max_atoms,'max_atoms');size=_positive_integer(max_bytes,'max_bytes');_scale(length_scale,'length_scale');_scale(velocity_scale,'velocity_scale');periodic=Cell((1.,)*3,periodic=periodic).periodic;masses=tuple(_names(mass_by_name,'mass_by_name',_mass).items());types=None if type_by_name is None else tuple(_names(type_by_name,'type_by_name',particle_type).items())
    with Path(path).open(encoding='ascii',newline='') as stream:
        for title,records,box in _records(stream,limit,size):yield _assemble(title,records,box,mass_by_name=masses,type_by_name=types,length_scale=length_scale,velocity_scale=velocity_scale,periodic=periodic)


def read_gro(path,*,mass_by_name,type_by_name=None,frame=0,length_scale=1.,velocity_scale=1.,periodic=(False,False,False),max_atoms=1000000,max_bytes=134217728):
    """Read a zero-based GRO frame; atom serial labels do not define owner IDs."""
    if type(frame) is not int or frame<0:raise ValueError('GRO frame requires a nonnegative integer')
    limit=_positive_integer(max_atoms,'max_atoms');size=_positive_integer(max_bytes,'max_bytes');_scale(length_scale,'length_scale');_scale(velocity_scale,'velocity_scale');periodic=Cell((1.,)*3,periodic=periodic).periodic
    with Path(path).open(encoding='ascii',newline='') as stream:
        for index,(title,records,box) in enumerate(_records(stream,limit,size)):
            if index==frame:return _assemble(title,records,box,mass_by_name=mass_by_name,type_by_name=type_by_name,length_scale=length_scale,velocity_scale=velocity_scale,periodic=periodic)
    raise ValueError('GRO file does not contain the selected frame')


def _field(value,width,precision,label,scale):
    _number(value,'GRO '+label);value=_finite(Fraction(float(value))/scale,label);text=format(value,str(width)+'.'+str(precision)+'f')
    if len(text)>width:raise ValueError('GRO '+label+' exceeds its fixed-width field')
    return text


class GROWriter:
    """Write independent GRO records with fixed owner order and optional velocities."""

    def __init__(self,path,*,type_names=(),residues=None,preserve_ids=False,velocities=True,precision=3,length_scale=1.,velocity_scale=1.,max_atoms=1000000,max_bytes=134217728):
        if type(preserve_ids) is not bool or type(velocities) is not bool:raise ValueError('GRO preserve_ids and velocities require booleans')
        if type(precision) is not int or not 1<=precision<=12:raise ValueError('GRO precision must be one to twelve decimals')
        names={}
        try:
            for label,name in (type_names.items() if hasattr(type_names,'items') else type_names):
                label=particle_type(label)
                if label in names:raise ValueError('repeated type')
                names[label]=_name(name,'atom name')
        except (TypeError,ValueError) as exc:raise ValueError('type_names requires distinct positive type/name rows') from exc
        self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_bytes=_positive_integer(max_bytes,'max_bytes');self.length_scale=_scale(length_scale,'length_scale');self.velocity_scale=_scale(velocity_scale,'velocity_scale');self.path=Path(path);self.type_names=names;self.preserve_ids=preserve_ids;self.velocities=velocities;self.precision=precision;self.residues=None if residues is None else tuple(islice(iter(residues),self.max_atoms+1));self._stream=None;self._closed=False;self._count=0;self._signature=None
        if self.residues is not None and len(self.residues)>self.max_atoms:raise ValueError('GRO residue metadata exceeds max_atoms')

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('GRO output requires at least one frame')

    def close(self):
        if self._stream is not None:self._stream.close()
        self._closed=True

    def write(self,frame,*,time=None,comment=None):
        if self._closed:raise ValueError('GRO writer is closed')
        imported=frame if isinstance(frame,LammpsData) else None
        if imported is not None:frame=imported.state
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('GRO atom count exceeds max_atoms')
        ids=tuple(getattr(frame,'ids',range(count)));raw_types=getattr(frame,'types',None);types=tuple(particle_type(v) for v in raw_types) if raw_types is not None else (1,)*count
        if len(ids)!=count or len(set(ids))!=count or any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(types)!=count:raise ValueError('GRO owner IDs/types must match coordinate rows')
        if self.type_names:
            if set(types)-self.type_names.keys():raise ValueError('GRO type_names must cover every exported type')
            names=tuple(self.type_names[v] for v in types)
        elif isinstance(imported,GROData):names=tuple(imported.names)
        else:names=tuple(str(v) for v in types)
        if len(names)!=count:raise ValueError('GRO type_names must cover every exported type')
        names=tuple(_name(v,'atom name') for v in names);residues=self.residues if self.residues is not None else imported.residues if isinstance(imported,GROData) else ((1,'UNK'),)*count
        if len(residues)!=count:raise ValueError('GRO residues require one number/name pair per owner')
        metadata=[]
        for row in residues:
            try:number,name=row
            except (TypeError,ValueError) as exc:raise ValueError('GRO residues require number/name pairs') from exc
            if isinstance(number,bool) or not isinstance(number,Integral) or not 0<=number<=99999:raise ValueError('GRO residue number must fit five nonnegative columns')
            metadata.append((int(number),_name(name,'residue name')))
        serials=ids if self.preserve_ids else imported.serials if isinstance(imported,GROData) else tuple((i+1)%100000 for i in range(count))
        if len(serials)!=count or any(isinstance(v,bool) or not isinstance(v,Integral) or not 0<=v<=99999 for v in serials):raise ValueError('GRO preserved serials must fit five nonnegative columns')
        signature=ids,types,names,tuple(metadata),tuple(serials)
        if self._signature is not None and signature!=self._signature:raise ValueError('GRO trajectory owner order, types and names must remain fixed')
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('GRO step must fit a nonnegative 64-bit integer')
        if time is not None:_number(time,'GRO time')
        if comment is None:
            comment=imported.comment if isinstance(imported,GROData) else 'MatterWeave step '+str(frame.step)
            if time is None and isinstance(imported,GROData):time=imported.time
            if time is not None:
                time=_finite(time,'time')
                if re.search(r'(?<!\S)t\s*=',comment):
                    if _time(comment)!=time:raise ValueError('GRO explicit time conflicts with the imported title')
                else:comment+=' t= '+format(time,'.17g')
        elif time is not None:raise ValueError('choose a GRO custom comment or explicit time')
        if not isinstance(comment,str) or len(comment)>1024 or any(not 32<=ord(c)<=126 for c in comment):raise ValueError('GRO comment requires one printable ASCII line of at most 1024 characters')
        _time(comment);lines=[comment,str(count)];width=self.precision+5
        if len(frame.velocities)!=count:raise ValueError('GRO velocities must match coordinate rows')
        for i,(number,residue) in enumerate(metadata):
            if len(frame.positions[i])!=3 or len(frame.velocities[i])!=3:raise ValueError('GRO coordinates and velocities require three components')
            line=format(number,'5d')+format(residue,'<5')+format(names[i],'>5')+format(serials[i],'5d')+''.join(_field(v,width,self.precision,'coordinate',self.length_scale) for v in frame.positions[i])
            if self.velocities:line+=''.join(_field(v,width,self.precision+1,'velocity',self.velocity_scale) for v in frame.velocities[i])
            lines.append(line)
        cell=getattr(frame,'cell',None)
        if cell is None:
            settings=getattr(frame,'settings',None);cell=getattr(settings,'cell',None)
            if cell is None and settings is not None and settings.box is not None:cell=Cell(settings.box)
        if cell is not None and not isinstance(cell,Cell):raise ValueError('GRO cell requires a Cell')
        values=cell.lengths+((0.,0.,cell.tilts[0],0.,cell.tilts[1],cell.tilts[2]) if any(cell.tilts) else ()) if cell is not None else (0.,)*3;scaled=tuple(_finite(Fraction(float(v))/self.length_scale,'box') for v in values);
        if cell is not None and min(scaled[:3])<=0:raise ValueError('GRO scaled cell lengths must remain positive')
        _box(tuple(map(str,scaled)),Fraction(1),(False,)*3);lines.append(' '.join(format(v,'.17g') for v in scaled));payload='\n'.join(lines)+'\n'
        if len(payload)>self.max_bytes:raise ValueError('GRO frame exceeds max_bytes')
        if self._stream is None:self._stream=self.path.open('x',encoding='ascii',newline='\n')
        self._stream.write(payload);self._stream.flush();self._signature=signature;self._count+=1


def write_gro(path,frames,**options):
    with GROWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
