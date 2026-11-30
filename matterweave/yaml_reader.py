"""Bounded source-schema YAML trajectories without a general YAML loader."""

from dataclasses import dataclass,field,replace
from io import StringIO
import json
from numbers import Integral,Real
from pathlib import Path
import re
from types import MappingProxyType

from .datafile import LammpsData
from .dumpfile import _iter_lammps_dump_stream
from .interactions import _number
from .structure import _positive_integer


PHYSICAL=frozenset(('id','type','mass','x','y','z','xu','yu','zu','xs','ys','zs','xsu','ysu','zsu','ix','iy','iz','vx','vy','vz','q','radius','diameter','omegax','omegay','omegaz','shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz','mol'))
NUMBER=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


@dataclass(frozen=True)
class YAMLData(LammpsData):
    """Imported physical state with immutable sorted reference columns/metadata."""
    attributes: object = field(default_factory=lambda:MappingProxyType({}))
    properties: object = field(default_factory=lambda:MappingProxyType({}))
    thermo: object = field(default_factory=lambda:MappingProxyType({}))

    def run_fields(self):
        result=super().run_fields()
        if self.state.charge_velocities is not None:result['charge_velocities']=list(self.state.charge_velocities)
        return result


def _flow(text,max_columns):
    text=text.strip()
    if not text.startswith('[') or not text.endswith(']'):raise ValueError('source YAML requires flat flow lists')
    result=[];i=1;end=len(text)-1
    while i<end:
        while i<end and text[i].isspace():i+=1
        if i==end:break
        if len(result)>=max_columns:raise ValueError('YAML flow list exceeds max_columns')
        if text[i]=='"':
            try:value,used=json.JSONDecoder().raw_decode(text[i:])
            except ValueError as exc:raise ValueError('YAML has an invalid quoted value') from exc
            if not isinstance(value,str):raise ValueError('YAML quoted value must be text')
            i+=used
        elif text[i]=="'":
            i+=1;characters=[]
            while i<end:
                if text[i]=="'":
                    if i+1<end and text[i+1]=="'":characters.append("'");i+=2;continue
                    i+=1;break
                characters.append(text[i]);i+=1
            else:raise ValueError('YAML quoted value is not closed')
            value=''.join(characters)
        else:
            start=i
            while i<end and text[i]!=',':i+=1
            token=text[start:i].strip()
            if not token or any(c in token for c in '[]{}&*!|>\"\'') or any(c.isspace() for c in token):raise ValueError('source YAML contains an unsupported value')
            value=(int(token) if re.fullmatch(r'[+-]?[0-9]+',token) else float(token)) if NUMBER.fullmatch(token) else token
        result.append(value)
        while i<end and text[i].isspace():i+=1
        if i<end:
            if text[i]!=',':raise ValueError('YAML flow values require comma separators')
            i+=1
    return result


def _pairs(rows):
    result={}
    for key,value in rows:
        if key in result:raise ValueError('YAML repeats a mapping key')
        result[key]=value
    return result


def _parse(text,max_atoms,max_columns):
    if text.lstrip().startswith('{'):
        try:return json.loads(text,object_pairs_hook=_pairs)
        except (ValueError,RecursionError) as exc:raise ValueError('invalid JSON-flow YAML document: '+str(exc)) from exc
    document={};section=None
    for raw in text.splitlines():
        line=raw.strip()
        if not line or line.startswith('#'):continue
        if line.startswith('- keywords:') or line.startswith('- data:'):
            if section!='thermo':raise ValueError('YAML thermo entries require their section header')
            key,value=line[2:].split(':',1);document[section].append({key:_flow(value,max_columns)});continue
        if line.startswith('- ['):
            if section not in ('box','data'):raise ValueError('YAML row requires its box or data section')
            if len(document[section])>=(4 if section=='box' else max_atoms):raise ValueError('YAML section row count exceeds its bound')
            document[section].append(_flow(line[2:],max(3,max_columns) if section=='box' else max_columns));continue
        if raw[:1].isspace() or ':' not in line:raise ValueError('source YAML contains unsupported indentation or records')
        key,value=line.split(':',1);value=value.strip()
        if key in document:raise ValueError('YAML repeats a mapping key')
        if not value:
            if key not in ('thermo','box','data'):raise ValueError('source YAML contains an unsupported block')
            document[key]=[];section=key
        elif key in ('keywords','boundary'):document[key]=_flow(value,max(6,max_columns) if key=='boundary' else max_columns)
        elif key in ('timestep','natoms'):
            if not re.fullmatch(r'[0-9]+',value):raise ValueError('YAML counts/steps require nonnegative integers')
            document[key]=int(value)
        elif key=='time':document[key]=float(value)
        elif key in ('creator','units'):
            if any(c in value for c in '[]{}&*!|>'):raise ValueError('YAML metadata requires plain source text')
            document[key]=value
        else:raise ValueError('source YAML contains unsupported keys')
    return document


def _documents(path,max_bytes):
    with Path(path).open('rb') as stream:
        active=False;parts=[];size=0
        while True:
            raw=stream.readline(max_bytes+1)
            if not raw:
                if active:raise ValueError('YAML document is missing its closing marker')
                return
            if len(raw)>max_bytes:raise ValueError('YAML document exceeds max_bytes')
            try:line=raw.decode('ascii')
            except UnicodeDecodeError as exc:raise ValueError('YAML input must be ASCII') from exc
            if any(ord(c)<32 and c not in '\n\r\t' for c in line):raise ValueError('YAML input contains unsupported control characters')
            marker=line.strip()
            if marker=='---':
                if active:raise ValueError('YAML document is missing its closing marker')
                active=True;parts=[];size=0
            elif marker=='...':
                if not active:raise ValueError('YAML closing marker has no document')
                yield ''.join(parts);active=False
            elif active:
                size+=len(raw)
                if size>max_bytes:raise ValueError('YAML document exceeds max_bytes')
                parts.append(line)
            elif marker and not marker.startswith('#'):raise ValueError('YAML documents require explicit opening and closing markers')


def _convert(document,mass_by_type,max_atoms,max_values,max_columns):
    allowed={'creator','timestep','natoms','boundary','box','keywords','data','units','time','thermo'}
    if not isinstance(document,dict) or document.keys()-allowed or not {'timestep','natoms','boundary','box','keywords','data'}<=document.keys():raise ValueError('YAML requires the source trajectory mapping schema')
    count=document['natoms'];step=document['timestep'];columns=document['keywords'];rows=document['data'];boundary=document['boundary'];bounds=document['box']
    if type(count) is not int or not 1<=count<=max_atoms or type(step) is not int or not 0<=step<=9223372036854775807:raise ValueError('YAML atom count/step is outside its bound')
    if not isinstance(columns,list) or not 1<=len(columns)<=max_columns or any(not isinstance(v,str) or not v or len(v)>128 or any(not 33<=ord(c)<=126 for c in v) for v in columns) or len(set(columns))!=len(columns) or 'id' not in columns:raise ValueError('YAML requires distinct bounded keyword names including id')
    if count*len(columns)>max_values:raise ValueError('YAML values exceed max_values')
    if not isinstance(rows,list) or len(rows)!=count or any(not isinstance(row,list) or len(row)!=len(columns) for row in rows):raise ValueError('YAML rows must match natoms and keyword width')
    if not isinstance(boundary,list) or len(boundary)!=6 or any(v not in ('p','f','s','m') for v in boundary):raise ValueError('YAML boundary requires six source face flags')
    if not isinstance(bounds,list) or len(bounds) not in (3,4) or any(not isinstance(row,list) or len(row)!=(3 if i==3 else 2) for i,row in enumerate(bounds)):raise ValueError('YAML box requires three bound pairs and optional three tilt factors')
    for row in bounds:
        for value in row:_number(value,'YAML box bound')
    for row in rows:
        for name,value in zip(columns,row):
            if isinstance(value,Real):_number(value,'YAML property')
            elif not isinstance(value,str) or len(value)>1024 or any(not 32<=ord(c)<=126 for c in value):raise ValueError('YAML properties require bounded strings or finite numbers')
            if name in ('id','type') and (isinstance(value,bool) or not isinstance(value,Integral) or not 1<=value<=9223372036854775807):raise ValueError('YAML IDs/types require positive 64-bit integers')
    indices=[i for i,name in enumerate(columns) if name in PHYSICAL];flags=[''.join(boundary[2*i:2*i+2]) for i in range(3)];lines=['ITEM: TIMESTEP',str(step),'ITEM: NUMBER OF ATOMS',str(count),'ITEM: BOX BOUNDS '+('xy xz yz ' if len(bounds)==4 else '')+' '.join(flags)]
    for i,row in enumerate(bounds[:3]):lines.append(' '.join(map(str,row+([bounds[3][i]] if len(bounds)==4 else []))))
    lines+=['ITEM: ATOMS '+' '.join(columns[i] for i in indices)];lines+=[' '.join(str(row[i]) for i in indices) for row in rows];imported=next(_iter_lammps_dump_stream(StringIO('\n'.join(lines)+'\n'),mass_by_type=mass_by_type));ids=[row[columns.index('id')] for row in rows];lookup={pid:i for i,pid in enumerate(ids)};order=[lookup[pid] for pid in imported.state.ids];properties=MappingProxyType({name:tuple(rows[i][k] for i in order) for k,name in enumerate(columns)});state=imported.state
    if 'qvelocity' in properties:state=replace(state,charge_velocities=properties['qvelocity'])
    attributes={name:document[name] for name in ('creator','units','time') if name in document}
    for name,value in attributes.items():
        if name=='time':_number(value,'YAML time')
        elif not isinstance(value,str) or not 1<=len(value)<=128 or any(not 32<=ord(c)<=126 for c in value):raise ValueError('YAML metadata requires bounded ASCII text')
    thermo={}
    if 'thermo' in document:
        entries=document['thermo']
        if not isinstance(entries,list) or len(entries)!=2 or not isinstance(entries[0],dict) or set(entries[0])!={'keywords'} or not isinstance(entries[1],dict) or set(entries[1])!={'data'}:raise ValueError('YAML thermo requires keyword and data mappings')
        names=entries[0]['keywords'];values=entries[1]['data']
        if not isinstance(names,list) or not isinstance(values,list) or not 1<=len(names)<=max_columns or len(values)!=len(names) or any(not isinstance(v,str) or not 1<=len(v)<=128 or any(not 32<=ord(c)<=126 for c in v) for v in names) or len(set(names))!=len(names):raise ValueError('YAML thermo requires distinct bounded names and matching values')
        for value in values:_number(value,'YAML thermo value')
        thermo=dict(zip(names,values))
    return YAMLData(state,imported.topology,imported.coefficients,imported.molecule_ids,imported.origin,'yaml',MappingProxyType(attributes),properties,MappingProxyType(thermo))


def iter_yaml(path,*,mass_by_type=(),max_atoms=1000000,max_values=10000000,max_columns=1024,max_bytes=134217728):
    """Yield source/native schema documents with numeric physical columns.

    This bounded grammar supports source block/flow and native JSON flow;
    arbitrary YAML tags, aliases, anchors and mappings are not interpreted.
    """
    bounds=[_positive_integer(value,name) for value,name in ((max_atoms,'max_atoms'),(max_values,'max_values'),(max_columns,'max_columns'),(max_bytes,'max_bytes'))];max_atoms,max_values,max_columns,max_bytes=bounds
    from .dumpfile import _dump_options
    masses=_dump_options(mass_by_type,'restricted')
    for text in _documents(path,max_bytes):yield _convert(_parse(text,max_atoms,max_columns),masses,max_atoms,max_values,max_columns)


def read_yaml(path,*,frame=0,**options):
    """Read one zero-based YAML document; no thermostat/force cache is inferred."""
    if type(frame) is not int or frame<0:raise ValueError('YAML frame must be a nonnegative integer')
    frames=iter_yaml(path,**options)
    try:
        for i,data in enumerate(frames):
            if i==frame:return data
    finally:frames.close()
    raise ValueError('YAML does not contain the selected frame')
