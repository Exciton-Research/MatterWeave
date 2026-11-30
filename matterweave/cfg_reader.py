"""Bounded extended CFG input with explicit periodicity and source display recovery."""

from dataclasses import dataclass,field
from math import isfinite
from pathlib import Path
import re
from types import MappingProxyType

from .coordinate_files import CoordinateData,_element,_mapping
from .core import Cell,State,particle_type
from .interactions import _number
from .structure import _positive_integer


@dataclass(frozen=True)
class CFGData(CoordinateData):
    """Physical imported state plus immutable numeric auxiliary reference data.

    Forces, torques and unknown columns are reference data. They do not
    replace forces evaluated by the chosen simulation potential.
    """
    properties: object = field(default_factory=lambda:MappingProxyType({}))
    basic_length: float = 1.
    source_unwrapped: bool = False

    def run_fields(self):
        result=super().run_fields()
        if self.state.charge_velocities is not None:result['charge_velocities']=list(self.state.charge_velocities)
        return result


def _real(text):
    try:value=float(text)
    except (ValueError,TypeError,OverflowError) as exc:raise ValueError('CFG requires finite numeric values') from exc
    if not isfinite(value):raise ValueError('CFG requires finite numeric values')
    return value


def _integer(text,label):
    if not re.fullmatch(r'\+?[0-9]+',text) or not 1<=int(text)<=9223372036854775807:raise ValueError('CFG '+label+' requires positive 64-bit integers')
    return int(text)


def read_cfg(path,*,periodic=(False,False,False),unwrap=False,type_by_element=None,
             length_scale=1.,max_atoms=1000000,max_values=10000000,max_columns=1024,max_bytes=134217728):
    """Read one source-compatible extended CFG snapshot with numeric auxiliaries.

    The basic length A scales cell geometry, except unwrap=True explicitly
    reverses the source A=10 display expansion. No periodicity, force field,
    topology or chemical mass is inferred. Nonrestricted cells and CFG
    deformation/strain headers require conversion before import.
    """
    if type(unwrap) is not bool:raise ValueError('CFG unwrap must be true or false')
    _number(length_scale,'CFG length_scale',positive=True);periodic=Cell((1.,)*3,periodic=periodic).periodic;max_atoms=_positive_integer(max_atoms,'max_atoms');max_values=_positive_integer(max_values,'max_values');max_columns=_positive_integer(max_columns,'max_columns');max_bytes=_positive_integer(max_bytes,'max_bytes')
    with Path(path).open('rb') as stream:raw=stream.read(max_bytes+1)
    if len(raw)>max_bytes:raise ValueError('CFG input exceeds max_bytes')
    try:text=raw.decode('ascii')
    except UnicodeDecodeError as exc:raise ValueError('CFG input must be ASCII') from exc
    if any(ord(c)<32 and c not in '\n\r\t' for c in text):raise ValueError('CFG input contains unsupported control characters')
    lines=[line.split('#',1)[0].strip() for line in text.splitlines()];lines=[line for line in lines if line];index=0
    def take():
        nonlocal index
        if index==len(lines):raise ValueError('CFG input ends before its declared snapshot')
        line=lines[index];index+=1;return line
    first=re.fullmatch(r'Number\s+of\s+particles\s*=\s*([0-9]+)',take())
    if first is None:raise ValueError('CFG requires its particle-count header')
    count=int(first[1])
    if not 1<=count<=max_atoms:raise ValueError('CFG owner count exceeds max_atoms')
    scale_match=re.fullmatch(r'A\s*=\s*(\S+)(?:\s+.*)?',take())
    if scale_match is None:raise ValueError('CFG requires its basic-length header')
    scale=_real(scale_match[1]);_number(scale,'CFG basic length',positive=True)
    if unwrap and scale!=10.:raise ValueError('CFG source unwrapped recovery requires A=10')
    matrix={}
    for _ in range(9):
        match=re.fullmatch(r'H0\(([123]),\s*([123])\)\s*=\s*(\S+)(?:\s+A)?',take())
        if match is None:raise ValueError('CFG requires all nine H0 cell components without strain or transform headers')
        key=int(match[1])-1,int(match[2])-1
        if key in matrix:raise ValueError('CFG repeats an H0 cell component')
        matrix[key]=_real(match[3])
    if any(matrix[i,j]!=0. for i,j in ((0,1),(0,2),(1,2))):raise ValueError('CFG requires restricted lower-triangular cell vectors')
    factor=length_scale*(1. if unwrap else scale);lengths=tuple(factor*matrix[i,i] for i in range(3));tilts=tuple(factor*matrix[key] for key in ((1,0),(2,0),(2,1)));cell=Cell(lengths,tilts,periodic)
    if take()!='.NO_VELOCITY.':raise ValueError('CFG input requires .NO_VELOCITY. and named auxiliary velocity columns')
    width_match=re.fullmatch(r'entry_count\s*=\s*([0-9]+)',take())
    if width_match is None:raise ValueError('CFG requires its entry_count header')
    width=int(width_match[1])
    if not 3<=width<=max_columns or count*width>max_values:raise ValueError('CFG coordinate/auxiliary count exceeds max_values')
    names=[]
    for k in range(width-3):
        match=re.fullmatch(r'auxiliary\[([0-9]+)\]\s*=\s*(\S+)',take())
        if match is None or int(match[1])!=k or len(match[2])>128 or match[2] in names:raise ValueError('CFG requires distinct sequential auxiliary names')
        names.append(match[2])
    records=[];mass=None;element=None
    while len(records)<count:
        words=take().split()
        if len(words)==1:
            mass=_real(words[0]);_number(mass,'CFG owner mass',positive=True);element=_element(take());words=take().split()
        if mass is None or len(words)!=width:raise ValueError('CFG owners require mass/element blocks and complete numeric coordinate rows')
        coordinates=tuple(_real(v) for v in words[:3]);coordinates=tuple(10*v-4.5 for v in coordinates) if unwrap else coordinates;position=cell.cartesian(coordinates)
        properties=tuple(_integer(value,name) if name in ('id','type') else _real(value) for name,value in zip(names,words[3:]));records.append((mass,element,position,properties))
    if index!=len(lines):raise ValueError('CFG contains data beyond its declared owner count')
    properties={name:tuple(row[3][i] for row in records) for i,name in enumerate(names)};ids=properties.get('id',tuple(range(1,count+1)))
    if len(set(ids))!=count:raise ValueError('CFG owner IDs must be distinct')
    elements=tuple(row[1] for row in records)
    if type_by_element is not None:
        if 'type' in properties:raise ValueError('choose CFG embedded types or explicit type_by_element')
        mapping=_mapping(type_by_element.items() if hasattr(type_by_element,'items') else type_by_element,'type_by_element',particle_type)
        if len(set(mapping.values()))!=len(mapping) or set(elements)-mapping.keys():raise ValueError('CFG type_by_element requires distinct types covering all elements')
        types=tuple(mapping[e] for e in elements)
    elif 'type' in properties:types=tuple(particle_type(v) for v in properties['type'])
    else:
        mapping={e:i+1 for i,e in enumerate(sorted(set(elements)))};types=tuple(mapping[e] for e in elements)
    def vector(names,default=None,scale=1.):
        present=[name in properties for name in names]
        if any(present) and not all(present):raise ValueError('CFG physical vector requires every component: '+','.join(names))
        return tuple(tuple(scale*properties[name][i] for name in names) for i in range(count)) if all(present) else default
    velocities=vector(('vx','vy','vz'),((0.,)*3,)*count);radii=properties.get('radius');spin=vector(('omegax','omegay','omegaz'));axes=vector(('shapex','shapey','shapez'),scale=length_scale/2);quaternions=vector(('quatw','quati','quatj','quatk'));momenta=vector(('angmomx','angmomy','angmomz'))
    if (axes is None)!=(quaternions is None) or momenta is not None and axes is None:raise ValueError('CFG body import requires complete shape and quaternion fields')
    if spin is not None and radii is None:raise ValueError('CFG spin import requires owner radii')
    if radii is not None:radii=tuple(length_scale*v for v in radii)
    order=sorted(range(count),key=lambda i:ids[i])
    def ordered(values):return None if values is None else tuple(values[i] for i in order)
    state=State(ordered(ids),tuple(records[i][0] for i in order),tuple(records[i][2] for i in order),ordered(velocities),cell,types=ordered(types),charges=ordered(properties.get('q',(0.,)*count)),radii=ordered(radii),angular_velocities=ordered(spin),semiaxes=ordered(axes),quaternions=ordered(quaternions),angular_momenta=ordered(momenta),charge_velocities=ordered(properties.get('qvelocity')))
    topology=MappingProxyType(dict(Bonds=(),Angles=(),Dihedrals=(),Impropers=()));return CFGData(state,topology,MappingProxyType({}),(0,)*count,(0.,)*3,'cfg',tuple(elements[i] for i in order),'',(),MappingProxyType({name:ordered(values) for name,values in properties.items()}),scale,unwrap)
