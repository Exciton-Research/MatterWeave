"""Declared-column extended XYZ input, including source LAMMPS extxyz output."""

from dataclasses import dataclass,field
from math import isfinite
from pathlib import Path
import re
import shlex
from types import MappingProxyType

from .cell_basis import canonical_cell,rotate
from .coordinate_files import CoordinateData,_element,_mapping,_mass
from .core import Cell,State,particle_type


_IDENTITY = ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
_REAL = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?')
_INTEGER = re.compile(r'[+-]?[0-9]+')


@dataclass(frozen=True)
class ExtendedXYZData(CoordinateData):
    """Imported state and immutable, file-basis metadata/property columns.

    Header values are strings with enclosing quotes removed. Per-atom values
    retain their declared S/I/R/L types and are sorted with the State IDs.
    Stored forces and energies are reference data, not simulation forces.
    A marked native extension restores physical particle and charge velocities.
    """

    attributes: object = field(default_factory=lambda:MappingProxyType({}))
    property_schema: tuple = ()
    properties: object = field(default_factory=lambda:MappingProxyType({}))

    def run_fields(self):
        result=super().run_fields()
        if self.state.charge_velocities is not None:result['charge_velocities']=list(self.state.charge_velocities)
        return result


def _quoted(text,start):
    quote = text[start]
    result = []
    i = start+1
    while i < len(text):
        char = text[i]
        if char == quote:
            return ''.join(result),i+1
        if char == '\\':
            i += 1
            if i == len(text):
                break
            char = {'n':'\n','r':'\r','t':'\t'}.get(text[i],text[i])
        result.append(char)
        i += 1
    raise ValueError('extended XYZ header has an unclosed quoted value')


def _header(text):
    attributes = {}
    i = 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i == len(text):
            break
        if text[i] in '\"\'':
            key,i = _quoted(text,i)
        else:
            start = i
            while i < len(text) and not text[i].isspace() and text[i] != '=':
                i += 1
            key = text[start:i]
        while i < len(text) and text[i].isspace():
            i += 1
        if not key or i == len(text) or text[i] != '=':
            raise ValueError('extended XYZ header requires key=value attributes')
        i += 1
        while i < len(text) and text[i].isspace():
            i += 1
        if i == len(text):
            raise ValueError('extended XYZ header attribute is missing its value')
        if text[i] in '\"\'':
            value,i = _quoted(text,i)
        elif text[i] in '[{':
            start,stack = i,[]
            while i < len(text):
                char = text[i]
                if char in '\"\'':
                    _,i = _quoted(text,i)
                    continue
                if char in '[{':
                    stack.append(']' if char == '[' else '}')
                elif char in ']}':
                    if not stack or stack.pop() != char:
                        raise ValueError('extended XYZ header array has mismatched brackets')
                    if not stack:
                        i += 1
                        break
                i += 1
            if stack:
                raise ValueError('extended XYZ header array is unclosed')
            value = text[start:i]
        else:
            start = i
            while i < len(text) and not text[i].isspace():
                i += 1
            value = text[start:i]
        if i < len(text) and not text[i].isspace():
            raise ValueError('extended XYZ attributes must be separated by whitespace')
        if key in attributes:
            raise ValueError('extended XYZ repeats a header attribute: '+key)
        attributes[key] = value
    return attributes


def _value(value,kind):
    if kind == 'S':
        return value
    if kind == 'I' and _INTEGER.fullmatch(value):
        return int(value)
    if kind == 'R' and _REAL.fullmatch(value):
        result = float(value.replace('D','e').replace('d','e'))
        if isfinite(result):
            return result
    if kind == 'L':
        if value.lower() in ('t','true','1'):
            return True
        if value.lower() in ('f','false','0'):
            return False
    raise ValueError('extended XYZ property requires a finite '+kind+' value: '+value)


def _array(value):
    return shlex.split(re.sub(r'[\[\]{},]',' ',value))


def _schema(attributes):
    if 'Properties' not in attributes:
        raise ValueError('extended XYZ requires a Properties declaration; use read_xyz for plain XYZ')
    parts = attributes['Properties'].split(':')
    if len(parts)%3:
        raise ValueError('extended XYZ Properties requires name:type:width triplets')
    result,seen = [],set()
    for name,kind,width in zip(parts[::3],parts[1::3],parts[2::3]):
        if not name or name in seen or kind not in ('S','I','R','L') or not re.fullmatch('[0-9]+',width) or int(width) < 1:
            raise ValueError('extended XYZ Properties requires distinct names, S/I/R/L types and positive widths')
        result.append((name,kind,int(width)))
        seen.add(name)
    declared = {name:(kind,width) for name,kind,width in result}
    required = dict(species=('S',1),pos=('R',3),vel=('R',3),momenta=('R',3),mass=('R',1),
                    charge=('R',1),id=('I',1),type=('I',1))
    for name in ('species','pos'):
        if name not in declared:
            raise ValueError('extended XYZ requires species:S:1 and pos:R:3')
    for name,shape in required.items():
        if name in declared and declared[name] != shape:
            raise ValueError('extended XYZ '+name+' has an unsupported declared type or width')
    if 'vel' in declared and 'momenta' in declared:
        raise ValueError('extended XYZ must choose vel or momenta')
    return tuple(result)


def _assemble(attributes,schema,columns,comment,mass_by_element,type_by_element,cell):
    rotation = _IDENTITY
    lattice = attributes.get('Lattice')
    periodic = (lattice is not None,)*3 if cell is None else cell.periodic
    if 'pbc' in attributes:
        flags = _array(attributes['pbc'])
        if len(flags) != 3:
            raise ValueError('extended XYZ pbc requires three logical values')
        periodic = tuple(_value(value,'L') for value in flags)
    if lattice is not None:
        values = tuple(_value(value,'R') for value in _array(lattice))
        if len(values) == 3:
            values = (values[0],0.,0.,0.,values[1],0.,0.,0.,values[2])
        if len(values) != 9:
            raise ValueError('extended XYZ Lattice requires three diagonal or nine Cartesian values')
        parsed,rotation = canonical_cell(tuple(values[i:i+3] for i in (0,3,6)),periodic)
        if cell is None:
            cell = parsed
    elif cell is None and any(periodic):
        raise ValueError('periodic extended XYZ input requires a Lattice or explicit Cell')
    masses = _mapping(mass_by_element,'mass_by_element',_mass)
    symbols = tuple(_element(value) for value in columns['species'])
    if type_by_element is None:
        types = {symbol:i+1 for i,symbol in enumerate(sorted(set(symbols)))}
        particle_types = columns.get('type',tuple(types[symbol] for symbol in symbols))
    else:
        types = _mapping(type_by_element,'type_by_element',particle_type)
        if len(set(types.values())) != len(types) or set(symbols)-types.keys():
            raise ValueError('type_by_element requires distinct types for every selected element')
        particle_types = tuple(types[symbol] for symbol in symbols)
    particle_types = tuple(particle_type(value) for value in particle_types)
    particle_masses = []
    file_masses = columns.get('mass',(None,)*len(symbols))
    for i,symbol in enumerate(symbols):
        value = masses.get(symbol,file_masses[i])
        if value is None:
            raise ValueError('extended XYZ requires mass:R:1 or mass_by_element for '+symbol)
        particle_masses.append(_mass(value))
    ids = columns.get('id',tuple(range(1,len(symbols)+1)))
    if min(ids) < 1 or len(set(ids)) != len(ids):
        raise ValueError('extended XYZ IDs must be distinct positive integers')
    order = sorted(range(len(ids)),key=lambda i:ids[i])
    velocities = columns.get('vel',((0.,0.,0.),)*len(ids))
    if 'momenta' in columns:
        velocities = tuple(tuple(x/m for x in row) for row,m in zip(columns['momenta'],particle_masses))
    step = 0
    if 'Timestep' in attributes:
        step = _value(attributes['Timestep'],'I')
        if step < 0:
            raise ValueError('extended XYZ Timestep must be nonnegative')
    charges = columns.get('charge',(0.,)*len(ids))
    physical={}
    version=attributes.get('Matterweave_state')
    if version is not None and version!='1':raise ValueError('unsupported native extended XYZ state version')
    if version=='1':
        physical['removed_dof']=_value(attributes.get('Matterweave_removed_dof','0'),'I')
        declared={name:(kind,width) for name,kind,width in schema}
        expected={'radius':('R',1),'omega':('R',3),'semiaxes':('R',3),'quat':('R',4),'angmom':('R',3),'charge_velocity':('R',1)}
        for name,shape in expected.items():
            if name in declared and declared[name]!=shape:raise ValueError('native extended XYZ '+name+' has an unsupported declared type or width')
        for group in (('radius','omega'),('semiaxes','quat','angmom')):
            if any(name in columns for name in group) and not all(name in columns for name in group):raise ValueError('native extended XYZ requires complete '+','.join(group)+' fields')
        if 'radius' in columns:
            physical.update(radii=tuple(columns['radius'][i] for i in order),angular_velocities=tuple(rotate(rotation,columns['omega'][i]) for i in order))
        if 'semiaxes' in columns:
            from .cell_basis import rotation_quaternion
            from .rotation import multiply
            quaternions=columns['quat'] if rotation==_IDENTITY else tuple(multiply(rotation_quaternion(rotation),q) for q in columns['quat'])
            physical.update(semiaxes=tuple(columns['semiaxes'][i] for i in order),quaternions=tuple(quaternions[i] for i in order),angular_momenta=tuple(rotate(rotation,columns['angmom'][i]) for i in order))
        if 'charge_velocity' in columns:physical['charge_velocities']=tuple(columns['charge_velocity'][i] for i in order)
    state = State(tuple(ids[i] for i in order),tuple(particle_masses[i] for i in order),
        tuple(rotate(rotation,columns['pos'][i]) for i in order),
        tuple(rotate(rotation,velocities[i]) for i in order),cell,step=step,
        types=tuple(particle_types[i] for i in order),
        charges=tuple(charges[i] for i in order),**physical)
    result = ExtendedXYZData(state=state,topology=MappingProxyType(dict(Bonds=(),Angles=(),Dihedrals=(),Impropers=())),
        coefficients=MappingProxyType({}),molecule_ids=(0,)*len(ids),origin=(0.,0.,0.),atom_style='extxyz',
        elements=tuple(symbols[i] for i in order),comment=comment,attributes=MappingProxyType(attributes),
        property_schema=schema,properties=MappingProxyType({k:tuple(v[i] for i in order) for k,v in columns.items()}))
    object.__setattr__(result,'source_to_native',rotation)
    return result


def iter_extxyz(path,*,mass_by_element=(),type_by_element=None,cell=None):
    """Yield all declared-column frames with finite numbers and explicit masses.

    Lattice vectors, positions and velocities are rotated into native axes.
    An explicit Cell overrides file geometry and boundaries; the file-basis
    rotation still applies. No origin, image flags or bonds are inferred.
    """
    if cell is not None and not isinstance(cell,Cell):
        raise ValueError('extended XYZ cell must be a Cell')
    # Element mappings can be generators; reuse them across streamed frames.
    mass_by_element = tuple(_mapping(mass_by_element,'mass_by_element',_mass).items())
    if type_by_element is not None:
        type_by_element = tuple(_mapping(type_by_element,'type_by_element',particle_type).items())
    with Path(path).open(encoding='ascii') as stream:
        while True:
            first = next((line for line in stream if line.strip()),None)
            if first is None:
                return
            if not re.fullmatch(r'\s*[0-9]+\s*',first) or int(first) < 1:
                raise ValueError('extended XYZ requires a positive atom count')
            comment = next(stream,None)
            if comment is None:
                raise ValueError('extended XYZ frame is missing its header')
            comment = comment.rstrip('\r\n')
            attributes = _header(comment)
            schema = _schema(attributes)
            columns = {name:[] for name,_,_ in schema}
            count = sum(width for _,_,width in schema)
            for _ in range(int(first)):
                line = next(stream,None)
                if line is None:
                    raise ValueError('extended XYZ frame ends before its declared atom count')
                words = shlex.split(line)
                if len(words) != count:
                    raise ValueError('extended XYZ row width differs from Properties')
                offset = 0
                for name,kind,width in schema:
                    values = tuple(_value(value,kind) for value in words[offset:offset+width])
                    columns[name].append(values[0] if width == 1 else values)
                    offset += width
            yield _assemble(attributes,schema,columns,comment,mass_by_element,type_by_element,cell)


def read_extxyz(path,*,frame=0,**options):
    """Read a zero-based extended XYZ frame; plain XYZ uses read_xyz."""
    if type(frame) is not int or frame < 0:
        raise ValueError('extended XYZ frame must be a nonnegative integer')
    for index,value in enumerate(iter_extxyz(path,**options)):
        if index == frame:
            return value
    raise ValueError('extended XYZ file does not contain the selected frame')
