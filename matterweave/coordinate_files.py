"""Strict coordinate-only XYZ and PDB input with explicit masses and types."""

from dataclasses import dataclass
from math import cos,isfinite,pi,sin,sqrt
from pathlib import Path
import re
from types import MappingProxyType

from .core import Cell,State,particle_type
from .datafile import LammpsData
from .interactions import _number


def _element(value):
    if not isinstance(value,str) or not re.fullmatch('[A-Za-z]{1,2}',value.strip()):
        raise ValueError('coordinate element symbols require one or two letters')
    return value.strip().capitalize()


def _mapping(rows,label,convert):
    result = {}
    try:
        for symbol,value in rows:
            symbol = _element(symbol)
            if symbol in result:
                raise ValueError(label+' repeats an element')
            result[symbol] = convert(value)
    except (TypeError,ValueError) as exc:
        raise ValueError(label+' requires distinct element and value rows: '+str(exc)) from exc
    return result


def _mass(value):
    _number(value,'element mass',positive=True)
    return float(value)


@dataclass(frozen=True)
class CoordinateData(LammpsData):
    """State plus supplied connectivity; no force-field or bond inference.

    XYZ uses sequential IDs; PDB retains atom serials in sorted order.
    Element/residue metadata stay available outside the simulation State.
    """

    elements: tuple = ()
    comment: str = ''
    residues: tuple = ()


def _assemble(records,mass_by_element,type_by_element,cell,kind,comment='',bonds=()):
    if not records:
        raise ValueError('coordinate file contains no selected atoms')
    masses = _mapping(mass_by_element,'mass_by_element',_mass)
    symbols = tuple(row[1] for row in records)
    if type_by_element is None:
        types = {symbol:i+1 for i,symbol in enumerate(sorted(set(symbols)))}
    else:
        types = _mapping(type_by_element,'type_by_element',particle_type)
        if len(set(types.values())) != len(types):
            raise ValueError('different elements require distinct explicit particle types')
    missing = set(symbols)-masses.keys()
    if missing:
        raise ValueError('mass_by_element is missing '+', '.join(sorted(missing)))
    if set(symbols)-types.keys():
        raise ValueError('type_by_element is missing selected coordinate elements')
    ids = tuple(row[0] for row in records)
    state = State(ids,tuple(masses[e] for e in symbols),tuple(row[2] for row in records),
                  ((0.,0.,0.),)*len(records),cell,types=tuple(types[e] for e in symbols),
                  charges=tuple(row[3] for row in records))
    topology = dict(Bonds=tuple((*row,1) for row in bonds),Angles=(),Dihedrals=(),Impropers=())
    return CoordinateData(state,MappingProxyType(topology),MappingProxyType({}),(0,)*len(ids),
                          (0.,0.,0.),kind,symbols,comment,tuple(row[4] for row in records))


def _iter_xyz_records(stream):
    while True:
        first=next((line for line in stream if line.strip()),None)
        if first is None:return
        if not re.fullmatch(r'\s*[0-9]+\s*',first) or int(first)<1:raise ValueError('XYZ frame must start with a positive atom count')
        count=int(first);comment=next(stream,None)
        if comment is None:raise ValueError('XYZ frame is missing its comment line')
        records=[]
        for i in range(count):
            line=next(stream,None)
            if line is None:raise ValueError('XYZ frame ends before its declared atom count')
            words=line.split()
            if len(words)!=4:raise ValueError('XYZ atom rows require element, x, y and z only')
            try:position=tuple(map(float,words[1:]))
            except ValueError as exc:raise ValueError('XYZ coordinates must be finite numbers') from exc
            if not all(map(isfinite,position)):raise ValueError('XYZ coordinates must be finite numbers')
            records.append((i+1,_element(words[0]),position,0.,()))
        yield records,comment.rstrip('\r\n')


def iter_xyz(path,*,mass_by_element,type_by_element=None,cell=None):
    """Yield strict chemical-symbol XYZ frames with explicit masses and cell.

    Comments remain uninterpreted; velocities and charges start at zero.
    Numeric/custom source XYZ labels require chemical names before import.
    """
    if cell is not None and not isinstance(cell,Cell):raise ValueError('XYZ cell must be a Cell')
    masses=tuple(_mapping(mass_by_element,'mass_by_element',_mass).items());types=None if type_by_element is None else tuple(_mapping(type_by_element,'type_by_element',particle_type).items())
    with Path(path).open(encoding='ascii') as stream:
        for records,comment in _iter_xyz_records(stream):yield _assemble(records,masses,types,cell,'xyz',comment)


def read_xyz(path,*,mass_by_element,type_by_element=None,frame=0,cell=None):
    """Read a zero-based strict chemical-symbol XYZ frame.

    The comment is retained without interpreting extended-XYZ attributes.
    A cell must be supplied explicitly; velocities/charges default to zero.
    Mass mappings are required only for the selected frame, as before.
    """
    if type(frame) is not int or frame<0:raise ValueError('XYZ frame must be a nonnegative integer')
    if cell is not None and not isinstance(cell,Cell):raise ValueError('XYZ cell must be a Cell')
    with Path(path).open(encoding='ascii') as stream:
        for index,(records,comment) in enumerate(_iter_xyz_records(stream)):
            if index==frame:return _assemble(records,mass_by_element,type_by_element,cell,'xyz',comment)
    raise ValueError('XYZ file does not contain the selected frame')


def _crystal(line,periodic):
    try:
        a,b,c = (float(line[start:stop]) for start,stop in ((6,15),(15,24),(24,33)))
        alpha,beta,gamma = (float(line[start:stop]) for start,stop in ((33,40),(40,47),(47,54)))
    except ValueError as exc:
        raise ValueError('PDB CRYST1 requires lengths and cell angles') from exc
    if (not all(map(isfinite,(a,b,c,alpha,beta,gamma))) or min(a,b,c) <= 0 or
            not all(0 < angle < 180 for angle in (alpha,beta,gamma))):
        raise ValueError('PDB crystal lengths and angles must define a finite positive cell')
    ca,cb,cg = (0. if angle == 90. else cos(angle*pi/180) for angle in (alpha,beta,gamma))
    sg = sin(gamma*pi/180)
    xy,xz = b*cg,c*cb
    ly = b*sg
    yz = c*(ca-cb*cg)/sg
    squared = c*c-xz*xz-yz*yz
    if not isfinite(squared) or squared <= 0:
        raise ValueError('PDB crystal angles give a degenerate or impossible cell')
    return Cell((a,ly,sqrt(squared)),(xy,xz,yz),periodic)


def read_pdb(path,*,mass_by_element,type_by_element=None,model=1,altloc='A',periodic=(False,False,False)):
    """Read a one-based MODEL ordinal and blank/selected alternate location.

    CRYST1 geometry, formal atom charges and explicit CONECT bonds are read.
    PDB geometry defaults to open boundaries; no chemical bonds are inferred.
    """
    if type(model) is not int or model < 1:
        raise ValueError('PDB model must be a positive one-based integer')
    if not isinstance(altloc,str) or len(altloc) != 1 or not altloc.isascii() or not altloc.isalnum():
        raise ValueError('PDB altloc must be one ASCII letter or digit')
    # Validate the requested periodic mask even if CRYST1 is absent.
    periodic = Cell((1.,)*3,periodic=periodic).periodic
    records,serials,connections,scales = {},set(),set(),{}
    cell = None
    count,current,explicit,active = 0,1,False,True
    title = []
    with Path(path).open(encoding='ascii') as stream:
        for line in stream:
            kind = line[:6].strip()
            if kind == 'MODEL':
                if explicit and active:
                    raise ValueError('PDB MODEL records must be closed by ENDMDL')
                explicit,active = True,True
                count += 1
                current = count
            elif kind == 'ENDMDL':
                if not explicit or not active:
                    raise ValueError('PDB ENDMDL has no open MODEL')
                active = False
            elif kind == 'TITLE':
                title.append(line[10:].strip())
            elif kind == 'CRYST1':
                parsed = _crystal(line,periodic)
                if cell is not None and cell != parsed:
                    raise ValueError('PDB has conflicting crystal cells')
                cell = parsed
            elif kind in ('SCALE1','SCALE2','SCALE3'):
                index = int(kind[-1])-1
                if index in scales:
                    raise ValueError('PDB repeats a SCALE matrix row')
                try:
                    scales[index] = tuple(float(line[a:b]) for a,b in ((10,20),(20,30),(30,40),(45,55)))
                except ValueError as exc:
                    raise ValueError('PDB SCALE requires a fixed-column matrix and offset') from exc
            elif kind in ('ATOM','HETATM') and current == model and (not explicit or active):
                try:
                    serial = int(line[6:11])
                except ValueError as exc:
                    raise ValueError('PDB atoms require integer serial numbers') from exc
                if serial <= 0:
                    raise ValueError('PDB atom serials must be positive')
                serials.add(serial)
                alternate = line[16:17].strip()
                if alternate and alternate != altloc:
                    continue
                if serial in records:
                    raise ValueError('PDB selected atoms repeat a serial number')
                try:
                    position = tuple(float(line[a:b]) for a,b in ((30,38),(38,46),(46,54)))
                except ValueError as exc:
                    raise ValueError('PDB atoms require finite fixed-column Cartesian coordinates') from exc
                symbol = _element(line[76:78].strip())
                charge = line[78:80].strip()
                if charge and not re.fullmatch('[1-9][+-]',charge):
                    raise ValueError('PDB formal charges require a digit followed by + or -')
                charge = (int(charge[0])*(1 if charge[1] == '+' else -1)) if charge else 0.
                residue = (line[21:22].strip(),line[22:26].strip(),line[26:27].strip(),line[17:20].strip(),line[12:16].strip())
                records[serial] = (serial,symbol,position,charge,residue)
            elif kind == 'CONECT':
                try:
                    words = [int(line[a:a+5]) for a in range(6,min(len(line.rstrip('\r\n')),31),5) if line[a:a+5].strip()]
                except ValueError as exc:
                    raise ValueError('PDB CONECT requires fixed-width integer atom serials') from exc
                if words:
                    for other in words[1:]:
                        if other == words[0]:
                            raise ValueError('PDB CONECT cannot bond an atom to itself')
                        connections.add(tuple(sorted((words[0],other))))
    if explicit and active:
        raise ValueError('PDB MODEL is missing ENDMDL')
    if model > (count if explicit else 1):
        raise ValueError('PDB file does not contain the selected model')
    if cell is None and any(periodic):
        raise ValueError('periodic PDB import requires CRYST1 or an explicit run-file box')
    if scales:
        if cell is None or len(scales) != 3:
            raise ValueError('PDB SCALE requires CRYST1 and all three matrix rows')
        for i,row in scales.items():
            expected = tuple(cell.fractional(tuple(1. if a == j else 0. for a in range(3)))[i] for j in range(3))
            if (not all(map(isfinite,row)) or abs(row[3]) > 5e-7 or
                    any(abs(a-b) > 2e-5 for a,b in zip(row[:3],expected))):
                raise ValueError('PDB noncanonical SCALE transforms require an explicit coordinate conversion')
    bonds = []
    for pair in sorted(connections):
        if any(i not in serials for i in pair):
            raise ValueError('PDB CONECT references an unknown selected-model atom')
        if all(i in records for i in pair):
            bonds.append(pair)
    return _assemble([records[i] for i in sorted(records)],mass_by_element,type_by_element,
                     cell,'pdb',' '.join(title),bonds)
