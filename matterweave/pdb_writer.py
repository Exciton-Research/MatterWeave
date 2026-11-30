"""Bounded fixed-column PDB coordinate ensembles with explicit chemistry."""

from itertools import islice
from math import acos,degrees,hypot
from numbers import Integral
from pathlib import Path
import re

from .coordinate_files import _crystal,_element
from .core import Cell,particle_type
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


def _field(value,width,precision,label):
    _number(value,'PDB '+label)
    text=format(float(value),str(width)+'.'+str(precision)+'f')
    if len(text)>width:raise ValueError('PDB '+label+' exceeds its fixed-width field')
    return text


def _text(value,size,label,blank=False):
    if not isinstance(value,str) or not (0 if blank else 1)<=len(value)<=size or any(not 33<=ord(c)<=126 for c in value):raise ValueError('PDB '+label+' requires an ASCII token of at most '+str(size)+' characters')
    return value


def _residue(row,element):
    if row is None:return ('',1,'','UNK',element)
    try:chain,number,insertion,name,atom=row
    except (TypeError,ValueError) as exc:raise ValueError('PDB residues require chain, number, insertion, residue name and atom name') from exc
    if isinstance(number,str) and re.fullmatch('[+-]?[0-9]+',number):number=int(number)
    if isinstance(number,bool) or not isinstance(number,Integral) or not -999<=number<=9999:raise ValueError('PDB residue number must fit four columns')
    return (_text(chain,1,'chain',True),int(number),_text(insertion,1,'insertion code',True),_text(name,3,'residue name'),_text(atom,4,'atom name'))


def _cell_line(cell):
    if cell is None:return ''
    if not isinstance(cell,Cell):raise ValueError('PDB cell must be a Cell')
    a,b,c=cell.vectors;lengths=tuple(hypot(*v) for v in (a,b,c));unit=tuple(tuple(x/length for x in vector) for vector,length in zip((a,b,c),lengths))
    angles=tuple(degrees(acos(max(-1.,min(1.,sum(x*y for x,y in zip(unit[i],unit[j])))))) for i,j in ((1,2),(0,2),(0,1)))
    line='CRYST1'+''.join(_field(x,9,3,'cell length') for x in lengths)+''.join(_field(x,7,2,'cell angle') for x in angles)+' P 1           1'
    # Rounding a small length or almost-flat angle must not produce a
    # crystal record that the coordinate reader cannot reconstruct.
    _crystal(line,(False,False,False))
    return line.ljust(80)+'\n'


class PDBWriter:
    """Write fixed-owner, fixed-cell models with 8.3 coordinate fields.

    No masses, partial charges, velocities or finite-particle geometry are
    represented. Explicit formal_charges=True writes only integer charges
    of magnitude at most nine. Default X labels carry no inferred chemistry.
    """

    def __init__(self,path,*,type_elements=(),preserve_ids=False,formal_charges=False,bonds=None,residues=None,max_atoms=99999,max_bytes=16777216):
        elements={}
        try:
            for owner,value in (type_elements.items() if hasattr(type_elements,'items') else type_elements):
                owner=particle_type(owner)
                if owner in elements:raise ValueError('repeated type')
                elements[owner]=_element(value)
        except (TypeError,ValueError) as exc:raise ValueError('type_elements requires distinct positive type/element rows') from exc
        if type(preserve_ids) is not bool or type(formal_charges) is not bool:raise ValueError('PDB preserve_ids and formal_charges must be booleans')
        limit=_positive_integer(max_atoms,'max_atoms')
        if limit>99999:raise ValueError('PDB max_atoms cannot exceed 99999')
        if bonds is not None:
            try:
                pairs=[]
                for pair in islice(iter(bonds),4*limit+1):
                    pair=tuple(islice(iter(pair),3))
                    if len(pair)!=2 or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in pair) or pair[0]==pair[1]:raise ValueError('invalid endpoints')
                    pairs.append(tuple(sorted(map(int,pair))))
                if len(pairs)>4*limit:raise ValueError('too many bonds')
                bonds=tuple(sorted(set(pairs)))
            except (TypeError,ValueError) as exc:raise ValueError('PDB bonds require pairs of distinct owner IDs within the bond limit') from exc
        if residues is not None:
            try:residues=tuple(islice(iter(residues),limit+1))
            except TypeError as exc:raise ValueError('PDB residues require one metadata row per owner') from exc
            if len(residues)>limit:raise ValueError('PDB residues exceed max_atoms')
        self.path=Path(path);self.type_elements=elements;self.preserve_ids=preserve_ids;self.formal_charges=formal_charges;self.bonds=bonds;self.residues=residues;self.max_atoms=limit;self.max_bytes=_positive_integer(max_bytes,'max_bytes');self._stream=None;self._signature=None;self._connections='';self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('PDB output requires at least one model')

    def close(self):
        if self._closed:return
        if self._stream is not None:
            self._stream.write(self._connections+'END'.ljust(80)+'\n');self._stream.close()
        self._closed=True

    def write(self,frame):
        if self._closed:raise ValueError('PDB writer is closed')
        if self._count>=9999:raise ValueError('PDB model number exceeds four columns')
        imported=frame if isinstance(frame,LammpsData) else None
        if imported is not None:frame=imported.state
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('PDB atom count exceeds max_atoms')
        ids=tuple(getattr(frame,'ids',range(count)))
        if len(ids)!=count or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=count:raise ValueError('PDB owner IDs must be distinct integers matching coordinate rows')
        order=sorted(range(count),key=ids.__getitem__);serials={ids[i]:ids[i] if self.preserve_ids else j+1 for j,i in enumerate(order)}
        if any(not 1<=value<=99999 for value in serials.values()):raise ValueError('PDB preserved atom serials must fit five positive columns')
        types=tuple(particle_type(t) for t in frame.types)
        if len(types)!=count:raise ValueError('PDB types must match coordinate rows')
        if self.type_elements:
            if set(types)-self.type_elements.keys():raise ValueError('type_elements must cover every exported type')
            elements=tuple(self.type_elements[t] for t in types)
        elif imported is not None and getattr(imported,'elements',()):elements=tuple(_element(e) for e in imported.elements)
        else:elements=('X',)*count
        metadata=self.residues if self.residues is not None else getattr(imported,'residues',None)
        if metadata is None or len(metadata)==0:metadata=(None,)*count
        if len(elements)!=count or len(metadata)!=count:raise ValueError('PDB element and residue rows must match coordinates')
        residues=tuple(_residue(row,element) for row,element in zip(metadata,elements));charges=tuple(frame.charges) if self.formal_charges else (0.,)*count
        if len(charges)!=count:raise ValueError('PDB charges must match coordinate rows')
        for value in charges:
            _number(value,'PDB formal charge')
            if value!=int(value) or abs(value)>9:raise ValueError('PDB formal charges require integers between -9 and 9; partial charges are not representable')
        if imported is not None and self.bonds is None:bonds=tuple(sorted(set(tuple(sorted(row[:2])) for row in imported.topology.get('Bonds',()))))
        else:bonds=self.bonds or ()
        neighbors={pid:set() for pid in ids}
        for a,b in bonds:
            if a not in neighbors or b not in neighbors or a==b:raise ValueError('PDB bonds reference missing or identical owners')
            neighbors[a].add(serials[b]);neighbors[b].add(serials[a])
        connections=[]
        for i in order:
            other=sorted(neighbors[ids[i]])
            for start in range(0,len(other),4):connections.append(('CONECT'+format(serials[ids[i]],'5d')+''.join(format(v,'5d') for v in other[start:start+4])).ljust(80))
        connection_text='\n'.join(connections)+('\n' if connections else '')
        cell=getattr(frame,'cell',None)
        if imported is None and hasattr(frame,'settings'):cell=frame.settings.cell or Cell(tuple(map(float,frame.settings.box)))
        crystal=_cell_line(cell)
        signature=(tuple((int(ids[i]),types[i],elements[i],residues[i],int(charges[i])) for i in order),cell,connection_text)
        if self._signature is not None and signature!=self._signature:raise ValueError('PDB models require the same owners, types, elements, formal charges, residues, bonds and cell')
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('PDB step must fit a nonnegative 64-bit integer')
        lines=[('MODEL     '+format(self._count+1,'4d')).ljust(80),('REMARK 250 MATTERWEAVE STEP '+str(frame.step)).ljust(80)]
        for i in order:
            row=frame.positions[i]
            if len(row)!=3:raise ValueError('PDB coordinates require three components')
            chain,number,insertion,residue,atom=residues[i];element=elements[i]
            # One-letter element atom names start in column 14. Four-column
            # names and two-letter element names start in column 13.
            atom_field=(atom.ljust(4) if len(atom)==4 or len(element)==2 or atom[0].isdigit() else (' '+atom).ljust(4))
            charge='' if charges[i]==0 else str(abs(int(charges[i])))+('+' if charges[i]>0 else '-')
            lines.append('HETATM'+format(serials[ids[i]],'5d')+' '+atom_field+' '+residue.rjust(3)+' '+chain.ljust(1)+format(number,'4d')+insertion.ljust(1)+'   '+''.join(_field(x,8,3,'coordinate') for x in row)+'  1.00  0.00'+' '*10+element.rjust(2)+charge.rjust(2))
        lines.append('ENDMDL'.ljust(80));payload=(crystal if self._stream is None else '')+'\n'.join(lines)+'\n'
        if len(payload)+len(connection_text)+81>self.max_bytes:raise ValueError('PDB model and connectivity exceed max_bytes')
        if self._stream is None:self._stream=self.path.open('x',encoding='ascii',newline='\n');self._signature=signature;self._connections=connection_text
        self._stream.write(payload);self._stream.flush();self._count+=1


def write_pdb(path,frames,**options):
    """Write fixed-owner coordinate snapshots to a new PDB ensemble."""
    with PDBWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
