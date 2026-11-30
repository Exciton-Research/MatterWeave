"""Full-precision native snapshots in the LAMMPS YAML trajectory schema."""

import json
from math import isfinite
from numbers import Integral
from pathlib import Path
import re

from .core import Cell,State
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


class YAMLWriter:
    """Write one YAML 1.2 document per snapshot, using JSON flow mappings.

    Numeric owner rows follow the source keywords/data layout. Positions are
    unwrapped, geometry and available force/body fields are retained, and
    duplicate protocol timesteps remain separate documents. The destination
    is opened exclusively after its first complete document is validated.
    """

    def __init__(self,path,*,units=None,preserve_ids=False,max_atoms=1000000,max_values=10000000,max_bytes=134217728):
        if type(preserve_ids) is not bool:raise ValueError('YAML preserve_ids must be true or false')
        if units is not None and (not isinstance(units,str) or not 1<=len(units)<=128 or any(not 33<=ord(c)<=126 for c in units)):raise ValueError('YAML units requires one printable ASCII token of at most 128 characters')
        self.path=Path(path);self.units=units;self.preserve_ids=preserve_ids;self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_values=_positive_integer(max_values,'max_values');self.max_bytes=_positive_integer(max_bytes,'max_bytes');self._stream=None;self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('YAML output requires at least one frame')

    def close(self):
        if self._stream is not None:self._stream.close()
        self._closed=True

    def write(self,frame,forces=None,*,box=None,time=None,potential_energy=None,pressure=None,thermo=None):
        if self._closed:raise ValueError('YAML writer is closed')
        if isinstance(frame,LammpsData):frame=frame.state
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('YAML step must fit a nonnegative 64-bit integer')
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('YAML owner count exceeds max_atoms')
        settings=getattr(frame,'settings',None);cell=getattr(frame,'cell',None) or getattr(settings,'cell',None);box=box if box is not None else getattr(settings,'box',None)
        if cell is None and box is not None:cell=Cell(tuple(map(float,box)))
        if not isinstance(cell,Cell):raise ValueError('YAML output requires an explicit cell or box')
        if isinstance(frame,State):masses=frame.masses
        else:
            try:masses=tuple(settings.masses)
            except TypeError:masses=(float(settings.masses),)*count
        ids=tuple(frame.ids) if isinstance(frame,State) and self.preserve_ids else tuple(range(1,count+1));types=getattr(frame,'types',None)
        if types is None:types=(1,)*count
        if len(ids)!=count or len(set(ids))!=count or any(isinstance(v,bool) or not isinstance(v,Integral) or not 1<=v<=9223372036854775807 for v in ids):raise ValueError('YAML IDs must be distinct positive 64-bit integers')
        snapshot=State(ids,masses,frame.positions,frame.velocities,cell,types=types,charges=getattr(frame,'charges',None),radii=getattr(frame,'radii',None),angular_velocities=getattr(frame,'angular_velocities',None),semiaxes=getattr(frame,'semiaxes',None),quaternions=getattr(frame,'quaternions',None),angular_momenta=getattr(frame,'angular_momenta',None),charge_velocities=getattr(frame,'charge_velocities',None))
        forces=getattr(frame,'forces',None) if forces is None else forces;torques=getattr(frame,'torques',None);columns=['id','type','mass','xu','yu','zu','vx','vy','vz','q']
        if forces is not None:columns+=['fx','fy','fz']
        if snapshot.radii is not None:columns+=['radius','omegax','omegay','omegaz']
        if snapshot.semiaxes is not None:columns+=['shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz']
        if torques is not None:columns+=['tqx','tqy','tqz']
        if snapshot.charge_velocities is not None:columns+=['qvelocity']
        for values in (forces,torques):
            if values is not None:
                try:
                    if len(values)!=count or any(len(row)!=3 for row in values):raise ValueError('incomplete owner vectors')
                except (TypeError,ValueError) as exc:raise ValueError('YAML forces and torques require complete three-component owner rows') from exc
        if count*len(columns)>self.max_values:raise ValueError('YAML owner value count exceeds max_values')
        rows=[]
        try:
            for i in range(count):
                row=[int(ids[i]),int(snapshot.types[i]),snapshot.masses[i],*snapshot.positions[i],*snapshot.velocities[i],snapshot.charges[i]]
                if forces is not None:row+=list(forces[i])
                if snapshot.radii is not None:row+=[snapshot.radii[i],*snapshot.angular_velocities[i]]
                if snapshot.semiaxes is not None:row += [*(2*a for a in snapshot.semiaxes[i]),*frame.quaternions[i],*snapshot.angular_momenta[i]]
                if torques is not None:row+=list(torques[i])
                if snapshot.charge_velocities is not None:row+=[snapshot.charge_velocities[i]]
                if len(row)!=len(columns):raise ValueError('incomplete row')
                for value in row:_number(value,'YAML owner value')
                rows.append([row[0],row[1],*map(float,row[2:])])
        except (TypeError,IndexError,OverflowError,ValueError) as exc:raise ValueError('YAML output properties require finite complete owner rows') from exc
        lx,ly,lz=cell.lengths;xy,xz,yz=cell.tilts;bounds=[[min(0.,xy,xz,xy+xz),lx+max(0.,xy,xz,xy+xz)],[min(0.,yz),ly+max(0.,yz)],[0.,lz]]
        if any(cell.tilts):bounds.append([xy,xz,yz])
        if not all(isfinite(v) for row in bounds for v in row):raise ValueError('YAML box bounds exceed the finite range')
        document=dict(creator='MatterWeave',timestep=int(frame.step),natoms=count,boundary=[value for periodic in cell.periodic for value in (('p','p') if periodic else ('f','f'))],box=bounds,keywords=columns,data=rows)
        if self.units is not None:document['units']=self.units
        if time is not None:_number(time,'YAML time');document['time']=float(time)
        if thermo is not None and (potential_energy is not None or pressure is not None):raise ValueError('choose explicit YAML thermo or generated energy/pressure observations')
        if potential_energy is not None or pressure is not None:
            thermo={'Step':int(frame.step)}
            if potential_energy is not None:
                _number(potential_energy,'YAML potential energy');thermo.update(PotEng=float(potential_energy),KinEng=float(frame.kinetic_energy),TotEng=float(potential_energy+frame.kinetic_energy))
            if pressure is not None:
                if len(pressure)!=6:raise ValueError('YAML pressure requires six components')
                thermo.update(zip(('Pxx','Pyy','Pzz','Pxy','Pxz','Pyz'),pressure))
        if thermo is not None:
            if not hasattr(thermo,'items') or not thermo or len(thermo)>256:raise ValueError('YAML thermo requires a nonempty bounded name/value mapping')
            names=[];values=[]
            for name,value in thermo.items():
                if not isinstance(name,str) or not 1<=len(name)<=128 or any(not 32<=ord(c)<=126 for c in name):raise ValueError('YAML thermo names require bounded printable ASCII text')
                _number(value,'YAML thermo observation');names.append(name);values.append(int(value) if isinstance(value,Integral) else float(value))
            document['thermo']=[dict(keywords=names),dict(data=values)]
        payload=json.dumps(document,ensure_ascii=True,allow_nan=False,separators=(',',':'))
        def decimal_exponent(match):
            value=match.group(1)
            if value is None:return match.group(0)
            mantissa,exponent=value.lower().split('e')
            return (mantissa if '.' in mantissa else mantissa+'.0')+'e'+exponent
        # A decimal mantissa also keeps scientific values numeric for readers
        # using YAML 1.1 scalar resolution. Quoted strings remain untouched.
        payload=re.sub(r'"(?:[^"\\]|\\.)*"|(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?[eE][+-]?[0-9]+)',decimal_exponent,payload)
        payload='---\n'+payload+'\n...\n'
        if len(payload)>self.max_bytes:raise ValueError('YAML document exceeds max_bytes')
        if self._stream is None:self._stream=self.path.open('x',encoding='ascii',newline='\n')
        self._stream.write(payload);self._stream.flush();self._count+=1


def write_yaml(path,frames,**options):
    """Write native snapshots as source-schema YAML documents in a new file."""
    with YAMLWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
