"""Exclusive, full-precision AtomEye CFG snapshots with native auxiliary fields."""

from math import isfinite
from numbers import Integral
from pathlib import Path

from .coordinate_files import _element
from .core import Cell,State,particle_type
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


VECTORS=dict(vx=('velocities',0),vy=('velocities',1),vz=('velocities',2),
             fx=('forces',0),fy=('forces',1),fz=('forces',2),
             omegax=('angular_velocities',0),omegay=('angular_velocities',1),omegaz=('angular_velocities',2),
             shapex=('semiaxes',0),shapey=('semiaxes',1),shapez=('semiaxes',2),
             quatw=('quaternions',0),quati=('quaternions',1),quatj=('quaternions',2),quatk=('quaternions',3),
             angmomx=('angular_momenta',0),angmomy=('angular_momenta',1),angmomz=('angular_momenta',2),
             tqx=('torques',0),tqy=('torques',1),tqz=('torques',2))
SCALARS=dict(q='charges',radius='radii',qvelocity='charge_velocities')


class CFGWriter:
    """Write one extended CFG snapshot per new file.

    A single '*' in the filename is replaced by the zero-based frame ordinal,
    preserving duplicate protocol boundary steps. A literal path accepts one
    frame. Coordinates wrap periodic directions by default; unwrap=True uses
    the source tenfold AtomEye display expansion without clipping positions.
    """

    def __init__(self,path,*,type_elements=(),auxiliary=('id','type','vx','vy','vz','q'),
                 unwrap=False,preserve_ids=False,max_atoms=1000000,max_values=10000000,max_bytes=134217728):
        for name,value in (('unwrap',unwrap),('preserve_ids',preserve_ids)):
            if type(value) is not bool:raise ValueError('CFG '+name+' must be true or false')
        elements={}
        try:
            for owner,symbol in (type_elements.items() if hasattr(type_elements,'items') else type_elements):
                owner=particle_type(owner)
                if owner in elements:raise ValueError('repeated type')
                elements[owner]=_element(symbol)
        except (TypeError,ValueError) as exc:raise ValueError('type_elements requires distinct positive type/element rows') from exc
        if isinstance(auxiliary,str):raise ValueError('CFG auxiliary requires distinct native field names')
        try:
            auxiliary=tuple(auxiliary)
            if len(set(auxiliary))!=len(auxiliary) or any(name not in (*VECTORS,*SCALARS,'id','type','mass') for name in auxiliary):raise ValueError('unknown or repeated field')
        except (TypeError,ValueError) as exc:raise ValueError('CFG auxiliary requires distinct native field names') from exc
        self.path=Path(path)
        if self.path.name.count('*')>1 or '*' in str(self.path.parent):raise ValueError('CFG filename accepts at most one wildcard, without directory wildcards')
        self.type_elements=elements;self.auxiliary=auxiliary;self.unwrap=unwrap;self.preserve_ids=preserve_ids;self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_values=_positive_integer(max_values,'max_values');self.max_bytes=_positive_integer(max_bytes,'max_bytes');self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('CFG output requires at least one frame')

    def close(self):self._closed=True

    def write(self,frame,forces=None,*,box=None):
        if self._closed:raise ValueError('CFG writer is closed')
        if self._count and '*' not in self.path.name:raise ValueError('CFG trajectories require a filename wildcard for separate snapshots')
        if isinstance(frame,LammpsData):frame=frame.state
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('CFG step must fit a nonnegative 64-bit integer')
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('CFG atom count exceeds max_atoms')
        if count*(3+len(self.auxiliary))>self.max_values:raise ValueError('CFG value count exceeds max_values')
        settings=getattr(frame,'settings',None);cell=getattr(frame,'cell',None) or getattr(settings,'cell',None);box=box if box is not None else getattr(settings,'box',None)
        if cell is None and box is not None:cell=Cell(tuple(map(float,box)))
        if not isinstance(cell,Cell):raise ValueError('CFG output requires an explicit cell or box')
        if isinstance(frame,State):masses=frame.masses
        else:
            try:masses=tuple(settings.masses)
            except TypeError:masses=(float(settings.masses),)*count
        ids=tuple(frame.ids) if isinstance(frame,State) and self.preserve_ids else tuple(range(1,count+1));types=getattr(frame,'types',None)
        if types is None:types=(1,)*count
        if len(ids)!=count or len(set(ids))!=count or any(isinstance(v,bool) or not isinstance(v,Integral) or not 1<=v<=9223372036854775807 for v in ids):raise ValueError('CFG IDs must be distinct positive 64-bit integers')
        snapshot=State(ids,masses,frame.positions,frame.velocities,cell,types=types,charges=getattr(frame,'charges',None),radii=getattr(frame,'radii',None),angular_velocities=getattr(frame,'angular_velocities',None),semiaxes=getattr(frame,'semiaxes',None),quaternions=getattr(frame,'quaternions',None),angular_momenta=getattr(frame,'angular_momenta',None),charge_velocities=getattr(frame,'charge_velocities',None))
        if self.type_elements and set(snapshot.types)-self.type_elements.keys():raise ValueError('type_elements must cover every exported type')
        fields={'id':ids,'type':snapshot.types,'mass':snapshot.masses}
        for name in self.auxiliary:
            try:
                if name in SCALARS:values=getattr(snapshot,SCALARS[name],None)
                elif name in VECTORS:
                    attribute,index=VECTORS[name];rows=forces if attribute=='forces' and forces is not None else getattr(frame,attribute,None)
                    values=None if rows is None else [row[index] for row in rows]
                    if attribute=='semiaxes' and values is not None:values=[2*v for v in values]
                else:values=fields[name]
                if values is None or len(values)!=count:raise ValueError('missing owner rows')
                for value in values:_number(value,'CFG auxiliary value')
            except (TypeError,IndexError,OverflowError,ValueError) as exc:raise ValueError('CFG auxiliary field '+name+' requires finite complete owner rows') from exc
            fields[name]=values
        lines=['Number of particles = '+str(count),'A = '+('10' if self.unwrap else '1')+' Angstrom (basic length-scale)']
        lines.extend('H0('+str(i+1)+','+str(j+1)+') = '+format(value,'.17g')+' A' for i,row in enumerate(cell.vectors) for j,value in enumerate(row));lines+=['.NO_VELOCITY.','entry_count = '+str(3+len(self.auxiliary))];lines.extend('auxiliary['+str(i)+'] = '+name for i,name in enumerate(self.auxiliary))
        for i,position in enumerate(snapshot.positions):
            fractional=cell.fractional(position)
            if not all(map(isfinite,fractional)):raise ValueError('CFG fractional coordinates exceed the finite range')
            coordinates=tuple((v-.5)/10+.5 for v in fractional) if self.unwrap else tuple(v%1 if periodic else v for v,periodic in zip(fractional,cell.periodic))
            lines+=[format(snapshot.masses[i],'.17g'),self.type_elements.get(snapshot.types[i],'C'),' '.join([*(format(v,'.17g') for v in coordinates),*(str(int(fields[name][i])) if name in ('id','type') else format(fields[name][i],'.17g') for name in self.auxiliary)])]
        payload='\n'.join(lines)+'\n'
        if len(payload)>self.max_bytes:raise ValueError('CFG frame exceeds max_bytes')
        path=self.path.with_name(self.path.name.replace('*',str(self._count)))
        with path.open('x',encoding='ascii',newline='\n') as stream:stream.write(payload)
        self._count+=1
        return path


def write_cfg(path,frames,**options):
    """Write snapshots to exclusive CFG files, using an ordinal wildcard."""
    with CFGWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
