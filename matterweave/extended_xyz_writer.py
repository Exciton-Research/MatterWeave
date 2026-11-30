"""Full-precision extended XYZ trajectories with explicit native snapshot fields."""

from math import isfinite
from numbers import Integral
from pathlib import Path

from .coordinate_files import _element
from .core import Cell,State,particle_type
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


class ExtendedXYZWriter:
    """Create declared-column frames exclusively, validating before each write.

    Unknown species are X; type and mass fields retain the native identity.
    Explicit type_elements rows supply element symbols. Native geometry and
    charge-velocity columns are marked by Matterweave_state=1.
    """

    def __init__(self,path,*,type_elements=(),preserve_ids=False,velocities=True,
                 forces=True,masses=True,max_atoms=1000000,max_values=10000000,
                 max_bytes=268435456):
        for name,value in (('preserve_ids',preserve_ids),('velocities',velocities),('forces',forces),('masses',masses)):
            if type(value) is not bool:raise ValueError('extended XYZ '+name+' must be true or false')
        elements={}
        try:
            rows=type_elements.items() if hasattr(type_elements,'items') else type_elements
            for owner,symbol in rows:
                owner=particle_type(owner)
                if owner in elements:raise ValueError('repeated type')
                elements[owner]=_element(symbol)
        except (TypeError,ValueError) as exc:raise ValueError('type_elements requires distinct positive type/element rows') from exc
        self.path=Path(path);self.type_elements=elements;self.preserve_ids=preserve_ids;self.velocities=velocities;self.forces=forces;self.masses=masses;self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_values=_positive_integer(max_values,'max_values');self.max_bytes=_positive_integer(max_bytes,'max_bytes');self._stream=None;self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('extended XYZ output requires at least one frame')

    def close(self):
        if self._stream is not None:self._stream.close()
        self._closed=True

    def write(self,frame,forces=None,*,box=None,time=None,potential_energy=None,pressure=None):
        if self._closed:raise ValueError('extended XYZ writer is closed')
        elements=getattr(frame,'elements',None)
        if isinstance(frame,LammpsData):frame=frame.state
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('extended XYZ step must fit a nonnegative 64-bit integer')
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('extended XYZ atom count exceeds max_atoms')
        settings=getattr(frame,'settings',None);cell=getattr(frame,'cell',None) or getattr(settings,'cell',None);box=box if box is not None else getattr(settings,'box',None)
        if cell is None and box is not None:cell=Cell(tuple(map(float,box)))
        if isinstance(frame,State):mass=frame.masses
        else:
            try:mass=tuple(settings.masses)
            except TypeError:mass=(float(settings.masses),)*count
        ids=tuple(frame.ids) if isinstance(frame,State) and self.preserve_ids else tuple(range(1,count+1));types=getattr(frame,'types',None);charges=getattr(frame,'charges',None)
        if types is None:types=(1,)*count
        if charges is None:charges=(0.,)*count
        if any(isinstance(value,bool) or not isinstance(value,Integral) or not 1<=value<=9223372036854775807 for value in ids):raise ValueError('extended XYZ IDs must be positive 64-bit integers')
        if forces is None:forces=getattr(frame,'forces',None)
        if not self.forces:forces=None
        if potential_energy is None:potential_energy=getattr(frame,'potential_energy',None)
        if pressure is None:pressure=getattr(frame,'pressure_tensor',None)
        snapshot=State(ids,mass,frame.positions,frame.velocities,cell,step=int(frame.step),types=types,charges=charges,radii=getattr(frame,'radii',None),angular_velocities=getattr(frame,'angular_velocities',None),semiaxes=getattr(frame,'semiaxes',None),quaternions=getattr(frame,'quaternions',None),angular_momenta=getattr(frame,'angular_momenta',None),charge_velocities=getattr(frame,'charge_velocities',None))
        if self.type_elements:
            if set(snapshot.types)-self.type_elements.keys():raise ValueError('type_elements must cover every exported type')
            symbols=tuple(self.type_elements[value] for value in snapshot.types)
        elif elements is not None and len(elements)==count:symbols=tuple(_element(value) for value in elements)
        else:symbols=('X',)*count
        schema=[('species','S',1),('id','I',1),('type','I',1)]
        if self.masses:schema.append(('mass','R',1))
        schema.append(('pos','R',3))
        if self.velocities:schema.append(('vel','R',3))
        schema.append(('charge','R',1))
        if forces is not None:schema.append(('forces','R',3))
        if snapshot.radii is not None:schema.extend((('radius','R',1),('omega','R',3)))
        if snapshot.semiaxes is not None:schema.extend((('semiaxes','R',3),('quat','R',4),('angmom','R',3)))
        if snapshot.charge_velocities is not None:schema.append(('charge_velocity','R',1))
        width=sum(row[2] for row in schema)
        if count*width>self.max_values:raise ValueError('extended XYZ value count exceeds max_values')
        removed=getattr(frame,'removed_dof',None)
        if removed is None:removed=len(settings.constraints.bonds) if settings is not None and getattr(settings,'constraints',None) is not None else 0
        if type(removed) is not int or removed<0:raise ValueError('extended XYZ removed degrees of freedom must be a nonnegative integer')
        header=['Timestep='+str(snapshot.step),'Matterweave_state=1','Matterweave_removed_dof='+str(removed)]
        if time is not None:_number(time,'extended XYZ time');header.append('Time='+format(time,'.17g'))
        header.append('pbc="'+' '.join('T' if flag else 'F' for flag in (cell.periodic if cell else (False,)*3))+'"')
        if cell is not None:header.append('Lattice="'+' '.join(format(value,'.17g') for row in cell.vectors for value in row)+'"')
        if potential_energy is not None:_number(potential_energy,'extended XYZ potential energy');header.append('Potential_energy='+format(potential_energy,'.17g'))
        if pressure is not None:
            try:xx,yy,zz,xy,xz,yz=pressure
            except (TypeError,ValueError) as exc:raise ValueError('extended XYZ pressure requires six tensor components') from exc
            stress=(xx,xy,xz,xy,yy,yz,xz,yz,zz)
            for value in stress:_number(value,'extended XYZ pressure')
            header.append('Stress="'+' '.join(format(value,'.17g') for value in stress)+'"')
        header.append('Properties='+':'.join(str(value) for row in schema for value in row));lines=[str(count),' '.join(header)]
        if forces is not None:
            try:
                forces=tuple(tuple(row) for row in forces)
                if len(forces)!=count or any(len(row)!=3 or any(isinstance(v,bool) or not isfinite(v) for v in row) for row in forces):raise ValueError('extended XYZ forces require finite three-component owner rows')
            except (TypeError,OverflowError) as exc:raise ValueError('extended XYZ forces require finite three-component owner rows') from exc
        for i in range(count):
            values=[symbols[i],str(ids[i]),str(snapshot.types[i])]
            row=(() if not self.masses else (snapshot.masses[i],))+snapshot.positions[i]+(() if not self.velocities else snapshot.velocities[i])+(snapshot.charges[i],)
            if forces is not None:row+=forces[i]
            if snapshot.radii is not None:row+=(snapshot.radii[i],)+snapshot.angular_velocities[i]
            if snapshot.semiaxes is not None:row+=snapshot.semiaxes[i]+snapshot.quaternions[i]+snapshot.angular_momenta[i]
            if snapshot.charge_velocities is not None:row+=(snapshot.charge_velocities[i],)
            values.extend(format(value,'.17g') for value in row);lines.append(' '.join(values))
        payload='\n'.join(lines)+'\n'
        if len(payload)>self.max_bytes:raise ValueError('extended XYZ frame exceeds max_bytes')
        if self._stream is None:self._stream=self.path.open('x',encoding='ascii',newline='\n')
        self._stream.write(payload);self._stream.flush();self._count+=1


def write_extxyz(path,frames,**options):
    """Write a snapshot iterable with full-precision declared properties."""
    with ExtendedXYZWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
