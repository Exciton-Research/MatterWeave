"""Exclusive, full-precision XYZ coordinates with source-compatible type labels."""

from numbers import Integral
from pathlib import Path

from .core import particle_type
from .datafile import LammpsData
from .interactions import _number
from .structure import _positive_integer


def _label(value):
    if not isinstance(value,str) or not 1<=len(value)<=64 or any(not 33<=ord(c)<=126 for c in value):raise ValueError('XYZ labels require one printable ASCII token of at most 64 characters')
    return value


class XYZWriter:
    """Write positions and labels without inferring cell, mass or connectivity.

    Numeric types are the default, as for source XYZ. type_labels supplies
    explicit names; imported coordinate elements are retained when available.
    Rows retain their snapshot order. State/Frame physical fields beyond
    position and type are not represented by the plain XYZ format.
    """

    def __init__(self,path,*,type_labels=(),max_atoms=1000000,max_bytes=134217728):
        labels={}
        try:
            for owner,value in (type_labels.items() if hasattr(type_labels,'items') else type_labels):
                owner=particle_type(owner)
                if owner in labels:raise ValueError('repeated type')
                labels[owner]=_label(value)
        except (TypeError,ValueError) as exc:raise ValueError('type_labels requires distinct positive type/label rows') from exc
        self.path=Path(path);self.type_labels=labels;self.max_atoms=_positive_integer(max_atoms,'max_atoms');self.max_bytes=_positive_integer(max_bytes,'max_bytes');self._stream=None;self._count=0;self._closed=False

    def __enter__(self):return self

    def __exit__(self,kind,value,traceback):
        self.close()
        if kind is None and not self._count:raise ValueError('XYZ output requires at least one frame')

    def close(self):
        if self._stream is not None:self._stream.close()
        self._closed=True

    def write(self,frame,*,time=None,comment=None):
        if self._closed:raise ValueError('XYZ writer is closed')
        elements=getattr(frame,'elements',None)
        if isinstance(frame,LammpsData):frame=frame.state
        count=len(frame.positions)
        if not 1<=count<=self.max_atoms:raise ValueError('XYZ atom count exceeds max_atoms')
        if isinstance(frame.step,bool) or not isinstance(frame.step,Integral) or not 0<=frame.step<=9223372036854775807:raise ValueError('XYZ step must fit a nonnegative 64-bit integer')
        types=getattr(frame,'types',None)
        if types is None:types=(1,)*count
        try:
            types=tuple(particle_type(value) for value in types)
            if len(types)!=count:raise ValueError('type count')
        except (TypeError,ValueError) as exc:raise ValueError('XYZ types must match the coordinate rows') from exc
        if self.type_labels:
            if set(types)-self.type_labels.keys():raise ValueError('type_labels must cover every exported type')
            labels=tuple(self.type_labels[value] for value in types)
        elif elements is not None and len(elements)==count:labels=tuple(_label(value) for value in elements)
        else:labels=tuple(str(value) for value in types)
        if comment is None:
            comment=' Atoms. Timestep: '+str(frame.step)
            if time is not None:_number(time,'XYZ time');comment+=' Time: '+format(time,'.17g')
        elif time is not None:raise ValueError('choose an XYZ custom comment or timestep/time metadata')
        if not isinstance(comment,str) or len(comment)>1024 or any(ord(c)>126 or ord(c)<32 for c in comment):raise ValueError('XYZ comment requires a single printable ASCII line of at most 1024 characters')
        lines=[str(count),comment]
        try:
            for label,row in zip(labels,frame.positions):
                if len(row)!=3:raise ValueError('XYZ positions require three components')
                for value in row:_number(value,'XYZ position')
                lines.append(label+' '+' '.join(format(value,'.17g') for value in row))
        except (TypeError,OverflowError) as exc:raise ValueError('XYZ positions require finite three-component rows') from exc
        payload='\n'.join(lines)+'\n'
        if len(payload)>self.max_bytes:raise ValueError('XYZ frame exceeds max_bytes')
        if self._stream is None:self._stream=self.path.open('x',encoding='ascii',newline='\n')
        self._stream.write(payload);self._stream.flush();self._count+=1


def write_xyz(path,frames,**options):
    """Write an iterable of coordinate snapshots to a new plain XYZ file."""
    with XYZWriter(path,**options) as writer:
        for frame in frames:writer.write(frame)
