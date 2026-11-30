"""Bounded source-compatible multistate reduced-potential vector files."""

from dataclasses import dataclass
from numbers import Integral

from .interactions import _number
from .structure import _positive_integer


@dataclass(frozen=True)
class MBARSample:
    step: int
    reduced_potentials: tuple

    def __post_init__(self):
        if isinstance(self.step,bool) or not isinstance(self.step,Integral) or not 0<=self.step<2**63:raise ValueError('MBAR sample requires a nonnegative 64-bit step')
        values=tuple(self.reduced_potentials)
        if len(values)<2:raise ValueError('MBAR samples require at least two target states')
        for value in values:_number(value,'MBAR reduced potential')
        object.__setattr__(self,'step',int(self.step));object.__setattr__(self,'reduced_potentials',tuple(map(float,values)))


@dataclass(frozen=True)
class MBARData:
    samples: tuple
    sampling_states: tuple
    sample_counts: tuple
    reduced_potentials: tuple
    window: int


def iter_mbar(path,*,max_states=128,max_samples=1000000,max_values=1000000,
               max_bytes=134217728,max_line_bytes=4096):
    """Read single-vector fix ave/time blocks, preserving every finite value."""
    limits={name:_positive_integer(value,'MBAR '+name) for name,value in dict(max_states=max_states,max_samples=max_samples,max_values=max_values,max_bytes=max_bytes,max_line_bytes=max_line_bytes).items()};size=0;count=0;states=None;previous=None
    with open(path,'rb') as stream:
        def line():
            nonlocal size
            while True:
                raw=stream.readline(limits['max_line_bytes']+1)
                if not raw:return None
                size+=len(raw)
                if len(raw)>limits['max_line_bytes']:raise ValueError('MBAR line exceeds max_line_bytes')
                if size>limits['max_bytes']:raise ValueError('MBAR input exceeds max_bytes')
                try:text=raw.decode('ascii').strip()
                except UnicodeDecodeError as exc:raise ValueError('MBAR input must use ASCII text') from exc
                if text.startswith('# Time-averaged data for fix '):
                    metadata=text.split()[6:]
                    for key,required in (('mode','vector'),('ave','one')):
                        if key in metadata:
                            index=metadata.index(key)+1
                            if index>=len(metadata) or metadata[index]!=required:raise ValueError('MBAR input requires vector mode and instantaneous samples')
                if text and not text.startswith('#'):return text.split()
        while True:
            header=line()
            if header is None:return
            if len(header)!=2:raise ValueError('MBAR block header must contain step and state count')
            try:step,rows=map(int,header)
            except ValueError as exc:raise ValueError('MBAR block header requires integers') from exc
            if not 0<=step<2**63 or rows<2 or rows>limits['max_states']:raise ValueError('MBAR step or target-state count is outside configured limits')
            if previous is not None and step<=previous:raise ValueError('MBAR sample steps must strictly increase')
            if states is not None and rows!=states:raise ValueError('MBAR target-state count changes between samples')
            count+=1
            if count>limits['max_samples'] or count*rows>limits['max_values']:raise ValueError('MBAR sample or value count exceeds configured limits')
            values=[None]*rows
            for _ in range(rows):
                row=line()
                if row is None:raise ValueError('MBAR input ends inside a sample')
                if len(row)!=2:raise ValueError('MBAR rows require one index and one reduced potential')
                try:index=int(row[0]);value=float(row[1])
                except ValueError as exc:raise ValueError('invalid MBAR row number or reduced potential') from exc
                if not 1<=index<=rows or values[index-1] is not None:raise ValueError('MBAR row indices must uniquely cover every target state')
                _number(value,'MBAR reduced potential');values[index-1]=value
            states=rows;previous=step;yield MBARSample(step,tuple(values))


def read_mbar(path,window,*,require_all_states=False,**limits):
    """Pool held-state samples without truncating unequal state counts.

    State index is max(0,(step-1)//window), matching source adapt/fep's
    end-of-window update. The caller supplies the actual held window.
    """
    window=_positive_integer(window,'MBAR held-state window')
    if type(require_all_states) is not bool:raise ValueError('require_all_states must be a boolean')
    samples=tuple(iter_mbar(path,**limits))
    if not samples:raise ValueError('MBAR input contains no samples')
    k=len(samples[0].reduced_potentials);labels=tuple(max(0,(sample.step-1)//window) for sample in samples);counts=[0]*k
    for label in labels:
        if label>=k:raise ValueError('MBAR sample step lies outside the configured held-state windows')
        counts[label]+=1
    if require_all_states and not all(counts):raise ValueError('MBAR input does not sample every target state')
    matrix=tuple(tuple(sample.reduced_potentials[i] for sample in samples) for i in range(k));return MBARData(samples,labels,tuple(counts),matrix,window)


class MBARWriter:
    """Exclusively create a 17-digit single-vector source-compatible file."""
    def __init__(self,path,*,max_states=128,max_samples=1000000,
                 max_values=1000000,max_bytes=134217728):
        self.limits={name:_positive_integer(value,'MBAR '+name) for name,value in dict(max_states=max_states,max_samples=max_samples,max_values=max_values,max_bytes=max_bytes).items()};self._stream=open(path,'x',encoding='ascii',newline='\n');self._states=None;self._previous=None;self._count=0;header='# MatterWeave multistate reduced potentials\n# TimeStep Number-of-rows\n# Row reduced_potential\n';self._bytes=len(header)
        if self._bytes>self.limits['max_bytes']:
            self._stream.close();raise ValueError('MBAR header exceeds max_bytes')
        self._stream.write(header)

    def write(self,sample):
        if not isinstance(sample,MBARSample):raise ValueError('MBARWriter requires an MBARSample')
        rows=len(sample.reduced_potentials)
        if rows>self.limits['max_states'] or self._states is not None and rows!=self._states:raise ValueError('MBAR target-state count changes or exceeds max_states')
        if self._previous is not None and sample.step<=self._previous:raise ValueError('MBAR sample steps must strictly increase')
        if self._count+1>self.limits['max_samples'] or (self._count+1)*rows>self.limits['max_values']:raise ValueError('MBAR sample or value count exceeds configured limits')
        text=f'{sample.step} {rows}\n'+''.join(f'{i+1} {value:.17g}\n' for i,value in enumerate(sample.reduced_potentials))
        if self._bytes+len(text)>self.limits['max_bytes']:raise ValueError('MBAR output exceeds max_bytes')
        self._stream.write(text);self._states=rows;self._previous=sample.step;self._count+=1;self._bytes+=len(text)

    def close(self):self._stream.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def write_mbar(path,samples,**options):
    with MBARWriter(path,**options) as writer:
        for sample in samples:writer.write(sample)
