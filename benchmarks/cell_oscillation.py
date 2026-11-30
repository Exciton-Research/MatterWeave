#!/usr/bin/env python3
"""Source wiggle cells, independent sinusoidal maps and complete phase restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import CellOscillation,Cell,State
from benchmarks.cell_deformation import matched,native_controls,sample


CONFIGS=(
    ((('x',.2,.016),),(),()),
    ((('x',.2,.016),('y',-.15,.024),('z',.1,.032)),(),()),
    ((),(('xy',.2,.016),),()),
    ((),(('xy',.2,.016),('xz',-.15,.024),('yz',.1,.032)),()),
    ((('x',.2,.016),('z',-.15,.024)),(('xy',.1,.032),),()),
    ((('x',.2,.016),),(),('y','z')),
    ((('x',.2,.016),('y',-.15,.024)),(('yz',.1,.032),),('z',)))
MODES=tuple(((('x','vel',float(index+1)),),()) for index in range(len(CONFIGS)))
PI=Decimal('3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651')


def control(s,mode,remap,partial,dt,steps):
    axial,tilt,axes=CONFIGS[MODES.index(mode)];p=CellOscillation.from_state(s,axial=axial,tilt=tilt,volume_axes=axes,remap=remap,particles=(0,1) if partial else None);commands=' '.join(name+' wiggle '+str(amplitude)+' '+str(period) for name,amplitude,period in (*p.axial,*p.tilt))+' '+' '.join(axis+' volume' for axis in axes);return p,commands


def sine(cycles):
    phase=cycles-Fraction(cycles.numerator//cycles.denominator);angle=2*PI*Decimal(phase.numerator)/Decimal(phase.denominator)
    if angle>PI:angle-=2*PI
    term=total=angle
    for k in range(1,140):term*=-angle*angle/((2*k)*(2*k+1));total+=term
    return total


def independent(args):
    records=[];D=Decimal
    for index,(mode,remap,partial,step) in enumerate(product(MODES,('x','none'),(False,True),(1,5,9))):
        s=replace(sample(mode,True),step=step);p,_=control(s,mode,remap,partial,.004,12);p=replace(p,start_step=0);actual=p.response(s,.004).state
        with localcontext() as context:
            context.prec=100;old=list(map(D,s.cell.lengths));oldtilts=list(map(D,s.cell.tilts));lengths=old.copy();tilts=oldtilts.copy();volume=old[0]*old[1]*old[2]
            for names,rows,values in (('xyz',p.axial,lengths),(('xy','xz','yz'),p.tilt,tilts)):
                for name,amplitude,period in rows:values[names.index(name)]+=D(amplitude)*sine(Fraction(step)*Fraction(.004)/Fraction(period))
            free=['xyz'.index(a) for a in p.volume_axes];other=D(1)
            for i in range(3):
                if i not in free:other*=lengths[i]
            if len(free)==1:lengths[free[0]]=volume/other
            elif len(free)==2:
                scale=(volume/(other*old[free[0]]*old[free[1]])).sqrt()
                for i in free:lengths[i]=old[i]*scale
            positions=[];selected=set(s.ids if p.particles is None else p.particles)
            for pid,row in zip(s.ids,s.positions):
                x,y,z=map(D,row)
                if remap=='x' and pid in selected:
                    fz=z/old[2];fy=(y-oldtilts[2]*fz)/old[1];fx=(x-oldtilts[0]*fy-oldtilts[1]*fz)/old[0];position=(fx*lengths[0]+fy*tilts[0]+fz*tilts[1],fy*lengths[1]+fz*tilts[2],fz*lengths[2])
                else:position=tuple(a+(b-c)/2 for a,b,c in zip((x,y,z),lengths,old))
                positions.append(tuple(map(float,position)))
        error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-tuple(map(float,lengths+tilts))))))
        if error>3e-15:raise AssertionError('100-digit sinusoidal affine map')
        records.append(dict(case=index,step=step,remap=remap,partial=partial,decimal_error=error))
    s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)),step=1);p=CellOscillation.from_state(s,axial=(('x',1e300,1e300),),remap='none',start_step=0);actual=p.response(s,1e-300).state.positions[0][0]
    with localcontext() as context:
        context.prec=100;expected=float(D(1e300)*sine(Fraction(1e-300)/Fraction(1e300))/2)
    relative=abs(actual/expected-1.)
    if relative>3e-15 or actual<=0:raise AssertionError('finite dimensional small-phase displacement')
    records.append(dict(case='finite dimensional small phase',relative_error=relative,shift=actual));return records


def main():
    if len(set(MODES))!=len(CONFIGS):raise AssertionError('each source control requires a distinct selector')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args,MODES,control_factory=control);analytic=independent(args);s=sample(MODES[-1],False);p=CellOscillation.from_state(s,axial=(('x',.2,.016),),tilt=(('xy',.1,.024),),volume_axes=('y','z'),particles=(0,1));native=native_controls(args,control=p);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()
