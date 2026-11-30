#!/usr/bin/env python3
"""Source polynomial variable cells, independent polynomial maps and complete phase restart."""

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

from matterweave import CellPolynomial,Cell,State
from benchmarks.cell_deformation import matched,native_controls,sample


CONFIGS=(
    ((('x',(.2,-.1,.03)),),(),()),
    ((('x',(.2,-.1)),('y',(-.15,.2)),('z',(.1,-.1,.04))),(),()),
    ((),(('xy',(.2,-.1)),),()),
    ((),(('xy',(.2,-.1)),('xz',(-.15,.2)),('yz',(.1,.03))),()),
    ((('x',(.2,-.1)),('z',(-.15,.2))), (('xy',(.1,-.1)),),()),
    ((('x',(.2,-.1)),),(),('y','z')),
    ((('x',(.2,-.1)),('y',(-.15,.2))), (('yz',(.1,.03)),),('z',)))
MODES=tuple(((('x','vel',float(index+1)),),()) for index in range(len(CONFIGS)))


def control(s,mode,remap,partial,dt,steps):
    axial,tilt,axes=CONFIGS[MODES.index(mode)];p=CellPolynomial.from_state(s,axial=axial,tilt=tilt,volume_axes=axes,remap=remap,particles=(0,1) if partial else None);commands=' '.join(name+' variable v_displace_'+name+' v_rate_'+name for name,_ in (*p.axial,*p.tilt))+' '+' '.join(axis+' volume' for axis in axes);return p,commands


def source_variables(p):
    commands=[]
    for name,coefficients in (*p.axial,*p.tilt):
        terms=['('+str(c)+')*(step*dt)^'+str(i) for i,c in enumerate(coefficients,1)];rates=['('+str(i*c)+')*(step*dt)^'+str(i-1) for i,c in enumerate(coefficients,1)];commands.extend(('variable displace_'+name+' equal '+ '+'.join(terms),'variable rate_'+name+' equal '+ '+'.join(rates)))
    return commands


def independent(args):
    records=[];D=Decimal
    for index,(mode,remap,partial,step) in enumerate(product(MODES,('x','none'),(False,True),(1,5,9))):
        s=replace(sample(mode,True),step=step);p,_=control(s,mode,remap,partial,.004,12);p=replace(p,start_step=0);actual=p.response(s,.004).state
        with localcontext() as context:
            context.prec=100;old=list(map(D,s.cell.lengths));oldtilts=list(map(D,s.cell.tilts));lengths=old.copy();tilts=oldtilts.copy();volume=old[0]*old[1]*old[2]
            for names,rows,values in (('xyz',p.axial,lengths),(('xy','xz','yz'),p.tilt,tilts)):
                for name,coefficients in rows:values[names.index(name)]+=sum(D(c)*(D(step)*D(.004))**i for i,c in enumerate(coefficients,1))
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
        if error>3e-15:raise AssertionError('100-digit polynomial affine map')
        records.append(dict(case=index,step=step,remap=remap,partial=partial,decimal_error=error))
    s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)),step=1);p=CellPolynomial.from_state(s,axial=(('x',(0.,1e300)),),remap='none',start_step=0);actual=p.response(s,1e-300).state.positions[0][0]
    with localcontext() as context:
        context.prec=100;expected=float(D(1e300)*D(1e-300)**2/2)
    relative=abs(actual/expected-1.)
    if relative>3e-15 or actual<=0:raise AssertionError('finite dimensional polynomial displacement')
    records.append(dict(case='finite dimensional small time',relative_error=relative,shift=actual));return records



def main():
    if len(set(MODES))!=len(CONFIGS):raise AssertionError('each source control requires a distinct selector')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args,MODES,control_factory=control,source_preamble=source_variables);analytic=independent(args);s=sample(MODES[-1],False);p=CellPolynomial.from_state(s,axial=(('x',(.2,-.1,.03)),),tilt=(('xy',(.1,-.02)),),volume_axes=('y','z'),particles=(0,1));native=native_controls(args,control=p);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()
