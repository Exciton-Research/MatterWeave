#!/usr/bin/env python3
"""Source volume-preserving deformation, reference aspect ratios and exact restart."""

import argparse
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import CellDeformation
from benchmarks.cell_deformation import matched,native_controls
from tests.test_berendsen_pressure import system


CONFIGS=(
    (((('x','vel',.2),),()),('y','z')),
    (((('x','trate',.02),),(('xy','erate',.015),)),('y','z')),
    (((('x','erate',.02),('y','vel',-.1)),()),('z',)),
    (((('x','trate',.02),('z','erate',.01)),(('xz','vel',-.03),)),('y',)),
    (((('y','erate',-.01),('z','trate',.01)),()),('x',)),
    (((('y','trate',.021),),()),('x','z')),
    (((('z','trate',.013),),()),('x','y')))
MODES=tuple(mode for mode,_ in CONFIGS)


def control(s,mode,remap,partial,dt,steps):
    axes=next(axes for candidate,axes in CONFIGS if candidate==mode);p=CellDeformation.from_state(s,*mode,volume_axes=axes,remap=remap,particles=(0,1) if partial else None);commands=' '.join(name+' '+style+' '+str(rate) for name,style,rate in (*p.axial_rates,*p.tilt_rates))+' '+' '.join(axis+' volume' for axis in axes);return p,commands


def independent(args):
    records=[];s=system();D=Decimal
    for index,((mode,axes),remap,partial) in enumerate(product(CONFIGS,('x','none'),(False,True))):
        p=CellDeformation.from_state(s,*mode,volume_axes=axes,remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.004).state
        with localcontext() as context:
            context.prec=100;old=list(map(D,s.cell.lengths));lengths=old.copy();tilts=list(map(D,s.cell.tilts));volume=old[0]*old[1]*old[2]
            for name,style,rate in p.axial_rates:
                i='xyz'.index(name);increment=D(rate)*D(.004)*(D(p.reference_lengths[i]) if style=='erate' else 1);lengths[i]=old[i]*(D(rate)*D(.004)).exp() if style=='trate' else old[i]+increment
            free=['xyz'.index(a) for a in axes];other=D(1)
            for i in range(3):
                if i not in free:other*=lengths[i]
            if len(free)==1:lengths[free[0]]=volume/other
            else:
                scale=(volume/(other*old[free[0]]*old[free[1]])).sqrt()
                for i in free:lengths[i]=old[i]*scale
            for name,style,rate in p.tilt_rates:
                i=('xy','xz','yz').index(name);tilts[i]+=D(rate)*D(.004)*(D(p.reference_lengths[1 if name=='xy' else 2]) if style=='erate' else 1)
            positions=[];selected=set(s.ids if p.particles is None else p.particles)
            for pid,row in zip(s.ids,s.positions):
                x,y,z=map(D,row)
                if remap=='x' and pid in selected:
                    fx,fy,fz=(v/l for v,l in zip((x,y,z),old));position=(fx*lengths[0]+fy*tilts[0]+fz*tilts[1],fy*lengths[1]+fz*tilts[2],fz*lengths[2])
                else:position=tuple(a+(b-c)/2 for a,b,c in zip((x,y,z),lengths,old))
                positions.append(tuple(map(float,position)))
        error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-tuple(map(float,lengths+tilts))))));relative=abs(actual.cell.volume/s.cell.volume-1.)
        if error>3e-15 or relative>3e-15:raise AssertionError('100-digit volume-preserving affine map')
        records.append(dict(case=index,volume_axes=axes,remap=remap,partial=partial,decimal_error=error,relative_volume_error=relative))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args,MODES,control_factory=control);analytic=independent(args);p=CellDeformation.from_state(system(),axial_rates=(('x','trate',.02),),tilt_rates=(('xy','erate',.015),),volume_axes=('y','z'),particles=(0,1));native=native_controls(args,control=p);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()
