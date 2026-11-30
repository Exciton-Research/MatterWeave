#!/usr/bin/env python3
"""Frozen engineering strain and endpoint helpers against source deform trajectories."""

import argparse
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from matterweave import CellDeformation,Cell
from benchmarks.cell_deformation import matched,native_controls
from tests.test_berendsen_pressure import system


MODES=(
    ((('x','erate',.02),),()),
    ((('x','erate',.02),('y','erate',-.01),('z','erate',.005)),()),
    ((),(('xy','erate',.015),)),
    ((),(('xy','erate',.015),('xz','erate',-.007),('yz','erate',.01))),
    ((('x','erate',.02),('z','trate',-.02)),(('xy','erate',.015),('yz','vel',-.03))),
    ((('x','vel',.2),('y','trate',-.01)),(('xz','erate',-.007),('yz','erate',.01))))
ENDPOINT=((('x','vel',.2),('z','vel',-.2)),(('xy','vel',.07),('yz','vel',-.03)))


def target_control(s,mode,remap,partial,dt,steps):
    duration=dt*steps;lengths=(s.cell.lengths[0]+.2*duration,s.cell.lengths[1],s.cell.lengths[2]-.2*duration);tilts=(s.cell.tilts[0]+.07*duration,s.cell.tilts[1],s.cell.tilts[2]-.03*duration);target=Cell(lengths,tilts,s.cell.periodic);p=CellDeformation.to_cell(s,target,duration,remap=remap,particles=(0,1) if partial else None);commands=[]
    for name,first,last in zip('xyz',s.cell.lengths,target.lengths):
        if first!=last:commands.append(name+' final '+format((first-last)/2,'.17g')+' '+format((first+last)/2,'.17g'))
    for name,first,last in zip(('xy','xz','yz'),s.cell.tilts,target.tilts):
        if first!=last:commands.append(name+' final '+format(last,'.17g'))
    return p,' '.join(commands)


def oracle(s,p,dt):
    with localcontext() as context:
        context.prec=100;D=Decimal;old=list(map(D,s.cell.lengths));tilt=list(map(D,s.cell.tilts));new=old.copy();shear=tilt.copy()
        for name,mode,rate in p.axial_rates:
            i='xyz'.index(name);increment=D(rate)*D(dt)*(D(p.reference_lengths[i]) if mode=='erate' else 1);new[i]=old[i]*(D(rate)*D(dt)).exp() if mode=='trate' else old[i]+increment
        for name,mode,rate in p.tilt_rates:
            i=('xy','xz','yz').index(name);increment=D(rate)*D(dt)*(D(p.reference_lengths[1 if name=='xy' else 2]) if mode=='erate' else 1);shear[i]=tilt[i]*(D(rate)*D(dt)).exp() if mode=='trate' else tilt[i]+increment
        positions=[];chosen=set(s.ids if p.particles is None else p.particles)
        for pid,row in zip(s.ids,s.positions):
            x,y,z=map(D,row)
            if p.remap=='x' and pid in chosen:
                fz=z/old[2];fy=(y-tilt[2]*fz)/old[1];fx=(x-tilt[0]*fy-tilt[1]*fz)/old[0];value=(fx*new[0]+fy*shear[0]+fz*shear[1],fy*new[1]+fz*shear[2],fz*new[2])
            else:value=tuple(a+(b-c)/2 for a,b,c in zip((x,y,z),new,old))
            positions.append(tuple(map(float,value)))
        return positions,tuple(map(float,new+shear))


def independent(args):
    records=[];s=system()
    for index,(mode,remap,partial) in enumerate(product(MODES,('x','none'),(False,True))):
        p=CellDeformation.from_state(s,*mode,remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.004).state;positions,cell=oracle(s,p,.004);error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-cell))))
        if error>3e-15:raise AssertionError('engineering rate 100-digit map')
        records.append(dict(case=index,decimal_error=error))
    target=Cell((8.1,8.9,10.2),(.3,-.2,.1))
    for remap,partial in product(('x','none'),(False,True)):
        p=CellDeformation.to_cell(s,target,.25,remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.25).state;positions,cell=oracle(s,p,.25);error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-cell))))
        if error>3e-15:raise AssertionError('endpoint 100-digit map')
        records.append(dict(case='endpoint-'+str((remap,partial)),decimal_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);first=matched(SimpleNamespace(lmp=args.lmp,out=args.out/'engineering'),MODES);second=matched(SimpleNamespace(lmp=args.lmp,out=args.out/'endpoints'),(ENDPOINT,),control_factory=target_control)
    for row in first:row['case']='engineering/'+row['case']
    for row in second:row['case']='endpoints/'+row['case']
    source=first+second;analytic=independent(args);p=CellDeformation.from_state(system(),axial_rates=(('x','erate',.02),('z','trate',-.02)),tilt_rates=(('xy','erate',.015),('yz','erate',-.007)),particles=(0,1));native=native_controls(args,control=p);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()
