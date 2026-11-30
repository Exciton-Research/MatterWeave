#!/usr/bin/env python3
"""Constant flow, source-compatible subfamilies and explicit coupled-shear audit."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import CellFlow,State,Cell
from benchmarks.cell_deformation import matched,native_controls
from benchmarks.chunk_springs import run_source
from benchmarks.native_physics import write_data
from tests.test_berendsen_pressure import system
from tests.test_cell_flow import cell_oracle


CONFIGS=(((0.,0.,0.),(.015,0.,0.)),((0.,0.,0.),(.015,-.007,.011)),((.02,-.015,-.005),(0.,0.,0.)),((-.015,.02,.01),(0.,0.,0.)),((0.,0.,.02),(.015,0.,0.)),((0.,.02,0.),(0.,.015,0.)))
MODES=tuple(((('x','vel',float(index+1)),),()) for index in range(len(CONFIGS)))


def sample(mode,skew):
    axial,_=CONFIGS[MODES.index(mode)];s=system();tilts=(.3,-.2,0. if axial[0] else .1) if skew else (0.,)*3;return replace(s,cell=replace(s.cell,tilts=tilts))


def control(s,mode,remap,partial,dt,steps):
    axial,shear=CONFIGS[MODES.index(mode)];p=CellFlow(axial,shear,remap=remap,particles=(0,1) if partial else None);commands=' '.join(name+' trate '+str(rate) for name,rate in zip('xyz',axial))+' '+' '.join(name+' erate/rescale '+str(rate) for name,rate in zip(('xy','xz','yz'),shear));return p,commands


def independent(args):
    records=[];D=Decimal;configurations=(*CONFIGS,((.02,.02,.02),(.015,-.007,.011)),((.02,-.015,-.005),(.015,-.007,.011)))
    for index,((axial,shear),remap,partial) in enumerate(product(configurations,('x','none'),(False,True))):
        s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1)));p=CellFlow(axial,shear,remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.004).state;expected=cell_oracle(s.cell,axial,shear,.004)
        with localcontext() as context:
            context.prec=100;lx,ly,lz=map(D,s.cell.lengths);xy,xz,yz=map(D,s.cell.tilts);lengths=list(map(D,expected[:3]));tilts=list(map(D,expected[3:]));positions=[];selected=set(s.ids if p.particles is None else p.particles)
            for pid,row in zip(s.ids,s.positions):
                x,y,z=map(D,row)
                if remap=='x' and pid in selected:
                    fz=z/lz;fy=(y-yz*fz)/ly;fx=(x-xy*fy-xz*fz)/lx;position=(fx*lengths[0]+fy*tilts[0]+fz*tilts[1],fy*lengths[1]+fz*tilts[2],fz*lengths[2])
                else:position=tuple(a+(b-c)/2 for a,b,c in zip((x,y,z),lengths,(lx,ly,lz)))
                positions.append(tuple(map(float,position)))
        error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-expected))))
        if error>3e-15:raise AssertionError('independent closed-form constant flow and affine coordinates')
        records.append(dict(case=index,axial=axial,shear=shear,remap=remap,partial=partial,decimal_error=error))
    s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)));r=CellFlow((1e-300,0.,0.),remap='none').response(s,1e-300);relative=abs(r.state.positions[0][0]/5e-301-1.)
    if relative>3e-15 or r.state.positions[0][0]<=0:raise AssertionError('finite dimensional flow displacement')
    records.append(dict(case='finite dimensional tiny gradient',relative_error=relative,displacement=r.state.positions[0][0]));return records


def source_audits(args):
    records=[]
    for yz,dt in product((0.,.1),(.01,.001,.0001,.00001,.000001)):
        root=args.out/('source-audit-'+str(yz)+'-'+str(dt));root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,yz)));write_data(root/'system.data',s,{})
        commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero 3.5','pair_coeff * *','fix motion all nve','fix deformation all deform 1 x trate .2 y trate -.1 z trate -.1 xy erate/rescale .15 xz erate/rescale 0 yz erate/rescale 0 units box remap x flip no','timestep '+str(dt),'thermo 1','thermo_style custom step lx ly lz xy xz yz','thermo_modify norm no format float %.17g','run 1'];rows=run_source(args,root,commands,7);p=CellFlow((.2,-.1,-.1),(.15,0.,0.));actual=p.response(s,dt).state.cell;expected=cell_oracle(s.cell,p.axial_rates,p.shear_rates,dt);source_error=tuple(a-b for a,b in zip(rows[-1][1:],expected));native_error=max(abs(a-b) for a,b in zip(actual.lengths+actual.tilts,expected));bias=.2*.3*yz/(2*9);normalized=source_error[4]/dt
        if native_error>3e-15:raise AssertionError('constant-flow source-audit analytic oracle')
        if dt==.000001 and abs(normalized-bias)>1e-7:raise AssertionError('source first-half shear cross-term audit')
        record=dict(initial_yz=yz,dt=dt,source_cell=rows[-1][1:],analytic_cell=expected,native_cell=actual.lengths+actual.tilts,source_error=source_error,native_error=native_error,xz_source_error_per_time=normalized,predicted_extra_first_half_cross_term=bias);(root/'audit.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    return records


def main():
    if len(set(MODES))!=len(CONFIGS):raise AssertionError('each source control requires a distinct selector')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args,MODES,control_factory=control,sample_factory=sample);analytic=independent(args);native=native_controls(args,control=CellFlow((.02,-.015,-.005),(.015,-.007,.011),particles=(0,1)));audits=source_audits(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native,source_equation_audits=audits);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),source_equation_audits=len(audits),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()
