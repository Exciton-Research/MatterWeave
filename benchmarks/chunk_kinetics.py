"""Chunk temperatures, COM/internal energies and empty-chunk source controls."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,chunk_kinetics,ramp_velocity_bias
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system


def compare(args,label,s,labels,*,ids=None,mode='plain',atom_dof=None,chunk_dof=0.,dimension=3,extra_chunk=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);nchunk=max(labels)+int(extra_chunk);chunks=tuple(range(1,nchunk+1))
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['variable labels atom '+'+'.join(f'{label}*(id=={i})' for i,label in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact'];options=dict(ids=ids,chunks=chunks,remove_com=mode=='com',dimension=dimension,atom_dof=atom_dof,chunk_dof=chunk_dof);bias=''
    if mode=='partial':commands += ['compute flowing selected temp/partial 1 0 '+('1' if dimension==3 else '0')];options['axes']=(1,0,dimension==3);bias=' bias flowing'
    if mode=='ramp':commands += ['compute flowing selected temp/ramp vx -.1 .2 y 1 4 units box'];options['bias']=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.),ids=ids);bias=' bias flowing'
    commands += ['compute measure selected temp/chunk labels temp kecom internal com '+('yes' if mode=='com' else 'no')+bias+(f' adof {atom_dof}' if atom_dof is not None else '')+f' cdof {chunk_dof}'];fields=['c_measure']+[f'c_measure[{k}]' for k in range(1,7)]+[f'c_measure[{j}][{k}]' for j in chunks for k in range(1,4)];commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==1+len(fields) and row[0] in ('0','1'):rows.append(tuple(map(float,row)))
    if len(rows)!=2:raise AssertionError('expected two static chunk-temperature frames')
    native=chunk_kinetics(s,labels,**options);expected=np.array((native.temperature,*native.tensor,*(v for chunk in native.chunks for v in (chunk.temperature,chunk.com_energy,chunk.internal_energy))));observed=np.array(rows)[:,1:];record=dict(case=label,frames=len(rows))
    if audit:
        mask=np.all(np.isfinite(observed),axis=0)
        if mask[0] or not np.all(mask[1:7]) or not np.all(np.isfinite(expected)):raise AssertionError('source chunk squared-velocity audit')
        error=float(np.max(abs(observed[:,mask]-expected[mask])/np.maximum(1.,abs(expected[mask]))));record['reason']='source scalar and per-chunk raw/COM squares overflow; native factored moments remain finite'
    else:error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))))
    if not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,native))
    record['max_scaled_error']=error;(root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(71)
    for case in range(20):
        masses=tuple(rng.uniform(.2,4.) for i in range(8));velocities=tuple(tuple(rng.uniform(-1.,1.) for k in range(3)) for i in range(8));labels=(1,1,1,2,2,3,3,0);s=State(range(8),masses,((0.,)*3,)*8,velocities);native=chunk_kinetics(s,labels,remove_com=True)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;expected=[]
            for label in (1,2,3):
                selected=[i for i,value in enumerate(labels) if value==label];mass=sum(D(masses[i]) for i in selected);center=tuple(sum(D(masses[i])*D(velocities[i][k]) for i in selected)/mass for k in range(3));internal=sum(D(masses[i])*(D(velocities[i][k])-center[k])**2/2 for i in selected for k in range(3));expected.append(float(internal))
        error=max(abs(chunk.internal_energy-value) for chunk,value in zip(native.chunks,expected))
        if error>2e-15:raise AssertionError('100-digit chunk internal energy')
        records.append(dict(case='100-digit-internal-'+str(case),max_absolute_error=error))
    for mass,velocity in ((1e-200,1e100),(1e200,1e-100)):
        s=State((0,1),(mass,)*2,((0.,)*3,)*2,((velocity,0.,0.),(-velocity,0.,0.)));r=chunk_kinetics(s,(1,1),remove_com=True);error=abs(r.energy-1.)
        if error>3e-16:raise AssertionError('chunk reciprocal units')
        records.append(dict(case='reciprocal-mass-velocity',mass=mass,max_absolute_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];patterns=((1,1,2,2),(0,1,2,0),(1,3,3,1))
    for shape,group,labels,mode,dof in product(('point','sphere','body','mixed'),('all','half','empty'),patterns,('plain','com','partial','ramp'),((None,0.),(2.5,.5),(3.,-1.))):
        s=shaped(base,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{group}-{labels}-{mode}-{dof}',s,labels,ids=ids,mode=mode,atom_dof=dof[0],chunk_dof=dof[1]))
    for mode in ('plain','com'):records.append(compare(args,'extra-empty-'+mode,base,(1,1,2,2),mode=mode,chunk_dof=1.,extra_chunk=True));records.append(compare(args,'negative-per-chunk-'+mode,base,(1,2,2,2),mode=mode,chunk_dof=-4.))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,mode in product(('point','sphere','body','mixed'),('all','half','empty'),('plain','com','partial','ramp')):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{group}-{mode}',s,(1,1,2,2),ids=None if group=='all' else s.ids[::2] if group=='half' else (),mode=mode,dimension=2))
    s=replace(base,masses=(1e-200,)*4,velocities=((1e200,0.,0.),)*4);audits=[compare(args,'audit-squared-velocity-overflow',s,(1,1,2,2),audit=True)];result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']))),flush=True)


if __name__=='__main__':main()
