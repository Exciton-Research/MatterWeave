"""Selected kinetic tensors and temperature normalization against source."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,kinetic_analysis
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.native_physics import write_data as write_full
from tests.test_kinetic_analysis import oracle,system


def compare(args,label,s,*,mode='temp',axes=None,ids=None,extra=None,dimension=3,constraints=False,audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)))
    if constraints:
        write_full(root/'system.data',s,dict(bonds=((0,1,1),(2,3,1))));style='full'
    else:style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines];(root/'system.data').write_text('\n'.join(lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';kind='temp/com' if mode=='com' else 'temp/partial '+' '.join(map(str,axes)) if axes is not None else 'temp';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if constraints:commands += ['bond_style harmonic','bond_coeff 1 0 1','fix locks all shake 1e-8 100 0 b 1']
    commands += ['compute kinetic selected '+kind]
    if extra is not None:commands += [f'compute_modify kinetic extra/dof {extra}']
    commands += ['thermo_style custom step c_kinetic '+' '.join(f'c_kinetic[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        values=line.split()
        if values and values[0]=='Step':reading=True
        elif values and values[0]=='Loop':reading=False
        elif reading and len(values)==8 and values[0] in ('0','1'):rows.append(tuple(map(float,values)))
    if len(rows)!=2:raise AssertionError('expected two source kinetic frames')
    result=kinetic_analysis(s,ids=ids,axes=axes,remove_com=mode=='com',extra_dof=extra,dimension=dimension,constraint_dof=2 if constraints else 0);expected=np.array((result.temperature,*result.tensor));error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))));record=dict(case=label,frames=len(rows),degrees_of_freedom=result.degrees_of_freedom)
    if audit:
        tensor_error=float(np.max(abs(np.array(rows)[:,2:]-result.tensor)/np.maximum(abs(np.array(result.tensor)),np.finfo(float).tiny)));temperature_ratio=rows[0][1]/result.temperature
        if tensor_error>1e-15 or temperature_ratio==1.:raise AssertionError('source scalar intermediate range audit')
        record.update(reason=audit,tensor_relative_error=tensor_error,source_temperature=str(rows[0][1]),native_temperature=result.temperature)
    else:
        if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,rows,result))
        record['max_scaled_error']=error
    (root/'source.json').write_text(json.dumps([[str(v) if not np.isfinite(v) else v for v in row] for row in rows],indent=2)+'\n');(root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(59);records=[]
    for case in range(12):
        s=State(range(7),tuple(rng.uniform(.5,4) for i in range(7)),((0.,)*3,)*7,tuple(tuple(rng.uniform(-2,2) for k in range(3)) for i in range(7)));bias=tuple(tuple(rng.uniform(-.3,.3) for k in range(3)) for i in range(7))
        for axes,com,ids in product(((1,1,1),(1,0,1),(0,1,0)),(False,True),(None,(0,2,5))):
            result=kinetic_analysis(s,ids=ids,axes=axes,remove_com=com,bias=bias);expected=oracle(s,ids,axes,com,bias);error=max(abs(a-b) for a,b in zip(result.tensor,expected))
            if error>8e-15:raise AssertionError('100-digit biased kinetic tensor')
            records.append(dict(case=case,axes=axes,remove_com=com,ids=ids,max_absolute_error=error))
    s=State((7,9),(1.,3.),((0.,)*3,)*2,((1.,2.,3.),(-1.,0.,1.)));r=kinetic_analysis(s);error=max(abs(a-b) for a,b in zip(r.tensor,(4.,4.,12.,2.,0.,6.)))
    if error or r.energy!=10. or r.degrees_of_freedom!=3.:raise AssertionError('closed kinetic tensor and energy factor')
    records.append(dict(case='closed-two-mass-tensor',max_absolute_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return [asdict(kinetic_analysis(current,ids=ids,axes=axes,remove_com=com)) for ids,axes,com in product((None,(0,2)),((1,1,1),(1,0,1)),(False,True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('kinetic analysis after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=replace(system(),masses=(1.,2.,3.,4.));modes=(('temp',None),('com',None))+tuple(('partial',axes) for axes in product((0,1),repeat=3))
    for shape,geometry,(mode,axes),group,extra in product(('point','sphere','body','mixed'),('orthogonal','skew'),modes,('all','half','single','empty'),(None,0.)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base;s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{mode}-{axes}-{group}-extra{extra}',s,mode=mode,axes=axes,ids=ids,extra=extra))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,9.,1.)))
    for (mode,axes),group in product((('temp',None),('com',None),('partial',(1,0,0)),('partial',(0,1,0)),('partial',(0,0,0))),('all','half','empty')):
        records.append(compare(args,f'planar-{mode}-{axes}-{group}',planar,mode=mode,axes=axes,ids=None if group=='all' else planar.ids[::2] if group=='half' else (),dimension=2))
    for mode,axes in (('temp',None),('com',None),('partial',(1,0,1)),('partial',(0,1,0))):records.append(compare(args,f'shake-{mode}-{axes}',base,mode=mode,axes=axes,constraints=True))
    for mass,speed in ((1e-200,1e200),(1e200,1e-200)):
        s=State((0,1),(mass,)*2,((2.,2.,2.),(3.,3.,3.)),((speed,)*3,)*2,Cell((10.,)*3));audits.append(compare(args,f'audit-intermediate-{mass}-{speed}',s,audit='source scalar squares velocities before applying masses'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
