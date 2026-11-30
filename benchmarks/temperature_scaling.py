"""Bias-preserving temperature rescaling against source and literal equations."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,temperature_rescaling,ramp_velocity_bias
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.native_physics import write_data as write_full
from tests.test_temperature_scaling import system,oracle


def compare(args,label,s,target,*,mode='lab',ids=None,extra=None,constraints=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)))
    if constraints:write_full(root/'system.data',s,dict(bonds=((0,1,1),(2,3,1))));style='full'
    else:style=write_data(root/'system.data',s)
    selected=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in selected);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group];options=dict(ids=ids,extra_dof=extra,constraint_dof=2 if constraints else 0)
    if style not in ('atomic','full'):commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if constraints:commands += ['bond_style harmonic','bond_coeff 1 0 1','fix locks all shake 1e-8 100 0 b 1']
    kind='temp'
    if mode=='com':kind='temp/com';options['remove_com']=True
    elif mode.startswith('partial'):
        axes=(1,0,1) if mode=='partial-xz' else (0,1,0);kind='temp/partial '+' '.join(map(str,axes));options['axes']=axes
    elif mode=='ramp':kind='temp/ramp vx -.1 .2 y 1 4 units box';options['bias']=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.))
    commands += ['compute measure selected '+kind]
    if extra is not None:commands += [f'compute_modify measure extra/dof {extra}']
    extra_fields=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';dump=' id vx vy vz'+extra_fields+' modify sort id format float %.17g';commands += ['thermo_style custom step c_measure '+' '.join(f'c_measure[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 0','write_dump all custom before.dump'+dump,f'velocity selected scale {target:.17g} temp measure bias '+('no' if mode=='lab' else 'yes'),'run 0','write_dump all custom after.dump'+dump];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        parts=line.split()
        if parts and parts[0]=='Step':reading=True
        elif parts and parts[0]=='Loop':reading=False
        elif reading and len(parts)==8 and parts[0]=='0':rows.append(tuple(map(float,parts)))
    if len(rows)!=2:raise AssertionError('expected before/after source temperature frames')
    frames=[]
    for name in ('before.dump','after.dump'):
        lines=(root/name).read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));frames.append(np.array([list(map(float,row.split())) for row in lines[start+1:start+1+len(s.ids)]]))
    result=temperature_rescaling(s,target,**options);record=dict(case=label,frames=2)
    if audit:
        source=float(rows[1][1]);native=result.after.temperature
        if np.isfinite(source) and source!=0.:raise AssertionError('expected source temperature-ratio range loss')
        if abs(native/target-1)>8e-16:raise AssertionError('native finite temperature ratio')
        record.update(source_temperature=str(source),native_temperature=native,native_factor=result.factor,reason='source target/current ratio overflows or underflows before its finite square root')
    else:
        velocity_error=max(float(np.max(abs(frame[:,1:4]-expected))) for frame,expected in zip(frames,(s.velocities,result.state.velocities)));expected=np.array([(r.temperature,*r.tensor) for r in (result.before,result.after)]);moment_error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))))
        if not np.isfinite(velocity_error+moment_error) or max(velocity_error,moment_error)>3e-12:raise AssertionError((label,velocity_error,moment_error,rows,result))
        record.update(max_velocity_error=velocity_error,max_scaled_moment_error=moment_error)
    if extra_fields and not np.array_equal(frames[0][:,4:],frames[1][:,4:]):raise AssertionError('source temperature scaling changed finite-particle spin')
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[str(v) if not np.isfinite(v) else v for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),masses=(1.,2.,3.,4.));ramp=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.))
    for target,axes,com,bias,ids in product((.001,.1,10.),((1,1,1),(1,0,1)),(False,True),(None,ramp),(None,(0,2))):
        expected,factor=oracle(s,target,axes,com,bias,ids);r=temperature_rescaling(s,target,ids=ids,axes=axes,remove_com=com,bias=bias);error=float(np.max(abs(np.array(r.state.velocities)-expected)));ratio_error=abs(r.factor/factor-1);target_error=abs(r.after.temperature/target-1)
        if error>5e-15 or ratio_error>6e-16 or target_error>3e-14:raise AssertionError('100-digit bias-preserving temperature scaling')
        records.append(dict(case='100-digit',target=target,axes=axes,remove_com=com,bias=bias is not None,ids=ids,max_absolute_error=error,rescale_relative_error=ratio_error,target_relative_error=target_error))
    for speed,target in ((1e-100,2e200),(1e100,2e-200)):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((speed,)*3,)*2);r=temperature_rescaling(s,target);error=abs(r.after.temperature/target-1)
        if error>6e-16:raise AssertionError('finite square root of extreme temperature ratio')
        records.append(dict(case='extreme-temperature-ratio',target=target,factor=r.factor,target_relative_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(temperature_rescaling(current,.1,ids=ids,axes=axes,remove_com=com,bias=ramp_velocity_bias(current,'x',(-.1,.2),'y',(1.,4.)))) for ids,axes,com in ((None,(1,1,1),False),((0,2),(1,0,1),True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('temperature correction after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=replace(system(),masses=(1.,2.,3.,4.));modes=('lab','com','partial-xz','partial-y','ramp')
    for shape,geometry,group,extra,target,mode in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half'),(None,0.),(0.,.001,.1,10.),modes):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'{shape}-{geometry}-{group}-extra{extra}-target{target}-{mode}',s,target,mode=mode,ids=ids,extra=extra))
    for mode in modes[:4]:records.append(compare(args,'shake-'+mode,base,.1,mode=mode,constraints=True))
    for speed,target in ((1e-100,2e200),(1e100,2e-200)):
        s=State((0,1),(1.,1.),((2.,2.,2.),(3.,3.,3.)),((speed,)*3,)*2,Cell((8.,)*3));audits.append(compare(args,'audit-ratio-'+str(target),s,target,audit=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
