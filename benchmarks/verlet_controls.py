#!/usr/bin/env python3
"""Force-free and displacement-limited Verlet source paths, bounds and counters."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import ForceFreeIntegrator,DisplacementLimitedIntegrator,displacement_limit_events,State,Cell,Morse,ParticleSprings,UniformField,ViscousDrag
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


FORCE=(.03,-.02,.01)


def model_for(kind,cap,selected=None):return ForceFreeIntegrator(particles=selected) if kind=='force_free' else DisplacementLimitedIntegrator(cap,particles=selected)


def source_control(args,mode,kind,skew,subset,dt,cap):
    tag='-'.join(map(str,(mode,kind,int(skew),int(subset),dt,cap)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);selected=(0,2) if subset else (0,1,2,3);model=model_for(mode,cap,selected);commands=source_setup(state,root);models=[]
    if kind=='morse':commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='field':models.append(UniformField(force=FORCE));commands+=['fix field all addforce '+' '.join(map(str,FORCE)),'fix_modify field energy yes virial no']
    if kind=='spring':models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    limited=mode=='displacement_limited';commands+=['group selected id '+' '.join(str(i+1) for i in selected),'fix evolve selected '+('nve/limit '+str(cap) if limited else 'nve/noforce'),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke '+('f_evolve ' if limited else '')+'press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,11 if limited else 10);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(6);counts=[]
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('Verlet control source frame count')
    for row,owners,frame in zip(thermo,raw,native):
        offset=1 if limited else 0;maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),max(abs(frame.pressure_tensor.scalar-row[3+offset]),np.max(abs(np.asarray(frame.pressure_tensor)-row[4+offset:])))))
        if limited:
            count=displacement_limit_events(frame);counts.append(count)
            if count!=row[3]:raise AssertionError(('source/native exact limit count',tag,frame.step,count,row[3]))
    if not np.isfinite(maximum).all() or max(maximum)>6e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),limit_counts=counts,exact_count_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent(args):
    records=[]
    for index,subset in product(range(12),(False,True)):
        state=sample();dt=.001*(index+1);selected=(0,2) if subset else None;native=motion(state,ForceFreeIntegrator(particles=selected),[UniformField(force=FORCE)],dt,12);maximum=0.
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;chosen=(0,2) if subset else range(4)
            for frame in native:
                wanted=[list(map(D,row)) for row in state.positions]
                for i in chosen:wanted[i]=[x+D(dt)*frame.step*D(v) for x,v in zip(wanted[i],state.velocities[i])]
                maximum=max(maximum,float(np.max(abs(np.asarray(wanted,dtype=float)-frame.positions))),float(np.max(abs(np.asarray(state.velocities)-frame.velocities))))
        if maximum>2e-13:raise AssertionError('closed force-free drift')
        records.append(dict(case='closed-free-'+str(index)+'-'+str(subset),max_position_velocity=maximum))
    for index,subset in product(range(12),(False,True)):
        state=sample();dt=.01+.002*index;cap=.0005+.0001*index;selected=(0,2) if subset else None;force=(10.,20.,30.);native=motion(state,DisplacementLimitedIntegrator(cap,particles=selected),[UniformField(force=force)],dt,12);maximum=np.zeros(2);counts=0
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;h=D(dt);bound=D(cap)/h;m=list(map(D,state.masses));x=[list(map(D,row)) for row in state.positions];v=[list(map(D,row)) for row in state.velocities];f=list(map(D,force));chosen=(0,2) if subset else range(4)
            for frame in native[1:]:
                for half in range(2):
                    for i in chosen:
                        candidate=[value+h*fi/(2*m[i]) for value,fi in zip(v[i],f)];speed=sum(value*value for value in candidate).sqrt()
                        if speed>bound*(1+D('1e-80')):candidate=[value*bound/speed for value in candidate];counts+=1
                        v[i]=candidate
                        if not half:x[i]=[value+h*speed for value,speed in zip(x[i],v[i])]
                maximum=np.maximum(maximum,(np.max(abs(np.asarray(x,dtype=float)-frame.positions)),np.max(abs(np.asarray(v,dtype=float)-frame.velocities))))
                if displacement_limit_events(frame)!=counts:raise AssertionError('independent exact number of active displacement limits')
        if max(maximum)>2e-13:raise AssertionError('100-digit clipped kick/drift/kick')
        records.append(dict(case='decimal-limited-'+str(index)+'-'+str(subset),limit_events=counts,max_position=float(maximum[0]),max_velocity=float(maximum[1])))
    return records


def range_controls(args):
    records=[]
    for tag,model,mass,velocity,force,dt in (('force-free-large',ForceFreeIntegrator(),1e-300,(1e300,0.,0.),(0.,1e300,0.),1e-300),('overflow-kick',DisplacementLimitedIntegrator(.1),1e-308,(0.,)*3,(1e308,0.,0.),1.),('overflow-norm',DisplacementLimitedIntegrator(.1),1e-300,(1e300,0.,0.),(0.,)*3,1e-300),('tiny-bound',DisplacementLimitedIntegrator(1e-200),1.,(1e-150,0.,0.),(0.,)*3,1.)):
        state=State((0,),(mass,),((0.,)*3,),(velocity,),Cell((8.,)*3));native=motion(state,model,[UniformField(force=force)],dt,1)
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;v=list(map(D,velocity));x=[D(0)]*3
            if isinstance(model,ForceFreeIntegrator):x=[D(dt)*value for value in v]
            else:
                bound=D(model.max_displacement)/D(dt)
                for half in range(2):
                    v=[value+D(dt)*D(fi)/(2*D(mass)) for value,fi in zip(v,force)];norm=sum(value*value for value in v).sqrt()
                    if norm>bound:v=[value*bound/norm for value in v]
                    if not half:x=[D(dt)*value for value in v]
            error=max(float(np.max(abs(np.asarray(v,dtype=float)-native[-1].velocities[0]))),float(np.max(abs(np.asarray(x,dtype=float)-native[-1].positions[0]))))
        if error>1e-14:raise AssertionError(('500-digit force-free/limited range',tag,error))
        continuation(args.out/(tag+'.npz'),native,mid=0);records.append(dict(case=tag,frames=len(native),max_absolute_position_velocity=error,limit_events=displacement_limit_events(native[-1]) if isinstance(model,DisplacementLimitedIntegrator) else None,exact_count_checkpoint=True))
    return records


def source_audits(args):
    records=[]
    for tag,mass,velocity,force,dt,cap in (('source-overflow-kick',1e-308,(0.,)*3,(1e308,0.,0.),1.,.1),('source-overflow-squares',1e-300,(1e300,0.,0.),(0.,)*3,1e-300,.1),('source-underflow-bound',1.,(1e-150,0.,0.),(0.,)*3,1.,1e-200)):
        root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=State((0,),(mass,),((0.,)*3,),(velocity,),Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,force)),'fix_modify field energy yes virial no','fix evolve all nve/limit '+str(cap),'timestep '+str(dt),'thermo 1','thermo_style custom step pe f_evolve','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr);raw=dump_rows(root/'owners.dump',1) if (root/'owners.dump').exists() else [];native=motion(state,DisplacementLimitedIntegrator(cap),[UniformField(force=force)],dt,1)
        if tag=='source-overflow-kick':
            if not (completed.returncode or len(raw)<2 or not np.isfinite(raw[-1]).all()):raise AssertionError('actual source overflowing kick produces invalid capped motion')
            reason='source kick overflows before scaling and inf*0 becomes nonfinite; native clips the complete finite-product expression'
        elif tag=='source-overflow-squares':
            if completed.returncode or len(raw)!=2 or raw[-1][0,1]<=cap*2 or abs(native[-1].positions[0,0]-cap)>1e-15:raise AssertionError('actual source squared-norm comparison loses displacement bound')
            reason='both source speed and limit squares overflow, so inf>inf is false; native retains the dimensional bound'
        else:
            if completed.returncode or len(raw)!=2 or raw[-1][0,4] or native[-1].velocities[0,0]<=0:raise AssertionError('actual source squared-limit underflow loses positive speed')
            reason='source squares a tiny positive speed bound to zero; native retains its representable velocity'
        continuation(root/'phase.npz',native,mid=0);records.append(dict(case=tag,source_exit_code=completed.returncode,source_dump_frames=len(raw),native_position=native[-1].positions.tolist(),native_velocity=native[-1].velocities.tolist(),limit_events=displacement_limit_events(native[-1]),reason=reason,frames=len(native),exact_count_checkpoint=True))
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,ChargeDynamics,ChargeEquilibration,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[]
    for mode,kind in product(('force_free','displacement_limited'),('spring','drag','active','charge')):
        state=sample(True);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,model_for(mode,.000031),models,.001,12);root=args.out/('native-'+mode+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_count_checkpoint=True))
    for mode,new_segment in product(('force_free','displacement_limited'),(False,True)):
        state=sample();root=args.out/('protocol-'+mode+'-'+str(new_segment));root.mkdir(parents=True,exist_ok=True);model=model_for(mode,.000031);stages=[dict(name='first',steps=5)]
        if new_segment:stages.append(dict(name='coast',steps=3,integrator=None))
        second=replace(model,max_atoms=16)
        if mode=='displacement_limited':second=replace(second,max_displacement=.000097)
        stages.append(dict(name='second',steps=7,dt=.002,integrator=second.to_dict()));payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(UniformField(force=FORCE))],integrator=model.to_dict(),dt=.001,stages=stages),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True)
        if json.loads(native[-1].integrator_state)['steps']!=(7 if new_segment else 12):raise AssertionError('Verlet continuation segment progress')
        records.append(dict(case=root.name,frames=len(native),deleted_input=True,new_segment=new_segment,exact_count_checkpoint=True))
    return records


def source_protocol_control(args,mode):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/('source-timestep-protocol-'+mode);root.mkdir(parents=True,exist_ok=True);state=sample();limited=mode=='displacement_limited';cap=.000031;commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,FORCE)),'fix_modify field energy yes virial no','fix evolve all '+('nve/limit '+str(cap) if limited else 'nve/noforce'),'timestep .001','thermo 1','thermo_style custom step pe'+(' f_evolve' if limited else ''),'thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 5','timestep .002','run 7'];thermo=run_source(args,root,commands,3 if limited else 2);raw=dump_rows(root/'owners.dump',4);lines=(root/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];source=dict(zip(steps,raw));model=model_for(mode,cap);payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(UniformField(force=FORCE))],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));maximum=np.zeros(3);source_counts=[];offset=0
    if len(thermo)!=len(native):raise AssertionError('Verlet source two-run thermo count')
    for index,(row,frame) in enumerate(zip(thermo,native)):
        owners=source[frame.step];maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10]))))
        if limited:
            if index and row[0]==thermo[index-1][0]:offset=source_counts[-1]
            count=int(row[2])+offset;source_counts.append(count)
            if displacement_limit_events(frame)!=count:raise AssertionError('Verlet source per-run counters translated to continued segment')
    if max(maximum)>3e-12:raise AssertionError('source Verlet protocol changed dt')
    for index in (3,5,6,8):
        path=root/('phase-'+str(index)+'.npz');save_checkpoint(path,native[index]);tail=list(restart(path,steps=None,pressure=True))
        if len(tail)!=len(native[index:]):raise AssertionError('Verlet protocol continuation count')
        for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state and a.pressure_tensor==b.pressure_tensor
    return dict(case=root.name,max_position=float(maximum[0]),max_velocity=float(maximum[1]),max_force=float(maximum[2]),source_counts_with_run_reset_offsets=source_counts,steps=12,deleted_input=True,exact_protocol_checkpoints=4)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values,None) for values in product(('force_free',),('free','field','morse','spring'),(False,True),(False,True),(.001,.01))];source += [source_control(args,*values) for values in product(('displacement_limited',),('free','field','morse','spring'),(False,True),(False,True),(.001,.01),(.000031,.000097))];checks=independent(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);protocol=[source_protocol_control(args,mode) for mode in ('force_free','displacement_limited')];result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,native_controls=native,source_audits=audits,range_controls=ranges,source_protocols=protocol);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(native)+len(audits)+len(ranges)+sum(row['exact_protocol_checkpoints'] for row in protocol))),flush=True)


if __name__=='__main__':main()
