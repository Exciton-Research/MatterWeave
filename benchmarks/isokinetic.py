#!/usr/bin/env python3
"""Gaussian isokinetic source flow, analytic turns, captured shell and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import IsokineticIntegrator,isokinetic_target,State,Cell,Morse,ParticleSprings,UniformField,ViscousDrag
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


FORCE=(.03,-.02,.01)


def source_control(args,kind,skew,dt,mass_scale):
    tag='-'.join(map(str,(kind,int(skew),dt,mass_scale)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);reference=sample(skew);reference=replace(reference,masses=tuple(mass_scale*m for m in reference.masses));state=reference;commands=source_setup(reference,root);models=[]
    if kind in ('morse','drag'):commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='field':models.append(UniformField(force=FORCE));commands+=['fix field all addforce '+' '.join(map(str,FORCE)),'fix_modify field energy yes virial no']
    if kind=='spring':
        models.append(ParticleSprings.from_state(reference,stiffness=.7));state=replace(reference,positions=tuple((x+.05,y-.03,z+.02) for x,y,z in reference.positions));commands+=['fix springs all spring/self .7','fix_modify springs energy yes','displace_atoms all move .05 -.03 .02 units box']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    model=IsokineticIntegrator();commands+=['fix evolve all nvk','timestep '+str(dt),'thermo 1','thermo_style custom step pe ke press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(6)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('NVK source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),max(abs(frame.pressure_tensor.scalar-row[3]),np.max(abs(np.asarray(frame.pressure_tensor)-row[4:])))))
    if not np.isfinite(maximum).all() or max(maximum)>8e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),target=isokinetic_target(native[0]),max_native_kinetic_drift=max(abs(f.kinetic_energy-isokinetic_target(f)) for f in native),exact_kinetic_shell_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent(args):
    records=[]
    for index,kind in product(range(12),('field','spring')):
        dt=.001*(index+1);reference=State((0,1),(1.+index,2.+index),((1.,2.,3.),(3.,2.,1.)),((.1,-.2,.3),(-.2,.1,.4)),Cell((8.,)*3));state=replace(reference,positions=tuple((x+.05,y-.03,z+.02) for x,y,z in reference.positions)) if kind=='spring' else reference;models=[UniformField(force=FORCE)] if kind=='field' else [ParticleSprings.from_state(reference,stiffness=.7)];native=motion(state,IsokineticIntegrator(),models,dt,12);maximum=np.zeros(4)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;m=list(map(D,state.masses));v=[list(map(D,row)) for row in state.velocities];x=[list(map(D,row)) for row in state.positions];origin=[list(map(D,row)) for row in reference.positions];f=[list(map(D,FORCE)) for _ in m] if kind=='field' else [[-D(.7)*(p-r) for p,r in zip(row,old)] for row,old in zip(x,origin)];target=sum(mass*sum(value*value for value in row)/2 for mass,row in zip(m,v));h=D(dt)/2
            for frame in native[1:]:
                for half in range(2):
                    a=sum(sum(fi*vi for fi,vi in zip(force,speed)) for force,speed in zip(f,v))/(2*target);b=sum(sum(fi*fi for fi in force)/mass for force,mass in zip(f,m))/(2*target);rate=b.sqrt();positive=(h*rate).exp();negative=1/positive;cosine=(positive+negative)/2;sine=(positive-negative)/2;s=a/b*(cosine-1)+sine/rate;den=a/rate*sine+cosine;v=[[(vi+s*fi/mass)/den for vi,fi in zip(speed,force)] for speed,force,mass in zip(v,f,m)]
                    if not half:
                        x=[[p+2*h*speed for p,speed in zip(row,speeds)] for row,speeds in zip(x,v)]
                        if kind=='spring':f=[[-D(.7)*(p-r) for p,r in zip(row,old)] for row,old in zip(x,origin)]
                maximum=np.maximum(maximum,(np.max(abs(np.asarray(x,dtype=float)-frame.positions)),np.max(abs(np.asarray(v,dtype=float)-frame.velocities)),np.max(abs(np.asarray(f,dtype=float)-frame.forces)),abs(float(target)-frame.kinetic_energy)))
        if max(maximum)>3e-12:raise AssertionError(('100-digit coupled Minary recurrence',index,kind,maximum))
        records.append(dict(case='decimal-'+str(index)+'-'+kind,**dict(zip(('max_position','max_velocity','max_force','max_kinetic'),map(float,maximum)))))
    for index in range(8):
        mass=.5+.2*index;speed=.3+.01*index;force=.2+.1*index;dt=.1+.1*index;state=State((0,),(mass,),((1.,2.,3.),),((speed,0.,0.),),Cell((8.,)*3));native=motion(state,IsokineticIntegrator(),[UniformField(force=(0.,force,0.))],dt,12);maximum=0.
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;rate=D(force)/(D(mass)*D(speed));position=list(map(D,state.positions[0]))
            for n,frame in enumerate(native[1:],1):
                def velocity(time):
                    e=(rate*time).exp();c=(e+1/e)/2;s=(e-1/e)/2;return D(speed)/c,D(speed)*s/c,D(0)
                middle=velocity(D(dt)*(D(n)-D('.5')));position=[p+D(dt)*v for p,v in zip(position,middle)];wanted=velocity(D(dt)*n);maximum=max(maximum,float(np.max(abs(np.asarray(position,dtype=float)-frame.positions[0]))),float(np.max(abs(np.asarray(wanted,dtype=float)-frame.velocities[0]))))
        if maximum>3e-13:raise AssertionError('closed isokinetic hyperbolic turn')
        records.append(dict(case='closed-turn-'+str(index),max_position_velocity=maximum))
    return records


def range_controls(args):
    records=[]
    for tag,mass,initial,force,dt in (('large-velocity',1e-300,(1e300,0.,0.),(0.,1.,0.),1e-300),('tiny-force',1.,(.3,0.,0.),(0.,1e-200,0.),.01),('strong-turn',1.,(.3,0.,0.),(0.,100.,0.),1.),('almost-antialigned',1.,(-.3,1e-150,0.),(100.,0.,0.),1.)):
        state=State((0,),(mass,),((0.,)*3,),(initial,),Cell((8.,)*3));native=motion(state,IsokineticIntegrator(),[UniformField(force=force)],dt,1);maximum=0.
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;v=list(map(D,initial));m=D(mass);target=m*sum(value*value for value in v)/2;f=list(map(D,force));rate=(sum(value*value for value in f)/(2*target*m)).sqrt();projection=sum(a*b for a,b in zip(f,v))/(2*target*rate);e=(D(dt)*rate).exp();c=(e+1/e)/2;s=(e-1/e)/2;den=c+projection*s;time=(projection*(c-1)+s)/rate;wanted=[(value+time*fi/m)/den for value,fi in zip(v,f)]
            for a,b in zip(wanted,native[-1].velocities[0]):maximum=max(maximum,abs(float(a)/b-1) if a and b else abs(float(a)-b))
        if maximum>2e-11:raise AssertionError(('500-digit isokinetic range',tag,maximum,native[-1].velocities))
        continuation(args.out/(tag+'.npz'),native,mid=0);records.append(dict(case=tag,frames=len(native),max_scaled_velocity=maximum,target=isokinetic_target(native[0]),exact_kinetic_shell_checkpoint=True))
    return records


def source_audits(args):
    records=[]
    for tag,velocity,force,dt in (('source-zero-force',(.3,0.,0.),(0.,)*3,.01),('source-parallel-overflow',(.3,0.,0.),(.3,0.,0.),1e5),('source-antialigned-cancellation',(-.3,1e-150,0.),(100.,0.,0.),1.)):
        root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=State((0,),(1.,),((0.,)*3,),(velocity,),Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,force)),'fix_modify field energy yes virial no','fix evolve all nvk','timestep '+str(dt),'thermo 1','thermo_style custom step pe ke','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr);raw=dump_rows(root/'owners.dump',1) if (root/'owners.dump').exists() else [];invalid=completed.returncode!=0 or len(raw)<2 or not np.isfinite(raw[-1]).all()
        if not invalid:raise AssertionError(('expected actual source NVK range failure',tag))
        native=motion(state,IsokineticIntegrator(),[UniformField(force=force)],dt,1);continuation(root/'phase.npz',native,mid=0)
        if not np.isfinite(native[-1].velocities).all():raise AssertionError('finite native isokinetic audit')
        reason={'source-zero-force':'source divides by zero when the total force norm is zero; native uses identity flow','source-parallel-overflow':'source overflows hyperbolic coefficients for an exactly collinear force; native uses its exact stationary velocity','source-antialigned-cancellation':'source subtracts nearly equal hyperbolic terms for an almost opposite force; native retains the small transverse direction'}[tag];records.append(dict(case=tag,source_exit_code=completed.returncode,source_dump_frames=len(raw),native_velocity=native[-1].velocities.tolist(),target=isokinetic_target(native[-1]),reason=reason,frames=len(native),exact_kinetic_shell_checkpoint=True))
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,ChargeDynamics,ChargeEquilibration,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[]
    for skew,kind in product((False,True),('spring','drag','active','charge')):
        state=sample(skew);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        frames=motion(state,IsokineticIntegrator(),models,.001,12);root=args.out/('native-'+str(skew)+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);error=max(abs(f.kinetic_energy-isokinetic_target(f)) for f in frames)
        if error>1e-13:raise AssertionError('isokinetic nuclear energy with native forces and charges')
        records.append(dict(case=root.name,frames=len(frames),max_kinetic_error=error,exact_kinetic_shell_checkpoint=True))
    for new_segment in (False,True):
        root=args.out/('protocol-new-segment' if new_segment else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);state=sample();model=IsokineticIntegrator();stages=[dict(name='first',steps=5)]
        if new_segment:stages.append(dict(name='coast',steps=3,integrator=None))
        stages.append(dict(name='second',steps=7,dt=.002,integrator=IsokineticIntegrator(max_atoms=16).to_dict()));payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(UniformField(force=FORCE))],integrator=model.to_dict(),dt=.001,stages=stages),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',frames,mid=7,protocol=True);first_target=json.loads(frames[0].integrator_state)['target'];last_phase=json.loads(frames[-1].integrator_state)
        if new_segment:
            if last_phase['steps']!=7 or last_phase['target']==first_target:raise AssertionError('isokinetic new segment captures its changed nuclear kinetic energy')
        elif last_phase['steps']!=12 or last_phase['target']!=first_target:raise AssertionError('isokinetic stage carries its original shell')
        records.append(dict(case=root.name,frames=len(frames),deleted_input=True,new_segment=new_segment,exact_kinetic_shell_checkpoint=True))
    return records


def source_protocol_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-timestep-protocol';root.mkdir(parents=True,exist_ok=True);state=sample();commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,FORCE)),'fix_modify field energy yes virial no','fix evolve all nvk','timestep .001','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 5','timestep .002','run 7'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',4);lines=(root/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];source=dict(zip(steps,raw));model=IsokineticIntegrator();payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(UniformField(force=FORCE))],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));maximum=np.zeros(3)
    for frame in frames:
        owners=source[frame.step];maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10]))))
    if max(maximum)>3e-12:raise AssertionError('source isokinetic protocol with changed dt')
    for index in (3,5,6,8):
        path=root/('phase-'+str(index)+'.npz');save_checkpoint(path,frames[index]);tail=list(restart(path,steps=None,pressure=True))
        if len(tail)!=len(frames[index:]):raise AssertionError('isokinetic protocol continuation count')
        for a,b in zip(tail,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state and a.pressure_tensor==b.pressure_tensor
    return dict(case=root.name,max_position=float(maximum[0]),max_velocity=float(maximum[1]),max_force=float(maximum[2]),steps=12,deleted_input=True,exact_protocol_checkpoints=4)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product(('field','morse','spring','drag'),(False,True),(.0001,.001,.01,.03),(1.,2.,3.))];checks=independent(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);protocol=source_protocol_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol=protocol);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(native)+len(audits)+len(ranges)+protocol['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()
