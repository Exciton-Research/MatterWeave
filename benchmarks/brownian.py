#!/usr/bin/env python3
"""Embedded point Brownian drift, source laws, free diffusion and exact noise restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import BrownianIntegrator,State,Cell,Morse,UniformField,ParticleSprings,SelfPropulsion
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows


FORCE=(.01,-.02,.03)


def continuation(path,frames,mid=4,protocol=False):
    save_checkpoint(path,frames[mid]);tail=list(restart(path,steps=None if protocol else frames[-1].step-frames[mid].step,pressure=True));expected=frames[mid:]
    if len(tail)!=len(expected):raise AssertionError('Brownian continuation count')
    for a,b in zip(tail,expected):
        for field in ('positions','velocities','forces','charges','charge_velocities','semiaxes','quaternions','angular_momenta','torques'):
            if getattr(b,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if any(getattr(a,k)!=getattr(b,k) for k in ('potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','integrator_state','extended_energy','charge_kinetic_energy','protocol_state')):raise AssertionError('complete Brownian physical/random continuation')


def sample(cell,mass_scale=1.):
    return State((0,1,2),tuple(mass_scale*x for x in (1.,2.,3.)),((1.,2.,3.),(2.2,2.3,3.2),(3.5,2.4,3.3)),((.1,-.05,.02),(-.2,.04,-.03),(.03,.02,-.04)),cell,types=(1,2,3))


def compare(args,kind,skew,subset,friction,dt,mass_scale):
    tag='-'.join(map(str,(kind,int(skew),int(subset),friction,dt,mass_scale)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);cell=Cell((8.,)*3,(.3,-.2,.1) if skew else (0.,)*3);reference=sample(cell,mass_scale);state=reference;write_data(root/'system.data',reference,{});selected=(0,2) if subset else None;integrator=BrownianIntegrator(1.,friction,271828,distribution='none',particles=selected);commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','group selected id '+('1 3' if subset else '1 2 3')]
    if kind=='morse':models=[Morse(depth=.4,alpha=1.3,length=1.1,cutoff=1.8)];commands+=['pair_style morse 1.8','pair_coeff * * .4 1.3 1.1']
    else:
        models=[UniformField(force=FORCE)];commands+=['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,FORCE)),'fix_modify field energy yes virial no']
        if kind=='spring':
            models.insert(0,ParticleSprings.from_state(reference,stiffness=.7));state=replace(reference,positions=tuple((x+.05,y-.03,z+.02) for x,y,z in reference.positions));commands+=['fix tether all spring/self .7','fix_modify tether energy yes','displace_atoms all move .05 -.03 .02 units box']
        else:models.append(SelfPropulsion(.01));commands+=['fix drive all propel/self velocity .01','fix_modify drive virial no']
    commands+=['fix evolve selected brownian 1 271828 gamma_t '+format(friction,'.17g')+' rng none','timestep '+format(dt,'.17g'),'thermo 1','thermo_style custom step pe press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump sample all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify sample sort id format float %.17g','run 8'];rows=run_source(args,root,commands,9);owners=dump_rows(root/'owners.dump',3);frames=list(periodic_md(state.positions,state.velocities,cell,masses=state.masses,types=state.types,potentials=models,integrator=integrator,dt=dt,steps=8,pressure=True));maximum=np.zeros(5);observations=[]
    if len(rows)!=len(frames) or len(owners)!=len(frames):raise AssertionError('source Brownian frame count')
    for row,raw,frame in zip(rows,owners,frames):
        maximum=np.maximum(maximum,(np.max(abs(frame.positions-raw[:,1:4])),np.max(abs(frame.velocities-raw[:,4:7])),np.max(abs(frame.forces-raw[:,7:10])),abs(frame.potential_energy-row[1]),max(abs(frame.pressure_tensor.scalar-row[2]),np.max(abs(np.asarray(frame.pressure_tensor)-row[3:])))));observations.append(dict(step=frame.step,positions=frame.positions.tolist(),velocities=frame.velocities.tolist(),forces=frame.forces.tolist(),potential=frame.potential_energy,pressure=frame.pressure_tensor))
    if not np.isfinite(maximum).all() or max(maximum)>4e-12:raise AssertionError(('source Brownian deterministic drift',tag,maximum))
    continuation(root/'phase.npz',frames);(root/'native.json').write_text(json.dumps(observations,indent=2)+'\n');(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=cell.lengths,tilts=cell.tilts,integrator=integrator.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');row=dict(case=tag,frames=len(frames),max_position=float(maximum[0]),max_drift_velocity=float(maximum[1]),max_force=float(maximum[2]),max_energy=float(maximum[3]),max_pressure=float(maximum[4]),exact_random_checkpoint=True);print(json.dumps(row),flush=True);return row


def deterministic_controls(args):return [compare(args,*values) for values in product(('morse','spring','active'),(False,True),(False,True),(.1,.7,3.),(.0001,.001),(1.,3.))]


def independent(args):
    records=[]
    for index in range(24):
        friction=.1+.07*index;dt=.0001*(1+index%5);stiffness=.7;force=.03;offset=.05;model=BrownianIntegrator(0.,friction,73,distribution='none');origin=State((0,),(1.+index,),((1.,2.,3.),),((.3,.2,.1),));start=replace(origin,positions=((1.+offset,2.,3.),));spring=ParticleSprings.from_state(origin,stiffness=stiffness);frames=list(periodic_md(start.positions,start.velocities,(8.,)*3,masses=start.masses,potentials=[spring,UniformField(force=(force,0.,0.))],integrator=model,dt=dt,steps=12,pressure=True))
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;delta=D(start.positions[0][0])-D(1);ratio=1-D(dt)*D(stiffness)/D(friction);equilibrium=D(force)/D(stiffness);position=float(D(1)+(delta-equilibrium)*ratio**12+equilibrium);previous=(delta-equilibrium)*ratio**11+equilibrium;velocity=float((D(force)-D(stiffness)*previous)/D(friction))
        error=max(abs(frames[-1].positions[0,0]-position),abs(frames[-1].velocities[0,0]-velocity))
        if error>3e-14:raise AssertionError('100-digit Brownian harmonic Euler solution')
        records.append(dict(case='closed-harmonic-'+str(index),max_error=error))
    for distribution,index in product(('uniform','gaussian'),range(12)):
        temperature=.01+.02*index;friction=.1+.03*index;dt=.0001*(1+index%3);seed=985+index;model=BrownianIntegrator(temperature,friction,seed,distribution=distribution);frames=list(periodic_md(((0.,0.,0.),),((.1,.2,.3),),(8.,)*3,potentials=[],integrator=model,dt=dt,steps=8));rng=Random(seed);position=[Decimal(0)]*3;maximum=0.
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;coefficient=(D(24 if distribution=='uniform' else 2)*D(temperature)/(D(friction)*D(dt))).sqrt()
            for frame in frames[1:]:
                draws=[rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.) for k in range(3)];velocity=[coefficient*D(value) for value in draws];position=[x+D(dt)*v for x,v in zip(position,velocity)];maximum=max(maximum,max(abs(float(x)-actual) for x,actual in zip(position,frame.positions[0])),max(abs(float(v)-actual)/max(1.,abs(float(v))) for v,actual in zip(velocity,frame.velocities[0])))
        if maximum>3e-14:raise AssertionError('independent 100-digit Brownian noise sequence')
        records.append(dict(case=distribution+'-decimal-'+str(index),max_position_or_scaled_velocity_error=maximum))
    return records


def noise_statistics(displacement,variance,distribution,steps):
    count=len(displacement);mean=np.mean(displacement,axis=0);second=displacement.T@displacement/count;msd=float(np.mean(np.sum(displacement*displacement,axis=1)));kurtosis=3. if distribution=='gaussian' else 3.-6./(5*steps);mean_z=float(np.max(abs(mean))/sqrt(variance/count));msd_z=abs(msd/(3*variance)-1.)/sqrt((kurtosis-1.)/(3*count));offdiag=second-np.diag(np.diag(second));cross_z=float(np.max(abs(offdiag)))/(variance/sqrt(count))
    if max(mean_z,msd_z,cross_z)>6.:raise AssertionError(('free Brownian diffusion outside six standard errors',distribution,mean_z,msd_z,cross_z))
    return dict(mean=mean.tolist(),second_moment=second.tolist(),msd=msd,expected_msd=3*variance,mean_standard_errors=mean_z,msd_standard_errors=msd_z,cross_standard_errors=cross_z)


def statistical_controls(args):
    records=[];count=2048;steps=32;dt=.001;positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));state=State(range(count),(1.,)*count,positions,((0.,)*3,)*count,Cell((12.,)*3))
    for distribution,temperature,friction in product(('uniform','gaussian'),(.05,.2),(.3,1.7)):
        tag='diffusion-'+distribution+'-'+str(temperature)+'-'+str(friction);root=args.out/tag;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',state,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','fix evolve all brownian '+str(temperature)+' 271828 gamma_t '+str(friction)+' rng '+distribution,'timestep '+str(dt),'thermo 32','thermo_style custom step pe','thermo_modify norm no','dump sample all custom 32 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify sample sort id format float %.17g','run 32'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count);model=BrownianIntegrator(temperature,friction,271828,distribution=distribution);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=[],integrator=model,dt=dt,steps=steps,pressure=True));variance=2*temperature*steps*dt/friction;actual=noise_statistics(frames[-1].positions-np.asarray(positions),variance,distribution,steps);reference=noise_statistics(source[-1][:,1:4]-np.asarray(positions),variance,distribution,steps);continuation(root/'phase.npz',frames,mid=16);row=dict(case=tag,owners=count,steps=steps,source=reference,native=actual,generators_intentionally_different=True,exact_random_checkpoint=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def extra_native_controls(args):
    from matterweave import ChargeDynamics,ChargeEquilibration,MovingRegion,BlockRegion,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[];state=sample(Cell((8.,)*3))
    for distribution in ('none','uniform','gaussian'):
        model=BrownianIntegrator(.05,.7,71,distribution=distribution,particles=(0,2),axes=(True,False,True));frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,potentials=[UniformField(force=FORCE),SelfPropulsion(.01)],integrator=model,dt=.001,steps=12,pressure=True));continuation(args.out/('selected-'+distribution+'.npz'),frames,mid=3);records.append(dict(case='selected-axes-'+distribution,frames=len(frames),exact_random_checkpoint=True))
        charge=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,.01,0.),(.05,-.01,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[charge],integrator=BrownianIntegrator(.01,.7,71,distribution=distribution),dt=.0005,steps=12,pressure=True));continuation(args.out/('charge-'+distribution+'.npz'),frames,mid=3);records.append(dict(case='dynamic-charge-'+distribution,frames=len(frames),exact_random_checkpoint=True))
    for change_seed in (False,True):
        first=BrownianIntegrator(.05,.7,71);second=BrownianIntegrator(.1,.3,72 if change_seed else 71,distribution='gaussian');root=args.out/('protocol-reseed' if change_seed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,integrator=first.to_dict(),potentials=[potential_spec(UniformField(force=FORCE))],dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',frames,mid=7,protocol=True);a=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,potentials=[UniformField(force=FORCE)],integrator=first,dt=.001,steps=5));b=list(periodic_md(a[-1].positions,a[-1].velocities,state.cell,masses=state.masses,types=state.types,potentials=[UniformField(force=FORCE)],integrator=second,dt=.002,steps=7,_integrator_state=second.continue_state(a[-1].integrator_state)))
        if len(a+b)!=len(frames):raise AssertionError('Brownian protocol boundary count')
        for expected,actual in zip(a+b,frames):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);assert expected.integrator_state==actual.integrator_state
        records.append(dict(case=root.name,frames=len(frames),explicit_random_phase_oracle=True,exact_random_checkpoint=True))
    return records


def range_controls(args):
    tiny=float.fromhex('0x0.0000000000001p-1022');records=[]
    cases=(('tiny-displacement-finite-velocity',BrownianIntegrator(tiny,1e308,71,distribution='gaussian'),[],tiny),('tiny-friction-combined-drift',BrownianIntegrator(0.,tiny,71,distribution='none'),[UniformField(force=(tiny,0.,0.))],1e-300),('empty-noise-group',BrownianIntegrator(1e308,tiny,71,particles=()),[],tiny),('all-axes-frozen',BrownianIntegrator(1e308,tiny,71,axes=(False,False,False)),[],tiny))
    for name,integrator,models,dt in cases:
        frames=list(periodic_md(((0.,0.,0.),),((0.,0.,0.),),(8.,)*3,potentials=models,integrator=integrator,dt=dt,steps=2,pressure=True));continuation(args.out/(name+'.npz'),frames,mid=1);final=frames[-1]
        if name=='tiny-displacement-finite-velocity' and (not np.any(final.velocities) or np.any(final.positions)):raise AssertionError('finite thermal drift velocity despite subnormal displacement')
        if name=='tiny-friction-combined-drift' and (final.velocities[0,0]!=1. or final.positions[0,0]!=2e-300):raise AssertionError('combined finite deterministic drift')
        if name in ('empty-noise-group','all-axes-frozen') and (np.any(final.positions) or json.loads(final.integrator_state)['rng']!=json.loads(frames[0].integrator_state)['rng']):raise AssertionError('inactive Brownian directions do not require noise amplitude')
        records.append(dict(case=name,positions=final.positions.tolist(),velocities=final.velocities.tolist(),exact_random_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=deterministic_controls(args);checks=independent(args);statistics=statistical_controls(args);native=extra_native_controls(args);ranges=range_controls(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',python=platform.python_version(),numpy=np.__version__,deterministic_source_controls=source,independent=checks,diffusion_controls=statistics,native_controls=native,range_controls=ranges);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(x['frames'] for x in source),independent=len(checks),diffusion_controls=len(statistics),native_controls=len(native),native_frames=sum(x['frames'] for x in native),range_controls=len(ranges),exact_random_checkpoints=len(source)+len(statistics)+len(native)+len(ranges))),flush=True)


if __name__=='__main__':main()
