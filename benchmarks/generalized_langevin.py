#!/usr/bin/env python3
"""GLE matrices, auxiliary trajectories, source conventions and covariance laws."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,exp,sin,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import GeneralizedLangevinIntegrator,gle_auxiliary,gle_heat,State,Cell,Morse,ParticleSprings,ViscousDrag
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup
from benchmarks.brownian_sphere import trig


MATRICES={
    'scalar':((1.3,),),
    'diagonal':((1.,0.),(0.,2.)),
    'rotation':((1.,-2.),(2.,1.)),
    'symmetric':((1.,.2),(.2,2.)),
    'three':((1.,-.4,.2),(.4,2.,-.3),(-.2,.3,3.)),
}


def matrix_file(path,values):path.write_text('\n'.join(' '.join(format(v,'.17g') for v in row) for row in values)+'\n')


def motion(state,model,models,dt,steps,**options):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,charge_velocities=state.charge_velocities,potentials=models,integrator=model,dt=dt,steps=steps,pressure=True,**options))


def source_control(args,matrix_name,kind,skew,subset,every,dt):
    tag='-'.join(map(str,(matrix_name,kind,int(skew),int(subset),every,dt)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);drift=MATRICES[matrix_name];selected=(0,2) if subset else (0,1,2,3);model=GeneralizedLangevinIntegrator(drift,0.,271828,particles=selected,every=every);commands=source_setup(state,root);models=[];matrix_file(root/'drift.A',drift)
    if kind in ('morse','drag'):commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='spring':models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    commands+=['group selected id '+' '.join(str(i+1) for i in selected),'fix evolve selected gle '+str(len(drift)-1)+' 0 0 271828 drift.A every '+str(every),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke ecouple press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,11);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(7)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('GLE source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),abs(gle_heat(frame)-row[3]),max(abs(frame.pressure_tensor.scalar-row[4]),np.max(abs(np.asarray(frame.pressure_tensor)-row[5:])))))
    if not np.isfinite(maximum).all() or max(maximum)>6e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_auxiliary_random_heat_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_heat','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record
def independent(args):
    records=[]
    for index,every in product(range(8),(1,3)):
        a=.5+.1*index;b=1.+.2*index;dt=.0005*(index+1);temperature=.01*(index+1);seed=731+index;state=State((0,1),(1.+index,2.+index),((1.,2.,3.),(3.,2.,1.)),((.1,-.2,.3),(-.2,.1,.4)),Cell((8.,)*3));initial=(((.01,),(-.02,),(.03,)),((.04,),(.02,),(-.01,)));model=GeneralizedLangevinIntegrator(((a,-b),(b,a)),temperature,seed,every=every,initial_auxiliary=initial);spring=ParticleSprings.from_state(state,stiffness=.7);native=motion(state,model,[spring],dt,12);rng=Random(seed);maximum=np.zeros(5)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;mass=list(map(D,state.masses));roots=[m.sqrt() for m in mass];position=[list(map(D,row)) for row in state.positions];reference=[row[:] for row in position];velocity=[list(map(D,row)) for row in state.velocities];aux=[[D(axis[0]) for axis in row] for row in initial];force=[[D(0)]*3 for _ in range(2)];h=D(dt);duration=h*every/2;c=(-D(a)*duration).exp();sine,cosine=trig(D(b)*duration);sigma=(D(temperature)*(1-(-2*D(a)*duration).exp())).sqrt();heat=D(0)
            for step,frame in enumerate(native[1:],1):
                active=(step-1)%every==0
                for half in range(2):
                    if half:
                        for i in range(2):velocity[i]=[v+h*f/(2*mass[i]) for v,f in zip(velocity[i],force[i])]
                    if active:
                        for i in range(2):
                            old=velocity[i][:]
                            for axis in range(3):
                                p=velocity[i][axis]*roots[i];s=aux[i][axis];g=D(rng.gauss(0.,1.));gs=D(rng.gauss(0.,1.));velocity[i][axis]=(c*(cosine*p+sine*s)+sigma*g)/roots[i];aux[i][axis]=c*(-sine*p+cosine*s)+sigma*gs
                            heat+=mass[i]*sum(x*x-y*y for x,y in zip(old,velocity[i]))/2
                    if not half:
                        for i in range(2):velocity[i]=[v+h*f/(2*mass[i]) for v,f in zip(velocity[i],force[i])];position[i]=[x+h*v for x,v in zip(position[i],velocity[i])];force[i]=[-D(.7)*(x-r) for x,r in zip(position[i],reference[i])]
                expected_aux=np.asarray([[float(v) for v in row] for row in aux])[:,:,None];maximum=np.maximum(maximum,(np.max(abs(np.asarray([[float(v) for v in row] for row in position])-frame.positions)),np.max(abs(np.asarray([[float(v) for v in row] for row in velocity])-frame.velocities)),np.max(abs(expected_aux-gle_auxiliary(frame))),np.max(abs(np.asarray([[float(v) for v in row] for row in force])-frame.forces)),abs(float(heat)-gle_heat(frame))))
        if max(maximum)>2e-12:raise AssertionError(('100-digit colored OU/Verlet recurrence',index,every,maximum))
        records.append(dict(case='colored-decimal-'+str(index)+'-'+str(every),**dict(zip(('max_position','max_velocity','max_auxiliary','max_force','max_heat'),map(float,maximum)))))
    covariance=((.1,0.,0.),(0.,.2,.05),(0.,.05,.3));drift=((1.,0.,0.),(0.,2.,0.),(0.,0.,3.))
    for seed in range(71,75):
        model=GeneralizedLangevinIntegrator(drift,0.,seed,covariance=covariance);state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),Cell((8.,)*3));frame=motion(state,model,[],.001,0)[0];rng=Random(seed)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;c11,c12,c22=map(D,(.2,.05,.3));det=(c11*c22-c12*c12).sqrt();denominator=(c11+c22+2*det).sqrt();root=(( (c11+det)/denominator,c12/denominator),(c12/denominator,(c22+det)/denominator));wanted=[]
            for _ in range(3):
                gaussian=[D(rng.gauss(0.,1.)) for j in range(2)];wanted.append([float(sum(root[k][j]*gaussian[j] for j in range(2))) for k in range(2)])
        error=float(np.max(abs(gle_auxiliary(frame)[0]-wanted)))
        if error>2e-15:raise AssertionError('independent two-mode symmetric covariance root')
        records.append(dict(case='initial-covariance-root-'+str(seed),max_auxiliary=error))
    return records


def covariance_check(samples,wanted):
    count=len(samples);mean=np.mean(samples,axis=0);cov=samples.T@samples/count;diagonal=np.diag(wanted);mean_se=np.sqrt(np.maximum(diagonal,0)/count);cov_se=np.sqrt(np.maximum(diagonal[:,None]*diagonal[None,:]+wanted*wanted,0)/count)
    if np.any(abs(mean)>6*mean_se+2e-13) or np.any(abs(cov-wanted)>6*cov_se+2e-13):raise AssertionError(('GLE Gaussian mean/covariance exceeds predefined bounds',mean,cov,wanted))
    return dict(samples=count,mean=mean.tolist(),second_moment=cov.tolist(),expected_covariance=wanted.tolist(),mean_standard_errors=mean_se.tolist(),covariance_standard_errors=cov_se.tolist(),predefined_standard_errors=6)


def analytic_evolution(drift,time):
    n=len(drift);a=np.asarray(drift);identity=np.eye(n)
    if np.array_equal(a,np.diag(np.diag(a))):return np.diag(np.exp(-np.diag(a)*time))
    if n==2:
        if a[0,0]==a[1,1] and a[0,1]==-a[1,0]:
            angle=a[1,0]*time;return exp(-a[0,0]*time)*np.asarray(((cos(angle),sin(angle)),(-sin(angle),cos(angle))))
        from math import cosh,sinh
        center=(a[0,0]+a[1,1])/2;rate=sqrt((a[0,0]-a[1,1])**2/4+a[0,1]*a[1,0]);return exp(-center*time)*(cosh(rate*time)*identity-sinh(rate*time)/rate*(a-center*identity))
    skew=a-identity;rate=sqrt(float(-np.trace(skew@skew)/2));return exp(-time)*(identity-sin(rate*time)/rate*skew+(1-cos(rate*time))/(rate*rate)*(skew@skew))


def statistical_controls(args):
    records=[];count=512;steps=16;dt=.01;positions=tuple((1.+(i%8)*.5,1.+((i//8)%8)*.5,1.+(i//64)*.5) for i in range(count));families=(('rotation',MATRICES['rotation'],None,.2,(1.,2.)),('rotor3',((1.,-.4,.2),(.4,1.,-.3),(-.2,.3,1.)),None,.2,(1.,)),('noneq',((1.,0.),(0.,2.)),((.1,.04),(.04,.9)),0.,(1.,)))
    for name,drift,covariance,temperature,masses in families:
        for every,mass in product((1,3),masses):
            tag='statistics-'+name+'-'+str(every)+'-'+str(mass);root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=State(range(count),(mass,)*count,positions,((0.,)*3,)*count,Cell((16.,)*3));matrix_file(root/'drift.A',drift);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *'];command='fix evolve all gle '+str(len(drift)-1)+' '+str(temperature)+' '+str(temperature)+' 271828 drift.A every '+str(every)
            if covariance is not None:matrix_file(root/'covariance.C',covariance);command+=' noneq covariance.C'
            commands+=[command,'timestep '+str(dt),'thermo '+str(steps),'thermo_style custom step pe','thermo_modify norm no','dump owners all custom '+str(steps)+' owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run '+str(steps)];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count)[-1][:,4:7];model=GeneralizedLangevinIntegrator(drift,temperature,271828,covariance=covariance,every=every);native=motion(state,model,[],dt,steps);time=((steps+every-1)//every)*every*dt;evolution=analytic_evolution(drift,time);c=np.eye(len(drift))*temperature if covariance is None else np.asarray(covariance);initial=c.copy();initial[0,:]=0;initial[:,0]=0;wanted=c-evolution@(c-initial)@evolution.T;physical_source=source.reshape(-1,1)*sqrt(mass);source_check=covariance_check(physical_source,wanted[:1,:1]);physical_native=np.concatenate((native[-1].velocities[:,:,None]*sqrt(mass),gle_auxiliary(native[-1])),axis=2).reshape(-1,len(drift));native_check=covariance_check(physical_native,wanted);continuation(root/'phase.npz',native,mid=7);record=dict(case=tag,owners=count,steps=steps,source_physical=source_check,native_augmented=native_check,exact_auxiliary_random_heat_checkpoint=True,source_native_generators_differ=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,SelfAlignment,ChargeDynamics,ChargeEquilibration,Recenter,HeatDrive
    records=[]
    for mode,kind in product(('rotation','three'),('spring','drag','active','charge')):
        state=sample(True);model=GeneralizedLangevinIntegrator(MATRICES[mode],.02,71,every=3);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7),HeatDrive(.0001,every=3)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,model,models,.001,12);root=args.out/('native-'+mode+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_random_heat_checkpoint=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    for reseed in (False,True):
        state=sample();first=GeneralizedLangevinIntegrator(MATRICES['rotation'],'.02+.001*s',71,every=3);second=replace(first,seed=72 if reseed else 71,drift=MATRICES['symmetric'],every=2);root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,exact_random_heat_checkpoint=True))
    return records



def source_clock_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-protocol-temperature-clock';root.mkdir(parents=True,exist_ok=True);state=sample();outputs={};native_outputs={};checkpoints=0
    for tag,first,last in (('constant',1.,1.),('ramp',.05,.4)):
        folder=root/tag;folder.mkdir(parents=True,exist_ok=True);matrix_file(folder/'drift.A',MATRICES['scalar']);commands=source_setup(state,folder)+['pair_style zero .1','pair_coeff * *','fix evolve all gle 0 '+str(first)+' '+str(last)+' 271828 drift.A every 3','timestep .001','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 5 start 0 stop 12','timestep .002','run 7 start 0 stop 12'];run_source(args,folder,commands,2);lines=(folder/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];raw=dump_rows(folder/'owners.dump',4);outputs[tag]={step:row[:,4:7] for step,row in zip(steps,raw)};model=GeneralizedLangevinIntegrator(MATRICES['scalar'],first,271828,every=3,final_temperature=last,ramp_steps=12);path=folder/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(folder/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));native_outputs[tag]={frame.step:frame.velocities for frame in native}
        for index in (3,5,6,8):
            saved=folder/('phase-'+str(index)+'.npz');save_checkpoint(saved,native[index]);tail=list(restart(saved,steps=None,pressure=True))
            if len(tail)!=len(native[index:]):raise AssertionError('GLE clock protocol continuation length')
            for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state
            checkpoints+=1
    source_error=native_error=0.
    for pair,which in ((outputs,'source'),(native_outputs,'native')):
        error=0.
        for step in (1,4,7,10):
            dt=.001 if step<=5 else .002;c=exp(-1.3*3*dt);base=pair['constant'][step]-c*pair['constant'][step-1];ramp=pair['ramp'][step]-c*pair['ramp'][step-1];wanted=.05+(.4-.05)*(step-1)/12;inferred=float(np.sum(base*ramp)/np.sum(base*base))**2;error=max(error,abs(inferred-wanted))
        if error>2e-12:raise AssertionError('source/native GLE inferred lagged temperature clock')
        if which=='source':source_error=error
        else:native_error=error
    return dict(case=root.name,source_common_random_temperature_error=source_error,native_common_random_temperature_error=native_error,steps=12,deleted_input=True,exact_protocol_checkpoints=checkpoints)


def source_audits(args):
    records=[]
    root=args.out/'source-small-step-noise';root.mkdir(parents=True,exist_ok=True);state=sample();state=replace(state,velocities=((0.,)*3,)*4);drift=MATRICES['diagonal'];matrix_file(root/'drift.A',drift);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all gle 1 1 1 271828 drift.A','timestep 1e-20','thermo 1','thermo_style custom step pe ecouple','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,3);raw=dump_rows(root/'owners.dump',4);native=motion(state,GeneralizedLangevinIntegrator(drift,1.,271828),[],1e-20,3)
    if len(raw)!=2 or np.any(raw[-1][:,4:7]) or native[1].kinetic_energy<=0:raise AssertionError('actual source small-step GLE covariance cancellation')
    continuation(root/'phase.npz',native,mid=1);records.append(dict(case=root.name,source_final_velocity_zero=True,native_first_kinetic=native[1].kinetic_energy,reason='source subtracts nearly identical C and E*C*E.T; native integrates the noise covariance without that subtraction',frames=len(native),exact_auxiliary_random_heat_checkpoint=True))
    root=args.out/'source-noneq-startup-marginal';root.mkdir(parents=True,exist_ok=True);count=2048;positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));state=State(range(count),(1.,)*count,positions,((0.,)*3,)*count,Cell((16.,)*3));drift=((2.,.48),(.48,3.));covariance=((.01,0.),(0.,1.));matrix_file(root/'drift.A',drift);matrix_file(root/'covariance.C',covariance);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all gle 1 0 0 271828 drift.A noneq covariance.C','timestep .2','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count)[-1][:,4:7].reshape(-1,1);native=motion(state,GeneralizedLangevinIntegrator(drift,0.,271828,covariance=covariance),[],.2,3);evolution=analytic_evolution(drift,.2);c=np.asarray(covariance);q=c-evolution@c@evolution.T;expected=[float(q[0,0]+evolution[0,1]**2*variance) for variance in (.01,1.)];checks=[covariance_check(source[parity::2],np.asarray(((variance,),))) for parity,variance in enumerate(expected)];native_check=covariance_check(native[1].velocities.reshape(-1,1),np.asarray(((expected[1],),)));continuation(root/'phase.npz',native,mid=1);records.append(dict(case=root.name,owners=count,source_even_odd_cartesian=checks,native_correct_auxiliary_marginal=native_check,reason='source initialization copies contiguous values from full-covariance Gaussian rows without skipping the physical momentum column; native samples C_ss for each auxiliary row',source_expected_parity_variances=expected,frames=len(native),exact_auxiliary_random_heat_checkpoint=True));return records


def range_controls(args):
    state=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3));seed=71;dt=1e-20;native=motion(state,GeneralizedLangevinIntegrator(MATRICES['diagonal'],1.,seed),[],dt,3);maximum=0.
    with localcontext() as ctx:
        ctx.prec=500;D=Decimal;rng=Random(seed);s=[D(rng.gauss(0.,1.)) for _ in range(3)];v=[D(0)]*3;h=D(dt);cp=(-h/2).exp();cs=(-h).exp();sp=(1-cp*cp).sqrt();ss=(1-cs*cs).sqrt()
        for frame in native[1:]:
            for half in range(2):
                for axis in range(3):v[axis]=cp*v[axis]+sp*D(rng.gauss(0.,1.));s[axis]=cs*s[axis]+ss*D(rng.gauss(0.,1.))
            for expected,actual in zip(v,frame.velocities[0]):maximum=max(maximum,abs(float(expected)/actual-1) if actual else abs(float(expected)))
    if maximum>2e-14:raise AssertionError('500-digit GLE small-step physical noise')
    continuation(args.out/'small-step-range.npz',native,mid=1);records=[dict(case='500-digit-small-step-noise',frames=len(native),max_relative_velocity=maximum,exact_auxiliary_random_heat_checkpoint=True)]
    state=sample();native=motion(state,GeneralizedLangevinIntegrator(MATRICES['three'],'1/0',71,particles=()),[],1e200,2);continuation(args.out/'empty-group.npz',native,mid=1)
    if not np.array_equal(native[0].positions,native[-1].positions) or np.any(gle_auxiliary(native[-1])):raise AssertionError('GLE empty group leaves physical and auxiliary state')
    records.append(dict(case='empty-group',frames=len(native),exact_auxiliary_random_heat_checkpoint=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product(MATRICES,('free','morse','spring','drag'),(False,True),(False,True),(1,3),(.0001,.001))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);clock=source_clock_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol_clock=clock);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(statistics)+len(native)+len(audits)+len(ranges)+clock['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()
