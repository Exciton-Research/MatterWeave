#!/usr/bin/env python3
"""Intrinsic active alignment against source force states and independent rotor mechanics."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import State,Cell,SelfAlignment,SelfPropulsion,evaluate,velocity_verlet
from matterweave.array_md import periodic_md
from benchmarks.self_propulsion import MOMENTS
from benchmarks.mass_rotation import shaped
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.extxyz_export import motion
from benchmarks.mdr import continuation
from tests.test_heat_exchange import fixture
from tests.test_projected_minimization import system


def source_control(args,name,s,model,dynamic):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);style='hybrid '+('sphere' if s.radii is not None else 'ellipsoid')+(' dipole' if model.mode=='dipole' else '');commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','region box prism 0 8 0 8 0 8 '+' '.join(map(str,s.cell.tilts))+' units box','create_box 4 box'];moments={row[0]:row[1:] for row in model.dipoles}
    for i,(position,mass,velocity) in enumerate(zip(s.positions,s.masses,s.velocities),1):
        commands+=['create_atoms '+str(i)+' single '+' '.join(format(v,'.17g') for v in position)+' units box']
        if s.radii is not None:commands+=['set atom '+str(i)+' diameter '+format(2*s.radii[i-1],'.17g')]
        elif any(s.semiaxes[i-1]):commands+=['set atom '+str(i)+' shape '+' '.join(format(2*v,'.17g') for v in s.semiaxes[i-1]),'set atom '+str(i)+' quat 0 0 1 '+format(.2*i*180/pi,'.17g')]
        commands+=['set atom '+str(i)+' mass '+format(mass,'.17g'),'set atom '+str(i)+' vx '+format(velocity[0],'.17g')+' vy '+format(velocity[1],'.17g')+' vz '+format(velocity[2],'.17g')]
        if model.mode=='dipole':commands+=['set atom '+str(i)+' dipole '+' '.join(format(v,'.17g') for v in moments[i])]
    chosen=model.particles;commands+=['pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','group selected id '+' '.join(str(pid+1) for pid in chosen)];command='fix drive selected align/self '+model.mode+' '+format(model.magnitude,'.17g')
    if model.mode=='quat':command+=' qvector '+' '.join(format(v,'.17g') for v in model.direction)
    commands+=[command,'thermo 1','thermo_style custom step pe','thermo_modify norm no format float %.17g'];columns='id xu yu zu vx vy vz tqx tqy tqz'
    if s.semiaxes is not None:commands+=['compute orientation all property/atom quatw quati quatj quatk'];columns+=' c_orientation[1] c_orientation[2] c_orientation[3] c_orientation[4]'
    if dynamic:
        if s.radii is not None:commands+=['fix integrate all nve/sphere']
        else:
            ids=tuple(pid for pid,axes in zip(s.ids,s.semiaxes) if any(axes));commands+=['group bodies id '+' '.join(str(pid+1) for pid in ids),'group points subtract all bodies','fix integrate bodies nve/asphere','fix translate points nve']
        commands+=['timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',4)
    else:
        commands+=['run 0','write_dump all custom first.dump '+columns+' modify sort id format float %.17g']
        for i,velocity in enumerate(s.velocities,1):commands+=['set atom '+str(i)+' vx '+format(-velocity[1],'.17g')+' vy '+format(velocity[0],'.17g')+' vz '+format(-velocity[2],'.17g')]
        commands+=['reset_timestep 1','run 0','write_dump all custom second.dump '+columns+' modify sort id format float %.17g'];thermo=run_source(args,root,commands,2);raw=dump_rows(root/'first.dump',4)+dump_rows(root/'second.dump',4)
    error=0.;states=[]
    for row,owners in zip(thermo,raw):
        options={}
        if s.semiaxes is not None:options['quaternions']=tuple(tuple(owners[i,10:14]) if any(axes) else (1.,0.,0.,0.) for i,axes in enumerate(s.semiaxes))
        current=replace(s,positions=owners[:,1:4],velocities=owners[:,4:7],step=int(row[0]),**options);result=evaluate(current,[model],virial=True);error=max(error,float(np.max(abs(owners[:,7:10]-result.torques))))
        if result.energy!=0. or any(any(force) for force in result.forces) or any(result.virial):raise AssertionError('alignment has no center force, potential energy or virial')
        states.append(dict(step=current.step,positions=current.positions,velocities=current.velocities,quaternions=current.quaternions,torques=result.torques))
    if len(raw)!=(9 if dynamic else 2) or len(thermo)!=len(raw) or not np.isfinite(error) or error>3e-15:raise AssertionError((name,len(raw),len(thermo),error))
    (root/'native-on-source-states.json').write_text(json.dumps(states,indent=2)+'\n');record=dict(case=name,frames=len(raw),max_force_law_torque_error=error,source_rotor_path_not_compared=True);print(json.dumps(record),flush=True);return record


def source_controls(args):
    rows=[]
    for shape,mode,skew,subset,magnitude,variant,dynamic in product(('sphere','body','mixed'),('dipole','quat'),(False,True),(False,True),(-.03,0.,.04),(False,True),(False,True)):
        if mode=='quat' and shape=='sphere':continue
        s=shaped(fixture(),shape);s=replace(s,types=(1,2,3,4),cell=Cell((8.,)*3,(.3,-.2,.1) if skew else (0.,)*3));ids=tuple(pid for pid in ((1,3) if subset else s.ids) if s.radii is not None or any(s.semiaxes[pid]));options=dict(direction=(1.,2.,-3.) if variant else (1.,0.,0.)) if mode=='quat' else dict(dipoles=tuple((kind,*(2*x if variant else x for x in vector)) for kind,*vector in MOMENTS));model=SelfAlignment(magnitude,mode=mode,particles=ids,**options);name='-'.join(map(str,(shape,mode,int(skew),int(subset),magnitude,int(variant),int(dynamic))));rows.append(source_control(args,name,s,model,dynamic))
    return rows


def trig(value,cosine=False):
    term=Decimal(1) if cosine else value;total=term;squared=value*value
    for index in range(1,100):
        term*=-squared/Decimal((2*index-1)*(2*index) if cosine else (2*index)*(2*index+1));total+=term
        if abs(term)<Decimal('1e-110'):break
    return total


def independent(args):
    records=[]
    for index in range(24):
        mass=1.+index/5;radius=.3+.01*index;velocity=.2+.01*index;magnitude=.01 if index%2 else -.01;s=State((0,),(mass,),((1.,2.,3.),),((0.,velocity,0.),),radii=(radius,),angular_velocities=((.1,.2,.3),));model=SelfAlignment(magnitude,mode='dipole',dipoles=((1,2.,0.,0.),));dt=.001;steps=12;final=list(velocity_verlet(s,[model],dt,steps))[-1][0]
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;t=D(dt)*steps;torque=D(magnitude)*D(2)*D(velocity);wanted=float(D(.3)+t*torque/D(s.moments_of_inertia[0]));power=float(torque*D(final.angular_velocities[0][2]))
        error=abs(wanted-final.angular_velocities[0][2]);power_error=abs(model.mechanical_power(final)-power)
        if max(error,power_error)>2e-14:raise AssertionError('closed fixed-world alignment rotor')
        records.append(dict(case='constant-world-rotor-'+str(index),velocity_error=error,power_error=power_error))
    for index in range(24):
        mass=1.+index/5;speed=.2+.01*index;coupling=.02;angle=.02*index;momentum=.01;s=State((0,),(mass,),((1.,2.,3.),),((0.,speed,0.),),semiaxes=((.5,)*3,),quaternions=((cos(angle/2),0.,0.,sin(angle/2)),),angular_momenta=((0.,0.,momentum),));model=SelfAlignment(coupling);dt=.001;steps=8;final=list(velocity_verlet(s,[model],dt,steps))[-1][0]
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;w,x,y,z=map(D,s.quaternions[0]);theta=D(angle);L=D(momentum);I=D(s.principal_moments_of_inertia[0][2]);torque=D(coupling)*D(speed)*(1-2*z*z)
            # The actual supplied initial quaternion defines the first torque;
            # subsequent rotations follow the independent planar rotor angle.
            for step in range(steps):L+=D(dt)*torque/2;theta+=D(dt)*L/I;torque=D(coupling)*D(speed)*trig(theta,True);L+=D(dt)*torque/2
            wanted=(float(trig(theta/2,True)),0.,0.,float(trig(theta/2)));expected_L=float(L)
        error=max(abs(a-b) for a,b in zip(final.quaternions[0],wanted));momentum_error=abs(final.angular_momenta[0][2]-expected_L)
        if max(error,momentum_error)>3e-14:raise AssertionError(('independent nonlinear planar alignment rotor',index,error,momentum_error))
        records.append(dict(case='planar-alignment-rotor-'+str(index),quaternion_error=error,momentum_error=momentum_error))
    return records


def native_controls(args):
    from matterweave import NoseHoover,Langevin,IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT
    baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,23))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('axis',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('triclinic',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    records=[]
    for shape,mode,(name,options) in product(('sphere','body','mixed'),('dipole','body-dipole','quat'),baths):
        if shape=='sphere' and mode!='dipole':continue
        reference,s,spring=system(shape);ids=s.ids if shape=='sphere' else tuple(pid for pid,axes in zip(s.ids,s.semiaxes) if any(axes));model=SelfAlignment(.01,mode='dipole' if mode=='body-dipole' else mode,particles=ids,**(dict(direction=(1.,2.,-3.)) if mode=='quat' else dict(dipoles=((1,1.,-.2,.3),(2,-.1,.5,.8)),dipole_frame='body' if mode=='body-dipole' else 'world')));frames=motion(s,[spring,model,SelfPropulsion(.01)],options);root=args.out/(shape+'-'+mode+'-'+name);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=4)
        if any(frame.extended_energy is not None for frame in frames):raise AssertionError('driven self-alignment has no conserved extended energy')
        row=dict(case=root.name,frames=len(frames),exact_restart=True,combined_propulsion=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def extra_native_controls(args):
    from matterweave import MDRContact,PlaneRegion,ChargeDynamics,ChargeEquilibration,Rattle,NoseHoover,Langevin,MovingRegion,BlockRegion
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    from benchmarks.extxyz_export import snapshot
    records=[];contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));model=SelfAlignment(.01,mode='dipole',dipoles=((1,1.,0.,0.),));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,model,SelfPropulsion(.01)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-phase.npz',frames,mid=3);records.append(dict(case='active-mdr-alignment',frames=len(frames),exact_restart=True))
    charge=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);model=SelfAlignment(.01);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,.01,0.),(.05,-.01,0.)),Cell((8.,)*3),masses=(1.,)*2,semiaxes=((.4,.5,.6),)*2,angular_momenta=((0.,0.,.01),)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[charge,model],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-phase.npz',frames,mid=3);records.append(dict(case='dynamic-charge-body-alignment',frames=len(frames),exact_restart=True))
    constraint=Rattle(((0,1,1.),))
    for name,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,31)))):
        frames=list(periodic_md(((2.,2.,2.),(3.,2.,2.)),((.01,.02,.03),)*2,Cell((8.,)*3),masses=(1.,2.),semiaxes=((.4,.5,.6),)*2,angular_momenta=((0.,0.,.01),)*2,potentials=[model],constraints=constraint,dt=.0005,steps=12,pressure=True,**options));continuation(args.out/('constrained-'+name+'.npz'),frames,mid=3);records.append(dict(case='constrained-body-'+name,frames=len(frames),exact_restart=True))
    state=replace(shaped(fixture(),'body'),step=0);region=MovingRegion(BlockRegion((0.,2.7,0.,8.,0.,8.)),displacement=('.2*s',0.,0.));model=SelfAlignment(.1,region=region);root=args.out/'deleted-protocol';root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[potential_spec(model)],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
    for frame in frames:np.testing.assert_allclose(evaluate(snapshot(frame),[model]).torques,frame.torques,rtol=0,atol=2e-15)
    saved=root/'phase.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[7:]):raise AssertionError('absolute-clock alignment protocol count')
    for a,b in zip(after,frames[7:]):
        for key in ('positions','velocities','forces','torques','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('absolute-clock alignment protocol pressure phase')
    records.append(dict(case='deleted-input-absolute-region-protocol',frames=len(frames),exact_restart=True,absolute_torque_oracle=True));return records


def source_audits(args):
    rows=[]
    for kind in ('cross-overflow','parallel-cancellation','direction-overflow'):
        root=args.out/('audit-'+kind);root.mkdir(parents=True,exist_ok=True);mode='quat' if kind=='direction-overflow' else 'dipole';commands=['units lj','atom_style '+('ellipsoid' if mode=='quat' else 'hybrid sphere dipole'),'region box block 0 8 0 8 0 8','create_box 1 box','create_atoms 1 single 1 2 3 units box']
        if mode=='quat':commands+=['set atom 1 shape 1 1 1','set atom 1 mass 1','set atom 1 vx 0 vy 1 vz 0'];velocity=(0.,1.,0.);magnitude=1.;options=dict(direction=(1e308,1e308,0.));geometry=dict(semiaxes=((.5,)*3,))
        else:
            vector=(1e150,1e150 if kind=='parallel-cancellation' else 0.,0.);velocity=(1e200 if kind=='parallel-cancellation' else 0.,1e200,0.);magnitude=1e-100;options=dict(dipoles=((1,*vector),));geometry=dict(radii=(.5,));commands+=['set atom 1 diameter 1','set atom 1 mass 1','set atom 1 dipole '+' '.join(format(v,'.17g') for v in vector),'set atom 1 vx '+format(velocity[0],'.17g')+' vy '+format(velocity[1],'.17g')+' vz 0']
        commands+=['pair_style zero .1','pair_coeff * *','fix drive all align/self '+mode+' '+format(magnitude,'.17g')+(' qvector 1e308 1e308 0' if mode=='quat' else ''),'thermo_style custom step pe','thermo_modify norm no','run 0','write_dump all custom owners.dump id tqx tqy tqz modify sort id format float %.17g'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',1)[0][0,1:];state=State((0,),(1.,),((1.,2.,3.),),(velocity,),**geometry);native=evaluate(state,[SelfAlignment(magnitude,mode=mode,**options)]).torques[0]
        if kind=='cross-overflow' and not np.isinf(source[2]) or kind=='parallel-cancellation' and not np.isnan(source[2]) or kind=='direction-overflow' and np.any(source):raise AssertionError('actual source alignment range audit')
        if not all(np.isfinite(native)) or kind!='parallel-cancellation' and not any(native) or kind=='parallel-cancellation' and any(native):raise AssertionError('native finite combined torque audit')
        row=dict(case=root.name,source_torque=[str(v) for v in source],native_torque=native,source_returncode=0);(root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=source_controls(args);checks=independent(args);native=native_controls(args);native.extend(extra_native_controls(args));audits=source_audits(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',python=platform.python_version(),numpy=np.__version__,source_force_state_controls=source,independent=checks,native_controls=native,separate_source_audits=audits);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_states=sum(x['frames'] for x in source),independent=len(checks),native_controls=len(native),native_frames=sum(x['frames'] for x in native),exact_checkpoints=len(native),separate_source_audits=len(audits))),flush=True)


if __name__=='__main__':main()
