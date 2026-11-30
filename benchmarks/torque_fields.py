"""Spatial/step torque expressions against source and independent spin evolution."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,sin,ulp
from pathlib import Path
import platform
import subprocess
from random import Random

import numpy as np

from matterweave import (State,Cell,IntrinsicTorque,BlockRegion,SphereRegion,
    MovingRegion,OpenRegion,evaluate,velocity_verlet)
from matterweave.region_kinetics import region_particle_ids
from benchmarks.intrinsic_torque import prepare as prepare_constants
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture,shaped


BASE=(.003,-.002,.001)


def region_for(kind):
    if kind=='none':return None
    if kind=='sphere':return SphereRegion((2.7,2.7,2.3),1.4)
    if kind=='moving':return MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.))
    return BlockRegion((-1.,3.3,-1.,4.,-1.,4.))


def source_expression(value):
    if not isinstance(value,str):return format(value,'.17g')
    import re
    value=re.sub(r'\bid\b','(id-1)',value)
    value=re.sub(r'\bs\b','step',value)
    value=re.sub(r'\b(xu|yu|zu)\b',lambda m:'c_unwrapped['+str(('xu','yu','zu').index(m.group(0))+1)+']',value)
    return value.replace('drive','.01')


def prepare(root,s,ids,torque,every,region,base):
    s,commands=prepare_constants(root,s,ids,(0.,0.,0.),every,region,base);components=[];variables=[]
    for k,value in enumerate(torque):
        if isinstance(value,str):
            atom=any(name in value for name in ('x','y','z','id','mass','type','q'));variables.append(f'variable torque{k} '+('atom' if atom else 'equal')+' "'+source_expression(value)+'"');components.append('v_torque'+str(k))
        else:components.append(format(value,'.17g'))
    for index,line in enumerate(commands):
        if line.startswith('fix drive '):commands[index:index+1]=(['compute unwrapped all property/atom xu yu zu'] if any(isinstance(v,str) and any(n in v for n in ('xu','yu','zu')) for v in torque) else [])+variables+['fix drive selected addtorque/atom '+' '.join(components)+f' every {every}'+(' region container' if region is not None else '')];break
    return s,commands


def compare(args,name,s,torque,*,ids,every=1,region=None,base=False,dynamic=False,audit=None):
    root=args.out/name;s,commands=prepare(root,s,ids,torque,every,region,base);spin='omegax omegay omegaz' if s.radii is not None else 'angmomx angmomy angmomz';columns='id xu yu zu tqx tqy tqz '+spin;model=IntrinsicTorque(torque,particles=ids,every=every,region=region,parameters=(('drive',.01),));finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));potentials=(IntrinsicTorque(BASE,particles=finite),model) if base else (model,)
    if dynamic:
        commands += ['fix rotate rotors '+('nve/sphere' if s.radii is not None else 'nve/asphere'),'fix translate points nve','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids));states=[item[0] for item in velocity_verlet(s,potentials,.0001,8)]
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];moves=tuple((.02*(i+1),0.,0.) for i in range(len(s.ids)));current=replace(s,step=1,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(s.positions,moves)))
        for i,delta in enumerate(moves,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in delta)+' units box','group shifted delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,4);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));states=[s,current]
    error=0.;native=[];original=(0.,)*3
    if len(rows)!=len(states) or len(source)!=len(states):raise AssertionError('intrinsic-torque source frame count')
    for row,owners,current in zip(rows,source,states):
        result=evaluate(current,potentials);spin=current.angular_velocities if current.radii is not None else current.angular_momenta
        if current.step%every==0:
            selected=region_particle_ids(current,region,ids=ids) if region is not None else ids;original=tuple(len(selected)*v if base else 0. for v in BASE)
        expected=np.array((*original,*np.array(current.positions).ravel(),*np.array(result.torques).ravel(),*np.array(spin).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));native.append(dict(step=current.step,positions=current.positions,torques=result.torques,spin=spin,source_original_torque=original))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        if np.array_equal(source[-1][:,4:7],np.array(native[-1]['torques'])):raise AssertionError('source intrinsic torque audit must differ')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(87);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);radius=rng.uniform(.1,1.);drive=rng.uniform(-.3,.3);omega=tuple(rng.uniform(-1.,1.) for k in range(3));position=tuple(rng.uniform(.1,7.9) for k in range(3));s=State((0,),(mass,),(position,),((0.,)*3,),radii=(radius,),angular_velocities=(omega,));ramp=index%2==0;torque=('drive*(1+.01*s)',)*3 if ramp else ('drive*x','drive*y','drive*z');model=IntrinsicTorque(torque,parameters=(('drive',drive),));final=list(velocity_verlet(s,(model,),.01,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;inertia=D('.4')*D(mass)*D(radius)**2;integrals=tuple(D(drive)*D(.01)*(16+D(.01)*16**2/2) if ramp else D(drive)*D(v)*D(.01)*16 for v in position);expected=tuple(float(D(v)+change/inertia) for v,change in zip(omega,integrals))
        error=max(abs(a-b) for a,b in zip(final.angular_velocities[0],expected));bound=64*ulp(max(1.,*map(abs,expected)))
        if error>bound:raise AssertionError(('100-digit torque-field spin',index,error,bound))
        records.append(dict(case='100-digit-ramp-spin' if ramp else '100-digit-spatial-spin',index=index,max_absolute_error=error,rounding_bound=bound))
    s=State((0,),(2.,),((1.,1.,1.),),((0.,)*3,),radii=(.5,),angular_velocities=((0.,0.,.2),));errors=[];expected=.2+.1/.2*sin(.3)/.3
    for dt,steps in ((.01,100),(.005,200),(.0025,400)):
        model=IntrinsicTorque((0.,0.,'drive*cos(omega*s*dt)'),parameters=(('drive',.1),('omega',.3),('dt',dt)));final=list(velocity_verlet(s,(model,),dt,steps))[-1][0];errors.append(abs(final.angular_velocities[0][2]-expected))
    if errors[0]/errors[1]<3.9 or errors[1]/errors[2]<3.9:raise AssertionError('continuous cosine torque second-order convergence')
    records.append(dict(case='closed-cosine-torque-spin',time=1.,timesteps=(.01,.005,.0025),errors=errors));s=State((0,),(2.5,),((.5,1.,1.),),((0.,)*3,),radii=(.5,),angular_velocities=((0.,0.,.125),));final=list(velocity_verlet(s,(IntrinsicTorque((0.,0.,'drive*x'),parameters=(('drive',.125),)),),.125,8))[-1][0]
    if final.angular_velocities[0][2]!=.375:raise AssertionError('closed dyadic spatial torque')
    records.append(dict(case='closed-spatial-torque-spin',time=1.,angular_velocity=final.angular_velocities[0]));return records


def excluded_singularity(args):
    s=shaped(fixture(),'sphere');s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));region=BlockRegion((1.,8.,-1.,8.,-1.,8.));root=args.out/'audit-region-short-circuit';s,commands=prepare(root,s,s.ids,('drive/x',0.,0.),1,region,False);commands += ['run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Divide by 0' not in completed.stdout:raise AssertionError('source evaluates a singular field outside the torque region')
    result=evaluate(s,(IntrinsicTorque(('drive/x',0.,0.),parameters=(('drive',.01),),region=region),));(root/'native.json').write_text(json.dumps(dict(torques=result.torques),indent=2)+'\n');return dict(case=root.name,source_rejected=True,native_only_active_owners_evaluated=True)


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));model=IntrinsicTorque(('drive*(1+.01*s)','-2*drive*x/mass','3*drive*(1+.01*id)'),parameters=(('drive',.01),),particles=(1,2,3),every=3,region=region);records=[]
    for shape in ('sphere','body','mixed'):
        current=shaped(s,shape);geometry=dict(radii=current.radii,angular_velocities=current.angular_velocities,semiaxes=current.semiaxes,quaternions=current.quaternions,angular_momenta=current.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,87)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('torque expressions restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy:raise AssertionError('exact torque-field ensemble continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[]
    patterns=dict(equal=('drive*cos(.2*s)','drive*sin(.2*s)','-.5*drive'),spatial=('drive*(1+.1*x)','-drive*(1+.1*y)','drive*.1*z'),material=('drive*(1+.1*id)/mass','drive*.02*(vx+vy+vz)','drive*.1*type'),unwrapped=('drive*.01*xu','drive*.01*yu','drive*.01*zu'),mixed=('drive*(1+.01*s)','drive*exp(-.1*x)',0.))
    def state(shape,geometry):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return shaped(s,shape)
    for shape,geometry,group,region_kind,every,(pattern,torque) in product(('sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),('none','block','moving'),(1,3),patterns.items()):
        s=state(shape,geometry);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else (finite[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{region_kind}-{every}-{pattern}',s,torque,ids=ids,every=every,region=region_for(region_kind),base=True))
    for shape,group,region_kind,every,(pattern,torque) in product(('sphere','body','mixed'),('all','half'),('none','moving'),(1,3),patterns.items()):
        s=state(shape,'orthogonal');finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else finite[::2];records.append(compare(args,f'trajectory-{shape}-{group}-{region_kind}-{every}-{pattern}',s,torque,ids=ids,every=every,region=region_for(region_kind),base=True,dynamic=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=(excluded_singularity(args),),independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(result['source_audits']),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
