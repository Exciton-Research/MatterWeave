"""Source torque replacement, preserved components, original totals and spin."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,TorqueOverride,IntrinsicTorque,evaluate,velocity_verlet
from benchmarks.intrinsic_torque import prepare as prepare_constants,region_for,BASE
from benchmarks.torque_fields import source_expression
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture,shaped


FIELDS=dict(preserve=(None,)*3,zero=(0.,)*3,mixed=(None,.01,-.02),equal=('drive*(1+.01*s)',)*3,particle=('drive*(1+.01*s)',None,'-drive*x/mass'))
POST=(.001,.002,-.001)


def prepare(root,s,ids,torque,region,base,post):
    s,commands=prepare_constants(root,s,ids,(0.,)*3,1,region,base);components=[];variables=[]
    for k,value in enumerate(torque):
        if value is None:components.append('NULL')
        elif isinstance(value,str):
            atom=any(name in value for name in ('x','y','z','id','mass','type','q'));variables.append(f'variable torque{k} '+('atom' if atom else 'equal')+' "'+source_expression(value)+'"');components.append('v_torque'+str(k))
        else:components.append(format(value,'.17g'))
    for index,line in enumerate(commands):
        if line.startswith('fix drive '):commands[index:index+1]=variables+['fix drive selected settorque/atom '+' '.join(components)+(' region container' if region is not None else '')];break
    if post:commands += ['fix later rotors addtorque/atom '+' '.join(map(str,POST))]
    return s,commands


def compare(args,name,s,torque,*,ids,region=None,base=False,post=False,dynamic=False):
    root=args.out/name;s,commands=prepare(root,s,ids,torque,region,base,post);spin='omegax omegay omegaz' if s.radii is not None else 'angmomx angmomy angmomz';columns='id xu yu zu tqx tqy tqz '+spin;model=TorqueOverride(torque,particles=ids,region=region,parameters=(('drive',.01),));finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));terms=(IntrinsicTorque(BASE,particles=finite),model) if base else (model,)
    if post:terms=(*terms,IntrinsicTorque(POST,particles=finite))
    if dynamic:
        commands += ['fix rotate rotors '+('nve/sphere' if s.radii is not None else 'nve/asphere'),'fix translate points nve','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,terms,.0001,8))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];moves=tuple((.02*(i+1),0.,0.) for i in s.ids);current=replace(s,step=1,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(s.positions,moves)))
        for i,delta in enumerate(moves,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in delta)+' units box','group shifted delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,4);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(current,evaluate(current,terms)) for current in (s,current)]
    error=0.;native=[]
    if len(rows)!=len(samples) or len(rows)!=len(source):raise AssertionError('torque override source frame count')
    for row,owners,(current,result) in zip(rows,source,samples):
        old=tuple(BASE if base and pid in finite else (0.,)*3 for pid in current.ids);response=model.apply(current,old);spin=current.angular_velocities if current.radii is not None else current.angular_momenta;expected=np.array((*response.original_torque,*np.array(current.positions).ravel(),*np.array(result.torques).ravel(),*np.array(spin).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))));native.append(dict(step=current.step,positions=current.positions,spin=spin,integration_torques=result.torques,**asdict(response)))
    if not np.isfinite(error) or error>2e-11:raise AssertionError((name,error))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=error);print(json.dumps(record),flush=True);return record


def audits(args):
    records=[];s=shaped(fixture(),'sphere');s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));region=region_for('sphere');root=args.out/'audit-excluded-singularity';s,commands=prepare(root,s,s.ids,('drive/x',None,None),region,False,False);commands += ['run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Divide by 0' not in completed.stdout:raise AssertionError('source evaluates excluded torque variable')
    result=TorqueOverride(('drive/x',None,None),region=region,parameters=(('drive',.01),)).apply(s);(root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');records.append(dict(case=root.name,source_rejected=True,native_only_active_owners_evaluated=True));s=shaped(fixture(),'mixed');root=args.out/'audit-point-torque';s,commands=prepare(root,s,s.ids,(.01,0.,0.),None,False,False);commands += ['run 0','write_dump all custom owners.dump id tqx tqy tqz modify sort id format float %.17g'];run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids))
    try:evaluate(s,(TorqueOverride((.01,0.,0.)),))
    except ValueError as exc:message=str(exc)
    else:raise AssertionError('native intrinsic point torque must be rejected')
    if source[0][0,1]!=.01:raise AssertionError('source point torque slot is writable')
    (root/'native.json').write_text(json.dumps(dict(rejected=message,source_point_torque=.01),indent=2)+'\n');records.append(dict(case=root.name,native_rejected=True,source_point_torque=.01));s=shaped(fixture(),'sphere');root=args.out/'audit-original-sum-overflow';s,commands=prepare(root,s,s.ids,(0.,)*3,None,False,False);index=next(i for i,line in enumerate(commands) if line.startswith('fix drive '));commands[index:index]=['variable old atom "ternary(id<=2,1e308,-1e308)"','fix previous all addtorque/atom v_old 0 0'];commands += ['run 0','write_dump all custom owners.dump id tqx tqy tqz modify sort id format float %.17g'];rows=run_source(args,root,commands,4);old=tuple((1e308 if i<2 else -1e308,0.,0.) for i in range(4));response=TorqueOverride((0.,)*3).apply(s,old)
    if np.isfinite(rows[0][1]) or response.original_torque!=(0.,)*3:raise AssertionError('source original-torque sum overflow audit')
    (root/'native.json').write_text(json.dumps(asdict(response),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');records.append(dict(case=root.name,source_original_sum_nonfinite=True,native_original_torque=response.original_torque));return records


def independent():
    rng=Random(93);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);radius=rng.uniform(.1,1.);omega=tuple(rng.uniform(-1.,1.) for k in range(3));base=tuple(rng.uniform(-.3,.3) for k in range(3));drive=rng.uniform(-.3,.3);ramp=index%2==0;mask=tuple(bool((index+1)&(1<<k)) for k in range(3));settings=tuple(('drive*(1+.01*s)' if ramp else drive) if active else None for active in mask);s=State((0,),(mass,),((1.,1.,1.),),((0.,)*3,),radii=(radius,),angular_velocities=(omega,));p=TorqueOverride(settings,parameters=(('drive',drive),));final=list(velocity_verlet(s,(IntrinsicTorque(base),p),.01,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;inertia=D('.4')*D(mass)*D(radius)**2;integrals=tuple(D(drive)*D(.01)*(16+D(.01)*16**2/2) if active and ramp else D(drive if active else b)*D(.01)*16 for active,b in zip(mask,base));expected=tuple(float(D(w)+change/inertia) for w,change in zip(omega,integrals));response=p.apply(s,(base,));chosen=tuple(drive if active else b for active,b in zip(mask,base));power=float(sum((D(new)-D(old))*D(w) for new,old,w in zip(chosen,base,omega)))
        error=max(abs(a-b) for a,b in zip(final.angular_velocities[0],expected));bound=64*ulp(max(1.,*map(abs,expected)))
        if error>bound or abs(response.mechanical_power_change-power)>4*ulp(max(1.,abs(power))):raise AssertionError('100-digit overridden spin/power')
        records.append(dict(case='100-digit-ramp-spin-power' if ramp else '100-digit-constant-spin-power',index=index,max_absolute_error=error,rounding_bound=bound))
    s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((.1,.2,.3),));final=list(velocity_verlet(s,(IntrinsicTorque((.1,.2,.3)),TorqueOverride((None,0.,.1))),.01,100))[-1][0];error=max(abs(a-b) for a,b in zip(final.angular_velocities[0],(.6,.2,.8)))
    if error>1e-14:raise AssertionError('closed partial torque override')
    records.append(dict(case='closed-preserved-zero-overridden-spin',angular_velocity=final.angular_velocities[0],max_absolute_error=error));final=list(velocity_verlet(s,(IntrinsicTorque((.1,.2,.3)),TorqueOverride((0.,)*3)),.01,100))[-1][0]
    if final.angular_velocities!=s.angular_velocities:raise AssertionError('zero torque retains preexisting spin')
    records.append(dict(case='closed-free-spin',angular_velocity=final.angular_velocities[0]));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    records=[]
    for shape in ('sphere','body','mixed'):
        s=shaped(fixture(),shape);finite=(1,2,3) if shape=='mixed' else s.ids;terms=(NMPair(epsilon=.03),IntrinsicTorque(BASE,particles=finite),TorqueOverride((None,0.,'drive*(1+.01*s)'),particles=finite,parameters=(('drive',.01),)),IntrinsicTorque(POST,particles=finite));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,93)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials!=terms:raise AssertionError('torque override order must survive continuation')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('torque override pressure/energy continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def state(shape,geometry):
        s=shaped(fixture(),shape);s=replace(s,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for shape,geometry,group,(field,torque),mode,region in product(('sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),FIELDS.items(),('bare','base','post'),('none','moving')):
        s=state(shape,geometry);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else (finite[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{field}-{mode}-{region}',s,torque,ids=ids,region=region_for(region),base=mode!='bare',post=mode=='post'))
    for shape,geometry,group,(field,torque),region,post in product(('sphere','body','mixed'),('orthogonal','skew'),('all','half'),FIELDS.items(),('none','moving'),(False,True)):
        s=state(shape,geometry);finite=tuple(pid for i,pid in enumerate(s.ids) if s.radii is not None or any(s.semiaxes[i]));ids=finite if group=='all' else finite[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{field}-{region}-{post}',s,torque,ids=ids,region=region_for(region),base=True,post=post,dynamic=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits(args),independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(result['source_audits']),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
