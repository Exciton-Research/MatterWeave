"""Source force replacement, original totals, base virials and driven motion."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,sqrt,ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,ForceOverride,AverageForce,ForceProjection,UniformField,LennardJones,evaluate,velocity_verlet
from benchmarks.viscous_drag import prepare as prepare_base,BASE
from benchmarks.intrinsic_torque import region_for
from benchmarks.boolean_regions import source_regions
from benchmarks.torque_fields import source_expression
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture,shaped


FIELDS=dict(preserve=(None,)*3,zero=(0.,)*3,mixed=(None,.01,-.02),equal=('drive*(1+.01*s)',)*3,particle=('drive*(1+.01*s)',None,'-drive*x/mass-.01*vz'))
POST=(.002,.001,-.001)


def prepare(root,s,ids,force,region,base,post,average=False,projection=None):
    s,commands=prepare_base(root,s,0.,(),ids,3,base);commands=[line for line in commands if not line.startswith(('fix damping','thermo_style','thermo_modify'))];components=[];variables=[]
    if region is not None:commands += source_regions(region,dual=False)
    for k,value in enumerate(force):
        if value is None:components.append('NULL')
        elif isinstance(value,str):
            atom=not average and any(name in value for name in ('x','y','z','id','mass','type','q'));expression=source_expression(value).replace('volume','vol') if average else source_expression(value);variables.append(f'variable force{k} '+('atom' if atom else 'equal')+' "'+expression+'"');components.append('v_force'+str(k))
        else:components.append(format(value,'.17g'))
    if projection:commands += ['fix prior selected store/force','compute original selected reduce sum f_prior[1] f_prior[2] f_prior[3]']
    commands += variables+['fix override selected '+(projection+'force' if projection else ('aveforce' if average else 'setforce'))+' '+' '.join(components)+(' region container' if region is not None else '')]
    if post:commands += ['fix later all addforce '+' '.join(map(str,POST)),'fix_modify later energy yes']
    commands += ['thermo_style custom step pe '+' '.join(f'c_stress[{k}]' for k in range(1,7))+' '+' '.join((f'c_original[{k}]' if projection else f'f_override[{k}]') for k in range(1,4)),'thermo_modify norm no format float %.17g'];return s,commands


def compare(args,name,s,force,*,ids,region=None,base=False,post=False,dynamic=False,average=False,projection=None):
    root=args.out/name;s,commands=prepare(root,s,ids,force,region,base,post,average,projection);model=ForceProjection(force,projection,particles=ids) if projection else (AverageForce if average else ForceOverride)(force,particles=ids,region=region,parameters=(('drive',.01),));before=(LennardJones(epsilon=.03),UniformField(force=BASE)) if base else ();terms=(*before,model)
    if post:terms=(*terms,UniformField(force=POST))
    columns='id xu yu zu fx fy fz vx vy vz'
    if dynamic:
        commands += ['fix integrate all nve','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,11);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,terms,.0001,8,virial=True))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];moves=tuple((.02*(i+1),0.,0.) for i in s.ids);current=replace(s,step=1,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(s.positions,moves)))
        for i,delta in enumerate(moves,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in delta)+' units box','group shifted delete']
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands,11);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(current,evaluate(current,terms,virial=True)) for current in (s,current)]
    error=0.;native=[]
    if len(rows)!=len(samples) or len(rows)!=len(source):raise AssertionError('force override source frame count')
    for row,owners,(current,result) in zip(rows,source,samples):
        response=model.apply(current,evaluate(current,before).forces);expected=np.array((result.energy,*(v/current.cell.volume for v in result.virial),*response.original_force,*np.array(current.positions).ravel(),*np.array(result.forces).ravel(),*np.array(current.velocities).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))));native.append(dict(step=current.step,positions=current.positions,velocities=current.velocities,integration_forces=result.forces,virial=result.virial,endpoint_response=asdict(response)))
    if not np.isfinite(error) or error>2e-11:raise AssertionError((name,error))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=error);print(json.dumps(record),flush=True);return record


def audits(args):
    records=[];s=fixture();s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));region=region_for('sphere');root=args.out/'audit-excluded-singularity';s,commands=prepare(root,s,s.ids,('drive/x',None,None),region,False,False);commands += ['run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Divide by 0' not in completed.stdout:raise AssertionError('source evaluates excluded force variable')
    result=ForceOverride(('drive/x',None,None),region=region,parameters=(('drive',.01),)).apply(s);(root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');records.append(dict(case=root.name,source_rejected=True,native_only_active_owners_evaluated=True));s=replace(fixture(),velocities=((.1,0.,0.),)*4);root=args.out/'audit-original-sum-overflow';s,commands=prepare(root,s,s.ids,(0.,)*3,None,False,False);index=next(i for i,line in enumerate(commands) if line.startswith('fix override '));commands[index:index]=['variable old atom "ternary(id<=2,1e308,-1e308)"','fix previous all addforce v_old 0 0'];commands += ['run 0','write_dump all custom owners.dump id fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,11);old=tuple((1e308 if i<2 else -1e308,0.,0.) for i in range(4));response=ForceOverride((0.,)*3).apply(s,old)
    if np.isfinite(rows[0][8]) or response.original_force!=(0.,)*3:raise AssertionError('source original-force sum overflow audit')
    (root/'native.json').write_text(json.dumps(asdict(response),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');records.append(dict(case=root.name,source_original_sum_nonfinite=True,native_original_force=response.original_force));root=args.out/'audit-zero-minimization-scope';s,commands=prepare(root,fixture(),fixture().ids,(0.,)*3,None,False,False);commands += ['minimize 1e-12 1e-12 10 100'];run_source(args,root,commands,11)
    from matterweave.minimization import minimize
    result=minimize(s,(ForceOverride((0.,)*3),))
    if not result.converged or result.state.positions!=s.positions:raise AssertionError('static final zero-force minimization must preserve the starting positions')
    (root/'native.json').write_text(json.dumps(dict(positions=result.state.positions,force_norm=result.force_norm,reason=result.reason),indent=2)+'\n');records.append(dict(case=root.name,source_zero_force_minimization_allowed=True,native_static_zero_minimization_allowed=True));return records


def independent():
    rng=Random(94);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);position=tuple(rng.uniform(.1,2.) for k in range(3));velocity=tuple(rng.uniform(-1.,1.) for k in range(3));base=tuple(rng.uniform(-.3,.3) for k in range(3));drive=rng.uniform(-.3,.3);ramp=index%2==0;mask=tuple(bool((index+1)&(1<<k)) for k in range(3));settings=tuple(('drive*(1+.01*s)' if ramp else drive) if active else None for active in mask);s=State((0,),(mass,),(position,),(velocity,));p=ForceOverride(settings,parameters=(('drive',drive),));final=list(velocity_verlet(s,(UniformField(force=base),p),.01,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;dt=D(.01);n=D(16);expected_v=[];expected_x=[]
            for active,b,x,v in zip(mask,base,position,velocity):
                f=D(drive if active else b);slope=D(drive)*D(.01) if active and ramp else D(0);expected_v.append(float(D(v)+(f*dt*n+slope*dt*n*n/2)/D(mass)));expected_x.append(float(D(x)+D(v)*dt*n+(f*dt*dt*n*n/2+slope*dt*dt*(n**3-n)/6)/D(mass)))
            response=p.apply(s,(base,));chosen=tuple(drive if active else b for active,b in zip(mask,base));power=float(sum((D(new)-D(old))*D(v) for new,old,v in zip(chosen,base,velocity)))
        error=max(abs(a-b) for row,target in ((final.positions[0],expected_x),(final.velocities[0],expected_v)) for a,b in zip(row,target));bound=64*ulp(max(1.,*map(abs,expected_v),*map(abs,expected_x)))
        if error>bound or abs(response.mechanical_power_change-power)>4*ulp(max(1.,abs(power))):raise AssertionError('100-digit overridden motion/power')
        records.append(dict(case='100-digit-discrete-ramp-motion-power' if ramp else '100-digit-constant-motion-power',index=index,max_absolute_error=error,rounding_bound=bound))
    s=State((0,),(2.,),((1.,1.,1.),),((1.,-1.,.2),));final=list(velocity_verlet(s,(UniformField(force=(2.,3.,4.)),ForceOverride((None,0.,1.))),.01,100))[-1][0];error=max(abs(a-b) for row,target in ((final.positions[0],(2.5,0.,1.45)),(final.velocities[0],(2.,-1.,.7))) for a,b in zip(row,target))
    if error>3e-14:raise AssertionError('closed partial-force motion')
    records.append(dict(case='closed-preserved-zero-overridden-motion',position=final.positions[0],velocity=final.velocities[0],max_absolute_error=error));final=list(velocity_verlet(s,(UniformField(force=(2.,3.,4.)),ForceOverride((0.,)*3)),.01,100))[-1][0]
    if final.velocities!=s.velocities:raise AssertionError('zero force preserves initial velocity')
    records.append(dict(case='closed-free-drift',velocity=final.velocities[0]));rest=replace(s,velocities=((0.,)*3,));final=list(velocity_verlet(rest,(UniformField(force=(2.,3.,4.)),ForceOverride((0.,)*3)),.01,100))[-1][0]
    if final.positions!=rest.positions or final.velocities!=rest.velocities:raise AssertionError('zero-force initially resting particle remains fixed')
    records.append(dict(case='closed-resting-owner',positions=final.positions));s=State((0,),(2.,),((1.,0.,0.),),((0.,)*3,));errors=[]
    for dt,steps in ((.01,100),(.005,200),(.0025,400)):
        final=list(velocity_verlet(s,(ForceOverride(('-.1*x',None,None)),),dt,steps))[-1][0];errors.append(abs(final.positions[0][0]-cos(sqrt(.05))))
    if not all(3.9<a/b<4.1 for a,b in zip(errors,errors[1:])):raise AssertionError('closed position-dependent force second-order motion')
    records.append(dict(case='closed-harmonic-motion-limit',time=1.,timesteps=(.01,.005,.0025),errors=errors));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    records=[]
    for shape in ('point','sphere','body','mixed'):
        s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=BASE),ForceOverride((None,0.,'drive*(1+.01*s)-.01*vz'),parameters=(('drive',.01),)),UniformField(force=POST));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,94)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials!=terms:raise AssertionError('force override order must survive continuation')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                    if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('force override pressure/energy continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def state(shape,geometry):
        s=fixture() if shape=='point' else shaped(fixture(),shape);s=replace(s,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for shape,geometry,group,(field,force),mode,region in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),FIELDS.items(),('bare','base','post'),('none','moving')):
        s=state(shape,geometry);ids=s.ids if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{field}-{mode}-{region}',s,force,ids=ids,region=region_for(region),base=mode!='bare',post=mode=='post'))
    for shape,geometry,group,(field,force),region,post in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),FIELDS.items(),('none','moving'),(False,True)):
        s=state(shape,geometry);ids=s.ids if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{field}-{region}-{post}',s,force,ids=ids,region=region_for(region),base=True,post=post,dynamic=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits(args),independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(result['source_audits']),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
