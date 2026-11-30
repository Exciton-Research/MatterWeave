"""Sphere rotational drag: source torques/spin and independent decay/power."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,SphereRotationalDrag,IntrinsicTorque,evaluate,velocity_verlet
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_sphere_rotational_drag import system


BASE=(.001,-.002,.003)
MODES=dict(none={},typed=dict(type_scales=((1,.5),(3,-2.))),constant=dict(scale=.5),radius=dict(scale='factor*radius^3',parameters=(('factor',2.),)),spatial=dict(scale='1+.01*s+.1*x'))


def prepare(root,s,gamma,options,ids,compose):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group];commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if compose:commands += ['fix drive all addtorque/atom '+' '.join(map(str,BASE))]
    suffix=''
    if 'type_scales' in options:suffix=''.join(f' scale {kind} {ratio:.17g}' for kind,ratio in options['type_scales'])
    elif 'scale' in options:
        import re
        expression=options['scale'];expression=re.sub(r'\bs\b','step',expression).replace('factor','2') if isinstance(expression,str) else format(expression,'.17g');commands += ['variable dragscale atom "'+expression+'"'];suffix=' scale v_dragscale'
    commands += [f'fix damping selected viscous/sphere {gamma:.17g}'+suffix,'thermo_style custom step pe','thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,gamma,options,*,ids=None,compose=False,dynamic=False,audit=None):
    root=args.out/name;s,commands=prepare(root,s,gamma,options,ids,compose);model=SphereRotationalDrag(gamma,particles=ids,**options);potentials=(IntrinsicTorque(BASE),model) if compose else (model,);columns='id xu yu zu tqx tqy tqz omegax omegay omegaz'
    if dynamic:
        commands += ['fix integrate all nve/sphere','timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));samples=list(velocity_verlet(s,potentials,.0001,8))
    else:
        commands += ['run 0','write_dump all custom before.dump '+columns+' modify sort id format float %.17g'];spins=tuple(tuple(v*(1+.1*(i+1)) for v in row) for i,row in enumerate(s.angular_velocities));current=replace(s,step=1,angular_velocities=spins)
        for i,row in enumerate(spins,1):commands += [f'set atom {i} omega '+' '.join(format(v,'.17g') for v in row)]
        commands += ['reset_timestep 1','run 0','write_dump all custom after.dump '+columns+' modify sort id format float %.17g'];rows=run_source(args,root,commands);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));samples=[(state,evaluate(state,potentials)) for state in (s,current)]
    error=0.;native=[]
    if len(rows)!=len(samples) or len(source)!=len(samples):raise AssertionError('rotational drag source frame count')
    for row,owners,(state,result) in zip(rows,source,samples):
        expected=np.array((result.energy,*np.array(state.positions).ravel(),*np.array(result.torques).ravel(),*np.array(state.angular_velocities).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7:10].ravel()));native.append(dict(step=state.step,positions=state.positions,torques=result.torques,angular_velocities=state.angular_velocities,dissipation_rate=model.dissipation_rate(state)))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        observed=source[-1][:,4:7];expected=np.array(samples[-1][1].torques)
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-12,atol=0.):raise AssertionError('source drag range audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native drag audit must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def setup_audits(args):
    records=[];s=system();s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));root=args.out/'audit-zero-gamma-invalid-scale';s,commands=prepare(root,s,0.,dict(scale='1/x'),None,False);commands += ['run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Divide by 0' not in completed.stdout:raise AssertionError('source evaluates scale with zero gamma')
    result=evaluate(s,(SphereRotationalDrag(0.,scale='1/x'),));(root/'native.json').write_text(json.dumps(dict(torques=result.torques),indent=2)+'\n');records.append(dict(case=root.name,source_rejected=True,native_zero_gamma_inactive=True));root=args.out/'audit-duplicate-types';s,commands=prepare(root,system(),.1,dict(type_scales=((1,.5),(1,2.))),None,False);commands += ['run 0','write_dump all custom owners.dump id tqx tqy tqz modify sort id format float %.17g'];run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids))
    try:SphereRotationalDrag(.1,type_scales=((1,.5),(1,2.)))
    except ValueError as exc:message=str(exc)
    else:raise AssertionError('duplicate native type scale must be rejected')
    expected=tuple(-.2*w for w in s.angular_velocities[0])
    if max(abs(a-b) for a,b in zip(source[0][0,1:],expected))>3e-17:raise AssertionError('source keeps last duplicate scale')
    (root/'native.json').write_text(json.dumps(dict(rejected=message,source_last_scale=2.),indent=2)+'\n');records.append(dict(case=root.name,source_last_scale=2.,native_rejected=True));return records


def independent():
    rng=Random(88);records=[]
    for index in range(36):
        mass=rng.uniform(.1,8.);radius=rng.uniform(.1,1.);gamma=rng.uniform(-.02,.02);scale=rng.uniform(.1,2.);omega=tuple(rng.uniform(-1.,1.) for k in range(3));s=State((0,),(mass,),((0.,)*3,),((0.,)*3,),radii=(radius,),angular_velocities=(omega,));model=SphereRotationalDrag(gamma,scale=scale);final=list(velocity_verlet(s,(model,),.001,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;inertia=D('.4')*D(mass)*D(radius)**2;c=D(gamma)*D(scale)*D(.001)/inertia;factor=(1-c/2)**2*(1-c)**15;expected=tuple(float(D(v)*factor) for v in omega);power=float(sum(D(gamma)*D(scale)*D(v)**2 for v in omega))
        spin_error=max(abs(a-b) for a,b in zip(final.angular_velocities[0],expected));power_error=abs(model.dissipation_rate(s)-power);bound=64*ulp(max(1.,*map(abs,expected)))
        if spin_error>bound or power_error>16*ulp(max(1.,abs(power))):raise AssertionError(('100-digit damped spin',index,spin_error,power_error))
        records.append(dict(case='100-digit-discrete-spin-power',index=index,max_absolute_error=max(spin_error,power_error),spin_error=spin_error,power_error=power_error,rounding_bound=bound))
    s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((0.,0.,1.),));errors=[]
    for dt,steps in ((.01,100),(.005,200),(.0025,400)):
        final=list(velocity_verlet(s,(SphereRotationalDrag(.1),),dt,steps))[-1][0];errors.append(abs(final.angular_velocities[0][2]-exp(-.5)))
    if not all(1.9<a/b<2.1 for a,b in zip(errors,errors[1:])):raise AssertionError('source damping first-order continuous limit')
    records.append(dict(case='closed-exponential-limit',time=1.,timesteps=(.01,.005,.0025),errors=errors));model=SphereRotationalDrag(.1,scale='1+.01*s');final=list(velocity_verlet(s,(model,),.01,8))[-1][0]
    with localcontext() as context:
        context.prec=100;D=Decimal;coefficients=tuple(D(.1)*(1+D(.01)*n)*D(.01)/D('.2') for n in range(9));expected=(1-coefficients[0]/2)*(1-coefficients[-1]/2)
        for c in coefficients[1:-1]:expected*=1-c
    error=abs(final.angular_velocities[0][2]-float(expected))
    if error>3e-15:raise AssertionError('closed varying-coefficient discrete damping')
    records.append(dict(case='100-digit-step-dependent-discrete-spin',max_absolute_error=error,angular_velocity=final.angular_velocities[0]));h=1e-4;torque=evaluate(s,(SphereRotationalDrag(.1),)).torques[0][2];plus=replace(s,angular_velocities=((0.,0.,1+h*torque/.2),));minus=replace(s,angular_velocities=((0.,0.,1-h*torque/.2),));derivative=(plus.rotational_kinetic_energy-minus.rotational_kinetic_energy)/(2*h);error=abs(derivative+.1)
    if error>2e-13:raise AssertionError('closed torque power equals rotational energy derivative')
    records.append(dict(case='closed-spin-power',removed_power=.1,energy_derivative=derivative,max_absolute_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=system();records=[]
    for mode,options in (('none',{}),('typed',dict(type_scales=((1,.5),(2,2.)))),('radius',dict(scale='factor*radius^3*(1+.01*s)',parameters=(('factor',2.),)))):
        model=SphereRotationalDrag(.01,**options)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,88)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**controls));name='ensemble-'+mode+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials[1]!=model:raise AssertionError('rotational drag settings restored')
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('exact dissipative sphere continuation')
            records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=system();records=[];audits=[]
    def state(geometry):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for geometry,group,gamma,(mode,options),compose in product(('orthogonal','skew','unwrapped'),('all','half','empty'),(-.01,0.,.01,.1),MODES.items(),(False,True)):
        s=state(geometry);ids=None if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{geometry}-{group}-{gamma}-{mode}-{compose}',s,gamma,options,ids=ids,compose=compose))
    for geometry,group,gamma,(mode,options),compose in product(('orthogonal','skew'),('all','half'),(-.01,.01,.1),MODES.items(),(False,True)):
        s=state(geometry);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{geometry}-{group}-{gamma}-{mode}-{compose}',s,gamma,options,ids=ids,compose=compose,dynamic=True))
    s=State((0,),(1.,),((1.,1.,1.),),((0.,)*3,),Cell((8.,)*3),radii=(.5,),angular_velocities=((1e-300,0.,0.),));audits.append(compare(args,'audit-coefficient-overflow',s,1e308,dict(type_scales=((1,2.),)),audit='coefficient-overflow-before-angular-velocity'));s=replace(s,masses=(1e-300,),angular_velocities=((1e150,0.,0.),));audits.append(compare(args,'audit-coefficient-underflow',s,1e-300,dict(type_scales=((1,1e-100),)),audit='coefficient-underflow-before-angular-velocity'));audits.extend(setup_audits(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
