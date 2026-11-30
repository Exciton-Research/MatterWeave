#!/usr/bin/env python3
"""FIRE/ABC-FIRE source endpoints and independent adaptive recurrences."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (State,Cell,ParticleSprings,UniformField,FIRESettings,
    MinimizationSettings,minimize,evaluate)
from benchmarks.projected_minimization import projection,MASKS,DIRECTIONS,analytic
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture
from tests.test_projected_minimization import MOVES
from tests.test_fire import recurrence


def compare(args,scheme,abc,fast,shape,group,kind,geometry,dt,steps=60):
    name=f'{scheme}-abc{abc}-fast{fast}-{shape}-{group}-{kind}-{geometry}-dt{dt}-n{steps}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);reference=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3),types=(1,2,3,4),charges=(0.,)*4)
    if kind=='average':reference=replace(reference,masses=(1.,)*4)
    if shape=='sphere':reference=replace(reference,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);write_spheres(root/'system.data',reference);style='sphere'
    else:write_points(root/'system.data',reference,{});style='full'
    ids=reference.ids if group=='all' else reference.ids[::2] if group=='half' else ();p=projection(kind,1,ids);spring=ParticleSprings.from_state(reference,stiffness=3.);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','group selected id '+' '.join(str(pid+1) for pid in ids) if ids else 'group selected empty','fix spring all spring/self 3','fix_modify spring energy yes']
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(reference.masses,1))
    start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7)
    for i,move in enumerate(MOVES,1):commands.extend([f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete'])
    if kind=='average':spec=' '.join('NULL' if v is None else '0' for v in MASKS[1]);style='aveforce'
    else:spec=' '.join(format(v,'.17g') for v in DIRECTIONS[1]);style='lineforce'
    options=FIRESettings(integrator=scheme,abcfire=abc,delaystep=3 if fast else 20,halfstepback=not fast,initialdelay=not fast);commands.extend(['fix project selected '+style+' '+spec,'reset_timestep 7',f'timestep {dt:.17g}','min_style fire',f'min_modify dmax 10 integrator {scheme} abcfire {"yes" if abc else "no"} delaystep {options.delaystep} halfstepback {"yes" if options.halfstepback else "no"} initialdelay {"yes" if options.initialdelay else "no"}','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g',f'minimize 0 0 {steps} 100000']);source=run_source(args,root,commands,width=4);owners=dump_rows(root/'owners.dump',4);models=(spring,p);settings=MinimizationSettings(method='fire',dt=dt,dmax=10.,ftol=0.,maxiter=steps,maxeval=10000,fire=options);result=minimize(start,models,settings);errors=np.zeros(3)
    if len(source)!=steps+1 or len(owners)!=len(source):raise AssertionError(('source FIRE trace count',name,len(source)))
    for index,(state,out) in ((0,(start,evaluate(start,models))),(-1,(result.state,result.evaluation))):
        atoms=owners[index];errors=np.maximum(errors,[np.max(abs(atoms[:,1:4]-state.positions)),np.max(abs(atoms[:,4:7]-out.forces)),abs(source[index][1]-out.energy)])
    if not np.isfinite(errors).all() or max(errors)>2e-9:raise AssertionError(('FIRE matched endpoints',name,errors))
    if result.state.velocities!=start.velocities or result.state.step!=7 or result.state.angular_velocities!=start.angular_velocities:raise AssertionError('FIRE retains real MD phase')
    (root/'native.json').write_text(json.dumps(dict(positions=result.state.positions,forces=result.evaluation.forces,energy=result.evaluation.energy,iterations=result.iterations,evaluations=result.evaluations,reason=result.reason),indent=2)+'\n');row=dict(case=name,frames=2,source_trace_frames=len(source),native_iterations=result.iterations,source_iterations=steps,max_position_error=float(errors[0]),max_force_error=float(errors[1]),max_energy_error=float(errors[2]));print(json.dumps(row),flush=True);return row


def independent():
    reference=State((0,),(1.,),((0.,)*3,),((.1,.2,.3),));start=replace(reference,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(reference,stiffness=1.);records=[]
    for scheme,abc,flags,n in product(('eulerimplicit','verlet','leapfrog','eulerexplicit'),(False,True),((False,False),(True,True)),(1,2,7,20,50)):
        halfback,initialdelay=flags;options=FIRESettings(integrator=scheme,abcfire=abc,delaystep=3,halfstepback=halfback,initialdelay=initialdelay);r=minimize(start,[spring],MinimizationSettings(method='fire',dt=.1,dmax=100.,ftol=0.,maxiter=n,fire=options));wanted=recurrence(n,scheme,abc,halfback=halfback,initialdelay=initialdelay);error=abs(r.state.positions[0][0]-wanted)
        if error>2e-13:raise AssertionError(('100-digit adaptive FIRE recurrence',scheme,abc,flags,n,error))
        records.append(dict(case='100-digit-adaptive-recurrence',integrator=scheme,abcfire=abc,halfstepback=halfback,initialdelay=initialdelay,iterations=n,position_error=error))
    return records


def audits(args):
    records=[]
    for name,mass,force,x,dt,steps,maxeval in (('force-square-cutoff',1.,1e-11,1e-11,.1,2,1000),('power-underflow',1.,1e-200,1e-200,.1,2,1000),('combined-mass-kick',1e300,1e300,1e-200,1e-100,1,1000),('evaluation-budget',1.,1.,1.,.01,4,1)):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);state=State((0,),(mass,),((x,0.,0.),),((0.,)*3,),Cell((8.,)*3));write_points(root/'system.data',state,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix field all addforce {force:.17g} 0 0','fix_modify field energy yes',f'timestep {dt:.17g}','min_style fire','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1',f'minimize 0 0 {steps} {maxeval}','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,width=4);atoms=dump_rows(root/'final.dump',1)[0];r=minimize(state,[UniformField(force=(force,0.,0.))],MinimizationSettings(method='fire',dt=dt,ftol=0.,maxiter=steps,maxeval=maxeval));source=float(atoms[0,1]);native=r.state.positions[0][0]
        if name=='force-square-cutoff':wanted_source,wanted_native=1.025,1.0275
        elif name=='power-underflow':wanted_source,wanted_native=1.015,1.0275
        elif name=='combined-mass-kick':wanted_source,wanted_native=1.,2.
        else:
            if r.iterations or r.evaluations!=1 or int(rows[-1][0])!=steps:raise AssertionError('source FIRE omits evaluation-budget stop')
            wanted_source=source/x;wanted_native=1.
        if abs(source/x-wanted_source)>2e-14 or abs(native/x-wanted_native)>2e-14:raise AssertionError(('separate FIRE source audit',name,source/x,native/x))
        records.append(dict(case=name,source_position=source,native_position=native,source_iterations=int(rows[-1][0]),native_iterations=r.iterations,native_evaluations=r.evaluations))
    return records


def additional_audits(args):
    records=[]
    for abc,force in ((False,1.),(True,2.)):
        name='actual-displacement-cap-abc'+str(abc);root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);state=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,),Cell((8.,)*3));write_points(root/'system.data',state,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix field all addforce {force:.17g} 0 0','fix_modify field energy yes','timestep .1','min_style fire','min_modify dmax .01 abcfire '+('yes' if abc else 'no'),'thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','minimize 0 0 2 1000'];run_source(args,root,commands,width=4);atoms=dump_rows(root/'owners.dump',1);r=minimize(state,[UniformField(force=(force,0.,0.))],MinimizationSettings(method='fire',dt=.1,dmax=.01,ftol=0.,maxiter=2,fire=FIRESettings(abcfire=abc)));steps=[abs(float(b[0,1]-a[0,1])) for a,b in zip(atoms,atoms[1:])]
        if max(steps)<=.01+1e-14 or r.state.positions[0][0]-1.>.02+1e-14:raise AssertionError('native bounds actual FIRE displacement')
        records.append(dict(case=name,source_position=float(atoms[-1][0,1]),native_position=r.state.positions[0][0],source_max_step=max(steps),native_total_displacement=r.state.positions[0][0]-1.,dmax=.01))
    name='unequal-mass-average-subspace';root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,2.),((1.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3),types=(1,2));write_points(root/'system.data',state,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','group left id 1','group right id 2','fix first left addforce 1 0 0','fix second right addforce 3 0 0','fix_modify first energy yes','fix_modify second energy yes','fix project all aveforce 0 NULL NULL','timestep .1','min_style fire','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','minimize 0 0 1 1000','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g'];run_source(args,root,commands,width=4);atoms=dump_rows(root/'final.dump',2)[0];models=(UniformField(force=(1.,0.,0.),particles=(0,)),UniformField(force=(3.,0.,0.),particles=(1,)),projection('average',0,state.ids));r=minimize(state,models,MinimizationSettings(method='fire',dt=.1,ftol=0.,maxiter=1));source_gap=float(atoms[1,1]-atoms[0,1]);native_gap=r.state.positions[1][0]-r.state.positions[0][0]
    if abs(source_gap-.99)>1e-14 or abs(native_gap-1.)>1e-14:raise AssertionError('native static subspace includes mass-preconditioned velocity')
    records.append(dict(case=name,source_gap=source_gap,native_gap=native_gap,initial_gap=1.));return records


def native_validation(args):
    from matterweave import (DipoleField,UniformField,Rattle,HarmonicBonds,ChargeEquilibration,
        NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
    from matterweave.array_md import periodic_md
    from matterweave.native import potential_spec
    from benchmarks.mdr import continuation
    from tests.test_projected_minimization import system
    from tests.test_orientation_minimization import system as rotor
    tails=[];checks=[];settings=MinimizationSettings(method='fire',dt=.05,ftol=1e-10,maxiter=20000,maxeval=40000);baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    def finish(name,state,models,options,constraints=None):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,dt=.0001,steps=8,pressure=True,constraints=constraints,**options));continuation(args.out/(name+'.npz'),frames,mid=4);tails.append(dict(case=name,frames=len(frames),exact_restart=True))
    for shape in ('point','sphere','body','mixed'):
        reference,start,spring=system(shape);result=minimize(start,[spring],settings)
        if not result.converged or result.force_norm>settings.ftol:raise AssertionError('finite-shape FIRE relaxation')
        for name,options in baths:finish(shape+'-'+name,result.state,[spring],options)
    reference,start,_=system();stiffnesses=(.5,1.,2.,3.);springs=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(pid,)) for pid,k in zip(reference.ids,stiffnesses))
    for kind,variant,group in product(('freeze','average','line','plane'),range(2),('all','half')):
        ids=reference.ids if group=='all' else reference.ids[::2];p=projection(kind,variant,ids);result=minimize(start,(*springs,p),settings);wanted=analytic(reference,start,p,stiffnesses);error=float(np.max(abs(np.asarray(wanted)-result.state.positions)))
        if not result.converged or error>2e-9:raise AssertionError(('100-digit projected FIRE endpoint',kind,variant,group,result.reason,error))
        checks.append(dict(case='100-digit-projected-endpoint',kind=kind,variant=variant,group=group,max_position_error=error,force_norm=result.force_norm))
    state=rotor();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));result=minimize(state,[field],replace(settings,dt=.03,rotation_scale=.3,ftol=1e-8));error=abs(result.evaluation.energy+np.sqrt(.2**2+.3**2+.4**2))
    if not result.converged or error>1e-14:raise AssertionError('closed FIRE dipolar orientation minimum')
    checks.append(dict(case='closed-dipolar-rotor-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths:finish('relaxed-rotor-'+name,result.state,[field],options)
    state=State((0,1),(1.,3.),((2.,1.5,2.),(2.,2.5,2.)),((0.,)*3,)*2,Cell((8.,)*3));models=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];constraint=Rattle(((0,1,1.),));result=minimize(state,models,replace(settings,dt=.1,ftol=1e-8),constraints=constraint);error=abs(result.evaluation.energy+.01)
    if not result.converged or error>2e-12:raise AssertionError('closed FIRE distance-constrained dimer')
    checks.append(dict(case='closed-constrained-dimer-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths[:3]:finish('constrained-'+name,result.state,models,options,constraint)
    reference=State((0,1),(1.,2.),((2.,2.,2.),(3.5,2.,2.)),((.01,.02,.03),(-.01,-.02,-.03)),Cell((8.,)*3),types=(1,2),charges=(.2,-.2));start=replace(reference,positions=((1.9,2.1,2.),(3.6,1.9,2.)));models=[ParticleSprings.from_state(reference,stiffness=10.),ChargeEquilibration(((1,-1.,8.),(2,1.,8.)),cutoff=3.)];result=minimize(start,models,replace(settings,dt=.01,ftol=1e-8));fresh=evaluate(result.state,models)
    if not result.converged or result.state.charges!=fresh.charges or result.evaluation!=fresh:raise AssertionError('FIRE returns the relaxed charge phase')
    for name,options in baths[:4]:finish('relaxed-charges-'+name,result.state,models,options)
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    reference,start,spring=system();path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='fire',dt=.03,ftol=1e-8,maxiter=10000)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('FIRE protocol tail count')
    for a,b in zip(after,frames[3:]):
        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('FIRE protocol pressure phase')
    tails.append(dict(case='deleted-input-minimize-and-dynamics',frames=len(frames),exact_restart=True))
    return tails,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for values in product(('eulerimplicit','verlet','leapfrog','eulerexplicit'),(False,True),(False,True),('point','sphere'),('all','half','empty'),('average','line'),('orthogonal','skew'),(.02,.1)):records.append(compare(args,*values))
    for scheme,abc,steps in product(('eulerimplicit','verlet','leapfrog','eulerexplicit'),(False,True),(1,2,7,20)):records.append(compare(args,scheme,abc,False,'point','all','average','orthogonal',.1,steps))
    checks=independent();source_audits=audits(args)+additional_audits(args);tails,extra=native_validation(args);checks.extend(extra);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,source_audits=source_audits,native_continuations=tails);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),source_audits=len(source_audits),exact_continuations=len(tails))),flush=True)


if __name__=='__main__':main()
