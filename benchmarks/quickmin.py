#!/usr/bin/env python3
"""QuickMin iteration paths, static subspaces and independent artificial dynamics."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import hypot
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (State,Cell,ParticleSprings,UniformField,MinimizationSettings,
    minimize,evaluate)
from benchmarks.projected_minimization import projection,MASKS,DIRECTIONS,analytic
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture
from tests.test_projected_minimization import MOVES


class Recorder:
    def __init__(self,models):self.models=models;self.rows=[]
    def evaluate(self,state):
        result=evaluate(state,self.models);self.rows.append((state,result));return result


def compare(args,shape,geometry,group,kind,variant,stiffness,dt,*,unequal=False):
    name=f'{shape}-{geometry}-{group}-{kind}-{variant}-{stiffness}-dt{dt}'+('-unequal' if unequal else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);reference=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3),types=(1,2,3,4),charges=(0.,)*4)
    if geometry=='unwrapped':reference=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,reference.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(reference.positions)))
    if shape=='sphere':reference=replace(reference,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)
    if shape=='sphere':write_spheres(root/'system.data',reference);style='sphere'
    else:write_points(root/'system.data',reference,{});style='full'
    ids=reference.ids if group=='all' else reference.ids[::2] if group=='half' else ();p=projection(kind,variant,ids);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','group selected id '+' '.join(str(pid+1) for pid in ids) if ids else 'group selected empty']
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(reference.masses,1))
    if unequal:
        models=(ParticleSprings.from_state(reference,stiffness=.5,particles=(0,1)),ParticleSprings.from_state(reference,stiffness=2.,particles=(2,3)));commands.extend(['group soft id 1 2','group hard id 3 4','fix softspring soft spring/self .5','fix hardspring hard spring/self 2','fix_modify softspring energy yes','fix_modify hardspring energy yes'])
    else:models=(ParticleSprings.from_state(reference,stiffness=stiffness),);commands.extend([f'fix spring all spring/self {stiffness:.17g}','fix_modify spring energy yes'])
    start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7)
    for i,move in enumerate(MOVES,1):commands.extend([f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete'])
    if kind in ('freeze','average'):spec=' '.join('NULL' if v is None else '0' for v in MASKS[variant]);source_style='setforce' if kind=='freeze' else 'aveforce'
    else:spec=' '.join(format(v,'.17g') for v in DIRECTIONS[variant]);source_style=kind+'force'
    cap=.01 if variant==0 else .1;iterations=60;commands.extend(['fix project selected '+source_style+' '+spec,'reset_timestep 7',f'timestep {dt:.17g}','min_style quickmin',f'min_modify dmax {cap:.17g}','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g',f'minimize 0 0 {iterations} 10000']);source=run_source(args,root,commands,width=4);owners=dump_rows(root/'owners.dump',4);record=Recorder(models);settings=MinimizationSettings(method='quickmin',dt=dt,dmax=cap,ftol=0.,maxiter=iterations,maxeval=iterations+1);result=minimize(start,(record,p),settings);trace=list(record.rows)
    if len(source)!=iterations+1 or len(owners)!=len(source):raise AssertionError(('source QuickMin trace length',name,len(source),len(owners)))
    trace.extend([trace[-1]]*(len(source)-len(trace)));errors=np.zeros(3);native=[]
    for index,(row,atoms,(state,out)) in enumerate(zip(source,owners,trace)):
        forces,_=p._modify_forces(state,out.forces,out.torques);errors=np.maximum(errors,[np.max(abs(atoms[:,1:4]-state.positions)),np.max(abs(atoms[:,4:7]-forces)),abs(row[1]-out.energy)]);native.append(dict(iteration=index,positions=state.positions,forces=forces,energy=out.energy))
    if not np.isfinite(errors).all() or max(errors)>1e-9:raise AssertionError((name,'QuickMin iteration path',errors))
    if result.state.velocities!=start.velocities or result.state.step!=7 or result.state.angular_velocities!=start.angular_velocities:raise AssertionError('QuickMin retains real MD phase')
    (root/'native.json').write_text(json.dumps(dict(iterations=result.iterations,evaluations=result.evaluations,reason=result.reason,trace=native),indent=2)+'\n');row=dict(case=name,frames=len(source),max_position_error=float(errors[0]),max_force_error=float(errors[1]),max_energy_error=float(errors[2]),native_iterations=result.iterations,source_iterations=iterations);print(json.dumps(row),flush=True);return row


def tiny_displacements(args):
    name='small-force-momentum-growth';root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),),Cell((8.,)*3));force=1e-13;dt=.01;steps=20;write_points(root/'system.data',state,{})
    commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix field all addforce {force:.17g} 0 0','fix_modify field energy yes',f'timestep {dt:.17g}','min_style quickmin','min_modify dmax .1','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g',f'minimize 0 0 {steps} 1000'];source=run_source(args,root,commands,width=4);owners=dump_rows(root/'owners.dump',1);record=Recorder((UniformField(force=(force,0.,0.)),));result=minimize(state,(record,),MinimizationSettings(method='quickmin',dt=dt,ftol=0.,maxiter=steps,maxeval=steps+1));errors=np.zeros(3);native=[]
    if len(source)!=steps+1 or len(record.rows)!=len(source) or result.iterations!=steps:raise AssertionError('small forces must build artificial momentum before coordinates can move')
    for index,(row,atoms,(snapshot,out)) in enumerate(zip(source,owners,record.rows)):
        errors=np.maximum(errors,[np.max(abs(atoms[:,1:4]-snapshot.positions)),np.max(abs(atoms[:,4:7]-out.forces)),abs(row[1]-out.energy)]);native.append(dict(iteration=index,positions=snapshot.positions,forces=out.forces,energy=out.energy))
    if max(errors)>1e-25 or result.state.positions[0][0]<=1.:raise AssertionError(('small-force QuickMin source path',errors))
    (root/'native.json').write_text(json.dumps(dict(iterations=result.iterations,evaluations=result.evaluations,reason=result.reason,trace=native),indent=2)+'\n');row=dict(case=name,frames=len(source),max_position_error=float(errors[0]),max_force_error=float(errors[1]),max_energy_error=float(errors[2]),native_iterations=result.iterations,source_iterations=steps);print(json.dumps(row),flush=True);return row


def independent():
    rng=Random(119);records=[]
    for index in range(24):
        count=1+index%4;mass=tuple(rng.uniform(.3,3.) for i in range(count));stiffness=tuple(rng.uniform(.2,3.) for i in range(count));positions=tuple(tuple(rng.uniform(-.7,.7) for k in range(3)) for i in range(count));reference=State(range(count),mass,((0.,)*3,)*count,((.1,.2,.3),)*count);start=replace(reference,positions=positions);models=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(i,)) for i,k in enumerate(stiffness));dt=(.01,.05,.2)[index%3];cap=(.01,.1,1.)[index%3];steps=20+index%3*10;result=minimize(start,models,MinimizationSettings(method='quickmin',dt=dt,dmax=cap,ftol=0.,maxiter=steps,maxeval=steps+1))
        with localcontext() as context:
            context.prec=100;D=Decimal;x=[[D(v) for v in row] for row in positions];v=[[D(0)]*3 for i in range(count)];m=list(map(D,mass));ks=list(map(D,stiffness))
            for _ in range(steps):
                f=[[-k*a for a in row] for row,k in zip(x,ks)];dot=sum(a*b for row,other in zip(v,f) for a,b in zip(row,other));square=sum(a*a for row in f for a in row);scale=dot/square if square and dot>=0 else D(0);v=[[scale*a for a in row] for row in f];largest=max(abs(a) for row in v for a in row);move=min(D(dt),D(cap)/largest) if largest else D(dt);x=[[a+move*b for a,b in zip(row,other)] for row,other in zip(x,v)];v=[[a+move*b/massone for a,b in zip(row,other)] for row,other,massone in zip(v,f,m)]
            expected=tuple(tuple(map(float,row)) for row in x);energy=float(sum(k*a*a/2 for row,k in zip(x,ks) for a in row))
        error=float(np.max(abs(np.asarray(expected)-result.state.positions)));energy_error=abs(energy-result.evaluation.energy)
        if max(error,energy_error)>2e-12:raise AssertionError(('100-digit QuickMin path',index,error,energy_error))
        records.append(dict(case='100-digit-damped-quadratic-path',index=index,iterations=steps,dt=dt,dmax=cap,max_position_error=error,energy_error=energy_error))
    return records


def audits(args):
    records=[]
    for name,mass,force,dt,maxiter,maxeval in (('combined-mass-kick',1e300,1e300,1e-100,2,20),('evaluation-budget',1.,1.,.01,4,1)):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);s=State((0,),(mass,),((1e-200 if name=='combined-mass-kick' else 1.,0.,0.),),((0.,)*3,),Cell((8.,)*3));write_points(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix field all addforce {force:.17g} 0 0','fix_modify field energy yes',f'timestep {dt:.17g}','min_style quickmin','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1',f'minimize 0 0 {maxiter} {maxeval}','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,width=4);owners=dump_rows(root/'final.dump',1)[0];result=minimize(s,[UniformField(force=(force,0.,0.))],MinimizationSettings(method='quickmin',dt=dt,ftol=0.,maxiter=maxiter,maxeval=maxeval));observed=float(owners[0,1])
        if name=='combined-mass-kick':
            if observed!=s.positions[0][0] or abs(result.state.positions[0][0]/s.positions[0][0]-2.)>1e-14:raise AssertionError('source separate dt/mass loses finite kick')
        elif int(rows[-1][0])!=4 or result.iterations or result.evaluations!=1 or result.reason!='evaluation limit':raise AssertionError('source QuickMin ignores maximum evaluation budget')
        records.append(dict(case=name,source_position=observed,native_position=result.state.positions[0][0],source_iterations=int(rows[-1][0]),native_iterations=result.iterations,native_evaluations=result.evaluations))
    return records


def native_validation(args):
    from matterweave import (DipoleField,UniformField,Rattle,HarmonicBonds,ChargeEquilibration,
        NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
    from matterweave.array_md import periodic_md
    from matterweave.native import potential_spec
    from benchmarks.mdr import continuation
    from tests.test_projected_minimization import system
    from tests.test_orientation_minimization import system as rotor
    tails=[];checks=[];settings=MinimizationSettings(method='quickmin',dt=.05,ftol=1e-10,maxiter=20000,maxeval=40000);baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    def finish(name,state,models,options,constraints=None):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,dt=.0001,steps=8,pressure=True,constraints=constraints,**options));continuation(args.out/(name+'.npz'),frames,mid=4);tails.append(dict(case=name,frames=len(frames),exact_restart=True))
    for shape in ('point','sphere','body','mixed'):
        reference,start,spring=system(shape);result=minimize(start,[spring],settings)
        if not result.converged or result.force_norm>settings.ftol:raise AssertionError('finite-shape QuickMin relaxation')
        for name,options in baths:finish(shape+'-'+name,result.state,[spring],options)
    reference,start,_=system();stiffnesses=(.5,1.,2.,3.);springs=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(pid,)) for pid,k in zip(reference.ids,stiffnesses))
    for kind,variant,group in product(('freeze','average','line','plane'),range(2),('all','half')):
        ids=reference.ids if group=='all' else reference.ids[::2];p=projection(kind,variant,ids);result=minimize(start,(*springs,p),settings);wanted=analytic(reference,start,p,stiffnesses);error=float(np.max(abs(np.asarray(wanted)-result.state.positions)))
        if not result.converged or error>2e-9:raise AssertionError(('100-digit projected QuickMin endpoint',kind,variant,group,result.reason,error))
        checks.append(dict(case='100-digit-projected-endpoint',kind=kind,variant=variant,group=group,max_position_error=error,force_norm=result.force_norm))
    state=rotor();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));result=minimize(state,[field],replace(settings,dt=.03,rotation_scale=.3,ftol=1e-8));error=abs(result.evaluation.energy+np.sqrt(.2**2+.3**2+.4**2))
    if not result.converged or error>1e-14:raise AssertionError('closed QuickMin dipolar orientation minimum')
    checks.append(dict(case='closed-dipolar-rotor-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths:finish('relaxed-rotor-'+name,result.state,[field],options)
    state=State((0,1),(1.,3.),((2.,1.5,2.),(2.,2.5,2.)),((0.,)*3,)*2,Cell((8.,)*3));models=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];constraint=Rattle(((0,1,1.),));result=minimize(state,models,replace(settings,dt=.1,ftol=1e-8),constraints=constraint);error=abs(result.evaluation.energy+.01)
    if not result.converged or error>2e-12:raise AssertionError('closed QuickMin distance-constrained dimer')
    checks.append(dict(case='closed-constrained-dimer-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths[:3]:finish('constrained-'+name,result.state,models,options,constraint)
    reference=State((0,1),(1.,2.),((2.,2.,2.),(3.5,2.,2.)),((.01,.02,.03),(-.01,-.02,-.03)),Cell((8.,)*3),types=(1,2),charges=(.2,-.2));start=replace(reference,positions=((1.9,2.1,2.),(3.6,1.9,2.)));models=[ParticleSprings.from_state(reference,stiffness=10.),ChargeEquilibration(((1,-1.,8.),(2,1.,8.)),cutoff=3.)];result=minimize(start,models,replace(settings,dt=.01,ftol=1e-8));fresh=evaluate(result.state,models)
    if not result.converged or result.state.charges!=fresh.charges or result.evaluation!=fresh:raise AssertionError('QuickMin returns the relaxed charge phase')
    for name,options in baths[:4]:finish('relaxed-charges-'+name,result.state,models,options)
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    reference,start,spring=system();path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='quickmin',dt=.03,ftol=1e-8,maxiter=10000)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('QuickMin protocol tail count')
    for a,b in zip(after,frames[3:]):
        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('QuickMin protocol pressure phase')
    tails.append(dict(case='deleted-input-minimize-and-dynamics',frames=len(frames),exact_restart=True))
    from math import sin,cos,sqrt
    state=State((0,),(1e-308,),((0.,)*3,),((0.,)*3,),semiaxes=((1e100,)*3,),quaternions=((1.,.7e-200,.7e-200,0.),),angular_momenta=((0.,)*3,));field=DipoleField((0.,0.,1e308),((1,0.,0.,1.),));result=minimize(state,[field],MinimizationSettings(method='quickmin',dt=1e-108,ftol=0.,maxiter=2));wanted=(cos(.05),-sin(.05)/sqrt(2.),-sin(.05)/sqrt(2.),0.);error=max(abs(a-b) for a,b in zip(result.state.quaternions[0],wanted))
    if error>1e-14 or not np.isfinite(result.evaluation.energy):raise AssertionError('closed scaled angular cap with overflowing raw norm')
    checks.append(dict(case='closed-scaled-angular-cap',max_quaternion_error=error,iterations=result.iterations,energy_finite=True));return tails,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for shape,geometry,group,kind,variant,stiffness,dt in product(('point','sphere'),('orthogonal','skew'),('all','half','empty'),('freeze','average','line','plane'),range(2),(.2,3.),(.02,.1)):records.append(compare(args,shape,geometry,group,kind,variant,stiffness,dt))
    for geometry,group,kind,dt in product(('orthogonal','unwrapped'),('all','half','empty'),('average','line'),(.02,.1)):records.append(compare(args,'point',geometry,group,kind,1,1.,dt,unequal=True))
    records.append(tiny_displacements(args));checks=independent();source_audits=audits(args);tails,extra=native_validation(args);checks.extend(extra);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,source_audits=source_audits,native_continuations=tails);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),source_audits=len(source_audits),exact_continuations=len(tails))),flush=True)


if __name__=='__main__':main()
