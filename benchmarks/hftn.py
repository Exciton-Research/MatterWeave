#!/usr/bin/env python3
"""Hessian-free Newton endpoints, independent minima and source edge cases."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,ParticleSprings,MinimizationSettings,minimize,evaluate
from benchmarks.projected_minimization import projection,MASKS,DIRECTIONS,analytic
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture
from tests.test_projected_minimization import MOVES


def compare(args,shape,geometry,group,kind,variant,stiffness):
    name=f'{shape}-{geometry}-{group}-{kind}-{variant}-{stiffness}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);reference=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3),types=(1,2,3,4),charges=(0.,)*4)
    if shape=='sphere':reference=replace(reference,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);write_spheres(root/'system.data',reference);style='sphere'
    else:write_points(root/'system.data',reference,{});style='full'
    ids=reference.ids if group=='all' else reference.ids[::2] if group=='half' else ();p=projection(kind,variant,ids);spring=ParticleSprings.from_state(reference,stiffness=stiffness);models=(spring,p);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','group selected id '+' '.join(str(pid+1) for pid in ids) if ids else 'group selected empty',f'fix spring all spring/self {stiffness:.17g}','fix_modify spring energy yes']
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(reference.masses,1))
    start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7)
    for i,move in enumerate(MOVES,1):commands.extend([f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete'])
    if kind in ('freeze','average'):spec=' '.join('NULL' if v is None else '0' for v in MASKS[variant]);style='setforce' if kind=='freeze' else 'aveforce'
    else:spec=' '.join(format(v,'.17g') for v in DIRECTIONS[variant]);style=kind+'force'
    tolerance=1e-7;commands.extend(['fix project selected '+style+' '+spec,'reset_timestep 7','min_style hftn','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g',f'minimize 0 {tolerance:.17g} 1000 100000']);source=run_source(args,root,commands,width=4);owners=dump_rows(root/'owners.dump',4);result=minimize(start,models,MinimizationSettings(method='hftn',ftol=tolerance,maxiter=1000,maxeval=10000));wanted=np.asarray(analytic(reference,start,p,(stiffness,)*4));source_positions=owners[-1][:,1:4];native_positions=np.asarray(result.state.positions);bound=2*tolerance/stiffness;errors=np.asarray([np.max(abs(source_positions-native_positions)),np.max(abs(owners[-1][:,4:7]-result.evaluation.forces)),abs(source[-1][1]-result.evaluation.energy)]);source_error=float(np.max(abs(source_positions-wanted)));native_error=float(np.max(abs(native_positions-wanted)))
    if not result.converged or source[-1][2]>tolerance*1.001 or max(source_error,native_error)>bound or not np.isfinite(errors).all():raise AssertionError(('matched Newton relaxed endpoints',name,result.reason,source[-1],errors,source_error,native_error))
    if result.state.velocities!=start.velocities or result.state.step!=7 or result.state.angular_velocities!=start.angular_velocities:raise AssertionError('Newton retains physical MD phase')
    (root/'native.json').write_text(json.dumps(dict(positions=result.state.positions,forces=result.evaluation.forces,energy=result.evaluation.energy,iterations=result.iterations,evaluations=result.evaluations,reason=result.reason,analytic_positions=wanted.tolist()),indent=2)+'\n');row=dict(case=name,frames=1,source_trace_frames=len(source),native_iterations=result.iterations,source_iterations=int(source[-1][0]-7),source_force_norm=source[-1][2],native_force_norm=result.force_norm,force_tolerance=tolerance,source_analytic_position_error=source_error,native_analytic_position_error=native_error,max_position_error=float(errors[0]),max_force_error=float(errors[1]),max_energy_error=float(errors[2]));print(json.dumps(row),flush=True);return row


def nonlinear(args,shape,separation):
    from matterweave import LennardJones
    from math import dist
    name=f'nonlinear-lj-{shape}-{separation}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,3.),((2.,2.,2.),(2.+separation,2.,2.)),((.1,.2,.3),)*2,Cell((8.,)*3),types=(1,2))
    if shape=='sphere':state=replace(state,radii=(.2,)*2,angular_velocities=((.1,.2,.3),)*2);write_spheres(root/'system.data',state);style='sphere'
    else:write_points(root/'system.data',state,{});style='full'
    commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes','neighbor .3 nsq']
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(state.masses,1))
    commands.extend(['min_style hftn','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','minimize 0 1e-7 1000 100000','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g']);source=run_source(args,root,commands,width=4);atoms=dump_rows(root/'final.dump',2)[0];model=LennardJones();r=minimize(state,[model],MinimizationSettings(method='hftn',ftol=1e-7));source_error=abs(float(np.linalg.norm(atoms[1,1:4]-atoms[0,1:4]))-2**(1/6));native_error=abs(dist(*r.state.positions)-2**(1/6));errors=[float(np.max(abs(atoms[:,1:4]-r.state.positions))),float(np.max(abs(atoms[:,4:7]-r.evaluation.forces))),abs(source[-1][1]-r.evaluation.energy)]
    if not r.converged or source[-1][2]>1.001e-7 or max(source_error,native_error)>3e-9:raise AssertionError(('closed LJ Newton source/native minimum',name,source[-1],r.reason,source_error,native_error))
    (root/'native.json').write_text(json.dumps(dict(positions=r.state.positions,forces=r.evaluation.forces,energy=r.evaluation.energy,iterations=r.iterations,evaluations=r.evaluations,reason=r.reason),indent=2)+'\n');row=dict(case=name,frames=1,source_trace_frames=len(source),native_iterations=r.iterations,source_iterations=int(source[-1][0]),source_force_norm=source[-1][2],native_force_norm=r.force_norm,force_tolerance=1e-7,source_analytic_distance_error=source_error,native_analytic_distance_error=native_error,max_position_error=errors[0],max_force_error=errors[1],max_energy_error=errors[2]);print(json.dumps(row),flush=True);return row


class Quadratic:
    def __init__(self,target,matrix,scale,offset):self.target=target;self.matrix=matrix;self.scale=scale;self.offset=offset
    def evaluate(self,state):
        from matterweave import Evaluation
        x=tuple(a-b for a,b in zip(state.positions[0],self.target));force=tuple(-self.scale*fsum(a*b for a,b in zip(row,x)) for row in self.matrix);return Evaluation(self.offset-.5*fsum(a*b for a,b in zip(x,force)),(force,))


def independent():
    rng=Random(121);records=[]
    for index in range(32):
        target=tuple(rng.uniform(-.5,.5) for _ in range(3));x=tuple(a+rng.uniform(-1.,1.) for a in target);basis=tuple(tuple(rng.uniform(-1.,1.) for _ in range(3)) for _ in range(3));matrix=tuple(tuple(fsum(row[i]*row[j] for row in basis)+(1. if i==j else 0.) for j in range(3)) for i in range(3));scale=(1e-200,1e-10,1.,1e200)[index%4];offset=1e100 if index%8==6 else 0.;state=State((0,),(rng.uniform(.5,5.),),(x,),((.1,.2,.3),));model=Quadratic(target,matrix,scale,offset);r=minimize(state,[model],MinimizationSettings(method='hftn',ftol=scale*1e-9,maxiter=100,maxeval=2000));error=max(abs(a-b) for a,b in zip(r.state.positions[0],target))
        with localcontext() as context:
            context.prec=100;D=Decimal;dx=tuple(D(a)-D(b) for a,b in zip(r.state.positions[0],target));force=tuple(-D(scale)*sum(D(a)*b for a,b in zip(row,dx)) for row in matrix);energy=D(offset)+D(scale)*sum(D(a)*u*v/2 for row,u in zip(matrix,dx) for a,v in zip(row,dx))
        force_error=max(abs(float(a)-b)/scale for a,b in zip(force,r.evaluation.forces[0]));energy_error=abs(float(energy)-r.evaluation.energy)/max(scale,abs(offset))
        if not r.converged or error>2e-9 or force_error>2e-15 or energy_error>2e-15:raise AssertionError(('100-digit SPD Newton minimum',index,r.reason,error,force_error,energy_error))
        records.append(dict(case='100-digit-positive-definite-minimum',index=index,scale=scale,energy_offset=offset,max_position_error=error,scaled_force_error=force_error,scaled_energy_error=energy_error,iterations=r.iterations))
    return records


def audits(args):
    records=[]
    for name,count,k,ftol,maxeval in (('zero-inner-iterations',1,1e-10,1e-12,1000),('evaluation-budget',1,1.,0.,1),('force-scaled-trust-radius',10,1e-20,1e-25,1000)):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);reference=State(range(count),(1.,)*count,tuple((0.,i*.2,0.) for i in range(count)),((0.,)*3,)*count,Cell((8.,)*3));write_points(root/'system.data',reference,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *',f'fix spring all spring/self {k:.17g}','fix_modify spring energy yes','displace_atoms all move 1 0 0 units box','min_style hftn','thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1',f'minimize 0 {ftol:.17g} 100 {maxeval}','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,width=4);atoms=dump_rows(root/'final.dump',count)[0];start=replace(reference,positions=tuple((1.,i*.2,0.) for i in range(count)));r=minimize(start,[ParticleSprings.from_state(reference,stiffness=k)],MinimizationSettings(method='hftn',ftol=ftol,maxiter=100,maxeval=maxeval));screen=(root/'screen.txt').read_text();stop=next(line.strip().split(' = ')[1] for line in screen.splitlines() if 'Stopping criterion =' in line)
        if name=='evaluation-budget':
            if r.iterations or r.evaluations!=1 or r.reason!='evaluation limit':raise AssertionError('native stops before Newton probes beyond budget')
        elif not r.converged or max(abs(row[0]) for row in r.state.positions)>1e-8 or max(abs(x) for x in atoms[:,1]-1.)>1e-14:raise AssertionError(('source Newton resolution audit',name,stop,r.reason,r.force_norm))
        records.append(dict(case=name,source_position=float(atoms[0,1]),native_position=r.state.positions[0][0],source_stop=stop,native_stop=r.reason,source_force_norm=rows[-1][2],native_force_norm=r.force_norm,native_evaluations=r.evaluations))
    return records


def native_validation(args):
    from matterweave import (DipoleField,UniformField,Rattle,HarmonicBonds,ChargeEquilibration,
        NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
    from matterweave.array_md import periodic_md
    from matterweave.native import potential_spec
    from benchmarks.mdr import continuation
    from tests.test_projected_minimization import system
    from tests.test_orientation_minimization import system as rotor
    tails=[];checks=[];settings=MinimizationSettings(method='hftn',dt=.05,ftol=1e-10,maxiter=20000,maxeval=40000);baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    def finish(name,state,models,options,constraints=None):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,dt=.0001,steps=8,pressure=True,constraints=constraints,**options));continuation(args.out/(name+'.npz'),frames,mid=4);tails.append(dict(case=name,frames=len(frames),exact_restart=True))
    for shape in ('point','sphere','body','mixed'):
        reference,start,spring=system(shape);result=minimize(start,[spring],settings)
        if not result.converged or result.force_norm>settings.ftol:raise AssertionError('finite-shape HFTN relaxation')
        for name,options in baths:finish(shape+'-'+name,result.state,[spring],options)
    reference,start,_=system();stiffnesses=(.5,1.,2.,3.);springs=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(pid,)) for pid,k in zip(reference.ids,stiffnesses))
    for kind,variant,group in product(('freeze','average','line','plane'),range(2),('all','half')):
        ids=reference.ids if group=='all' else reference.ids[::2];p=projection(kind,variant,ids);result=minimize(start,(*springs,p),settings);wanted=analytic(reference,start,p,stiffnesses);error=float(np.max(abs(np.asarray(wanted)-result.state.positions)))
        if not result.converged or error>2e-9:raise AssertionError(('100-digit projected HFTN endpoint',kind,variant,group,result.reason,error))
        checks.append(dict(case='100-digit-projected-endpoint',kind=kind,variant=variant,group=group,max_position_error=error,force_norm=result.force_norm))
    state=rotor();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));result=minimize(state,[field],replace(settings,dt=.03,rotation_scale=.3,ftol=1e-8));error=abs(result.evaluation.energy+np.sqrt(.2**2+.3**2+.4**2))
    if not result.converged or error>1e-14:raise AssertionError('closed HFTN dipolar orientation minimum')
    checks.append(dict(case='closed-dipolar-rotor-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths:finish('relaxed-rotor-'+name,result.state,[field],options)
    state=State((0,1),(1.,3.),((2.,1.5,2.),(2.,2.5,2.)),((0.,)*3,)*2,Cell((8.,)*3));models=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];constraint=Rattle(((0,1,1.),));result=minimize(state,models,replace(settings,dt=.1,ftol=1e-8),constraints=constraint);error=abs(result.evaluation.energy+.01)
    if not result.converged or error>2e-12:raise AssertionError('closed HFTN distance-constrained dimer')
    checks.append(dict(case='closed-constrained-dimer-minimum',energy_error=error,force_norm=result.force_norm))
    for name,options in baths[:3]:finish('constrained-'+name,result.state,models,options,constraint)
    reference=State((0,1),(1.,2.),((2.,2.,2.),(3.5,2.,2.)),((.01,.02,.03),(-.01,-.02,-.03)),Cell((8.,)*3),types=(1,2),charges=(.2,-.2));start=replace(reference,positions=((1.9,2.1,2.),(3.6,1.9,2.)));models=[ParticleSprings.from_state(reference,stiffness=10.),ChargeEquilibration(((1,-1.,8.),(2,1.,8.)),cutoff=3.)];result=minimize(start,models,replace(settings,dt=.01,ftol=1e-8));fresh=evaluate(result.state,models)
    if not result.converged or result.state.charges!=fresh.charges or result.evaluation!=fresh:raise AssertionError('HFTN returns the relaxed charge phase')
    for name,options in baths[:4]:finish('relaxed-charges-'+name,result.state,models,options)
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    reference,start,spring=system();path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='hftn',dt=.03,ftol=1e-8,maxiter=10000)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('HFTN protocol tail count')
    for a,b in zip(after,frames[3:]):
        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('HFTN protocol pressure phase')
    tails.append(dict(case='deleted-input-minimize-and-dynamics',frames=len(frames),exact_restart=True))
    return tails,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for values in product(('point','sphere'),('orthogonal','skew'),('all','half','empty'),('freeze','average','line','plane'),range(2),(.2,3.)):records.append(compare(args,*values))
    for shape,separation in product(('point','sphere'),(.92,1.,1.4,1.8)):records.append(nonlinear(args,shape,separation))
    checks=independent();source_audits=audits(args);tails,extra=native_validation(args);checks.extend(extra);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,source_audits=source_audits,native_continuations=tails);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),source_audits=len(source_audits),exact_continuations=len(tails))),flush=True)


if __name__=='__main__':main()
