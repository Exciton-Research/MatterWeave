"""Matched spring/rg forces, independent energy formulas and restart controls."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import cos,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,GyrationSpring,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_gyration_spring import literal,fixture


def compare(args,name,s,stiffness,target,*,particles=None,dynamic=False,dimension=3,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if particles is None else particles;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';model=GyrationSpring.from_state(s,stiffness=stiffness,particles=particles) if target is None else GyrationSpring(stiffness,target,particles);commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['compute radius selected gyration',f'fix restraint selected spring/rg {stiffness:.17g} '+('NULL' if target is None else format(target,'.17g')),'thermo_style custom step c_radius f_restraint','thermo_modify norm no format float %.17g','thermo 1']
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,3);source=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(model,),dt=.001,steps=8,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu fx fy fz modify sort id format float %.17g']
        moves=tuple((.015*(i+1),-.02*(i%2),0. if dimension==2 else .01*(i+1)) if pid in chosen and not audit else (0.,)*3 for i,pid in enumerate(s.ids));current=replace(s,positions=tuple(tuple(v+d for v,d in zip(position,move)) for position,move in zip(s.positions,moves)))
        for i,move in enumerate(moves,1):
            if any(move):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete']
        commands += ['run 0','write_dump all custom after.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,3);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));snapshots=[s,current]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source gyration spring frame count')
    native=[evaluate(current,(model,),virial=True) for current in snapshots];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        # f_restraint is R0. Source does not expose the restraint energy.
        expected=np.array((model.radius(current),model.target_radius,*np.array(current.positions).ravel(),*np.array(result.forces).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        actual=native[-1];observed=source[-1][:,4:7];desired=np.array(actual.forces)
        if not np.isfinite(actual.energy) or not np.all(np.isfinite(desired)):raise AssertionError('native range-audit energy and force must fit')
        if np.all(np.isfinite(observed)) and np.allclose(observed,desired,rtol=1e-10,atol=0.):raise AssertionError(('range audit did not distinguish source',audit,rows,observed,desired))
    elif not np.isfinite(error) or error>5e-12:raise AssertionError((name,error,rows,native))
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if np.isfinite(value) else str(value)
    (root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(asdict(value),radius=model.radius(current)) for value,current in zip(native,snapshots)],indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(radius_and_target=safe(rows),owners=safe([v.tolist() for v in source]),energy_output='not supplied by source fix'),indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(73);records=[]
    for i in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,10.) for _ in s.ids),positions=tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for _ in s.ids));stiffness=(.4,-.4,0.)[i%3];target=(0.,.8,-.8)[i%3];model=GyrationSpring(stiffness,target);radius,energy,force=literal(s,stiffness,target);actual=evaluate(s,(model,));error=max(abs(actual.energy-energy),abs(model.radius(s)-radius),max(abs(a-b) for row,expected in zip(actual.forces,force) for a,b in zip(row,expected)))
        if error>2e-14:raise AssertionError(('100-digit gyration spring',i,error))
        records.append(dict(case='100-digit-random',index=i,max_absolute_error=error))
    # Symmetric equal masses: Rg=x, x''=-K*x for target zero.
    s=State((0,1),(1.,)*2,((-1.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));p=GyrationSpring(.4,0.);errors=[]
    for dt in (.01,.005,.0025):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),dt=dt,steps=round(.08/dt)));error=abs(frames[-1].positions[1][0]-cos(sqrt(.4)*.08));errors.append(error);records.append(dict(case='closed-radius-oscillator',dt=dt,time=.08,max_absolute_error=error))
    if not all(3.7<a/b<4.3 for a,b in zip(errors,errors[1:])):raise AssertionError('second-order radius oscillator convergence')
    from matterweave.minimization import minimize,MinimizationSettings
    s=fixture();p=GyrationSpring(.4,.6,virial_mode='position');result=minimize(s,(p,),MinimizationSettings(ftol=1e-11,maxiter=400))
    if not result.converged or result.evaluation.energy>1e-20:raise AssertionError('closed radius minimum')
    records.append(dict(case='closed-target-radius-minimum',energy=result.evaluation.energy,radius=p.radius(result.state),target=.6,force_norm=result.force_norm,iterations=result.iterations));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();p=GyrationSpring.from_state(s,stiffness=.1,virial_mode='position');records=[]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),p),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None and not np.array_equal(getattr(a,field),getattr(b,field)):raise AssertionError('gyration spring exact trajectory restart')
                if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.potentials[1]!=p:raise AssertionError('saved target and thermodynamics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(dict(steps=[f.step for f in frames],energies=[f.potential_energy for f in frames],model=potential_spec(p)),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,stiffness,target in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single','empty'),(0.,.4,-.4),(None,0.,.8,1.2,-.8)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        particles=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{group}-{stiffness}-{target}',shaped(s,shape),stiffness,target,particles=particles))
    for shape,geometry,group,stiffness,target in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(0.,.4),(None,0.,.8)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        particles=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{stiffness}-{target}',shaped(s,shape),stiffness,target,particles=particles,dynamic=True))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,stiffness,target in product(('point','sphere','body','mixed'),('all','half','single','empty'),(0.,.4,-.4),(None,0.,.8,1.2,-.8)):
        particles=None if group=='all' else base.ids[::2] if group=='half' else (base.ids[1],) if group=='single' else ();records.append(compare(args,f'planar-{shape}-{group}-{stiffness}-{target}',shaped(planar,shape),stiffness,target,particles=particles,dimension=2))
    for length,stiffness in ((1e-200,1e200),(1e200,1e-200),(1.1,1e308)):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(2*length,0.,0.)),((0.,)*3,)*2,Cell((4e200,8.,8.) if length>1e100 else (8.,)*3,periodic=(False,)*3));audits.append(compare(args,'audit-radius-'+str(length),s,stiffness,length/2,audit='force-prefactor' if stiffness>1e300 else 'squared-radius-range'))
    s=State((0,1),(1e308,)*2,((0.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));audits.append(compare(args,'audit-total-mass',s,1.,.5,audit='total-mass'))
    origin=float(2**45);s=State((0,1),(1.,2.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2,Cell((float(2**48),)*3));audits.append(compare(args,'audit-rounded-COM',s,.4,.2,audit='rounded-COM'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
