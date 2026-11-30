"""Directional spring/self forces, reference retention and numerical ranges."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import sin,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,ParticleSprings,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_particle_springs import literal,fixture,moved


def compare(args,name,s,stiffness,direction,*,particles=None,dynamic=False,dimension=3,moves=None,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if particles is None else particles;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';model=ParticleSprings.from_state(s,stiffness=stiffness,direction=direction,particles=particles);commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += [f'fix restraint selected spring/self {stiffness:.17g} {direction}','fix_modify restraint energy yes','thermo_style custom step f_restraint','thermo_modify norm no format float %.17g','thermo 1']
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(model,),dt=.001,steps=8,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu fx fy fz modify sort id format float %.17g']
        if moves is None:moves=tuple((.015*(i+1),-.02*(i%2),0. if dimension==2 else .01*(i+1)) for i in range(len(s.ids)))
        current=replace(s,positions=tuple(tuple(v+d for v,d in zip(position,move)) for position,move in zip(s.positions,moves)))
        for i,move in enumerate(moves,1):
            if any(move):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete']
        commands += ['run 0','write_dump all custom after.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));snapshots=[s,current]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source particle spring frame count')
    native=[evaluate(current,(model,),virial=True) for current in snapshots];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        expected=np.array((result.energy,*np.array(current.positions).ravel(),*np.array(result.forces).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        actual=native[-1];observed=source[-1][:,4:7]
        if not np.isfinite(actual.energy) or not np.all(np.isfinite(actual.forces)) or not np.allclose(observed,actual.forces,rtol=3e-15,atol=0.) or rows[-1][1]==actual.energy:raise AssertionError(('particle spring range audit',audit,rows,actual))
    elif not np.isfinite(error) or error>5e-12:raise AssertionError((name,error,rows,native))
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if np.isfinite(value) else str(value)
    (root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');(root/'native.json').write_text(json.dumps([asdict(value) for value in native],indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(energy=safe(rows),owners=safe([v.tolist() for v in source])),indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(74);records=[]
    for i in range(36):
        s=fixture();s=replace(s,positions=tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for _ in s.ids));current=replace(s,positions=tuple(tuple(v+rng.uniform(-.3,.3) for v in row) for row in s.positions));stiffness=(0.,.4,2.)[i%3];direction=('xyz','xy','xz','yz','x','y','z')[i%7];model=ParticleSprings.from_state(s,stiffness=stiffness,direction=direction);energy,force=literal(s,current,stiffness,direction);actual=evaluate(current,(model,));error=max(abs(actual.energy-energy),max(abs(a-b) for row,expected in zip(actual.forces,force) for a,b in zip(row,expected)))
        if error>3e-16:raise AssertionError(('100-digit independent tethers',i,error))
        records.append(dict(case='100-digit-random',index=i,direction=direction,max_absolute_error=error))
    s=fixture();p=ParticleSprings.from_state(s,stiffness=.4);errors=[]
    for dt in (.01,.005,.0025):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),dt=dt,steps=round(.08/dt)));error=0.
        for i,(position,velocity,mass) in enumerate(zip(s.positions,s.velocities,s.masses)):
            omega=sqrt(.4/mass);expected=tuple(x+v*sin(omega*.08)/omega for x,v in zip(position,velocity));error=max(error,max(abs(a-b) for a,b in zip(frames[-1].positions[i],expected)))
        errors.append(error);records.append(dict(case='closed-per-owner-oscillator',dt=dt,time=.08,max_absolute_error=error))
    if not all(3.7<a/b<4.3 for a,b in zip(errors,errors[1:])):raise AssertionError('second-order particle oscillator convergence')
    from matterweave.minimization import minimize,MinimizationSettings
    s=fixture();p=ParticleSprings.from_state(s,stiffness=.4,direction='xy');current=moved(s);result=minimize(current,(p,),MinimizationSettings(ftol=1e-11,maxiter=400))
    if not result.converged or result.evaluation.energy>1e-20 or tuple(row[2] for row in result.state.positions)!=tuple(row[2] for row in current.positions):raise AssertionError('known directional tether minimum')
    records.append(dict(case='closed-zero-energy-minimum',energy=result.evaluation.energy,force_norm=result.force_norm,iterations=result.iterations,inactive_z_unchanged=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();p=ParticleSprings.from_state(s,stiffness=.1,direction='xz',virial_mode='position');records=[]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),p),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None and not np.array_equal(getattr(a,field),getattr(b,field)):raise AssertionError('particle spring exact trajectory restart')
                if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.potentials[1]!=p:raise AssertionError('saved original coordinates and thermodynamics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(dict(steps=[f.step for f in frames],energies=[f.potential_energy for f in frames],model=potential_spec(p)),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[];directions=('xyz','xy','xz','yz','x','y','z')
    for shape,geometry,group,stiffness,direction in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single','empty'),(.1,.4),directions):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        particles=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{group}-{stiffness}-{direction}',shaped(s,shape),stiffness,direction,particles=particles))
    for shape,geometry,group,direction in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),directions):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        particles=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{direction}',shaped(s,shape),.4,direction,particles=particles,dynamic=True))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,stiffness,direction in product(('point','sphere','body','mixed'),('all','half','single','empty'),(.1,.4),directions):
        particles=None if group=='all' else base.ids[::2] if group=='half' else (base.ids[1],) if group=='single' else ();records.append(compare(args,f'planar-{shape}-{group}-{stiffness}-{direction}',shaped(planar,shape),stiffness,direction,particles=particles,dimension=2))
    for stiffness,length,count,audit in ((1e200,1e-200,1,'squared-displacement-underflow'),(1e-200,1e200,1,'squared-displacement-overflow'),(1.7e308,.9,2,'energy-sum-before-half')):
        s=State(tuple(range(count)),(1.,)*count,((0.,)*3,)*count,((0.,)*3,)*count,Cell((4e200,8.,8.) if length>1e100 else (8.,)*3,periodic=(False,)*3));audits.append(compare(args,'audit-'+audit,s,stiffness,'x',moves=((length,0.,0.),)*count,audit=audit))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
