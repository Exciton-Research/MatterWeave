"""COM spring forces, trajectories, saved references and source range audits."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import sin,sqrt,ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,ChunkSprings,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_correlations import source_rows
from tests.test_chunk_springs import literal


def dump_rows(path,count):
    lines=path.read_text().splitlines();frames=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+count]]))
    return frames


def deck(s,style,labels,ids,stiffness,dimension,fix_group,fixed_ids):
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group,'group empty empty']
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['variable labels atom '+'+'.join(f'{value}*(id=={i})' for i,value in enumerate(labels,1)),f'compute labels selected chunk/atom v_labels compress no limit {max(labels)} exact'+(' nchunk once ids once' if fixed_ids else ''),'compute centers selected com/chunk labels',f'fix restraint {fix_group} spring/chunk {stiffness:.17g} labels centers','fix_modify restraint energy yes','thermo_style custom step f_restraint'+(' c_labels' if not fixed_ids else ''),'thermo_modify norm no format float %.17g','thermo 1'];return commands


def run_source(args,root,commands,width=2):
    (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((root.name,(completed.stdout+completed.stderr)[-2500:]))
    return source_rows(completed.stdout,width)


def compare(args,name,s,labels,stiffness,*,ids=None,mode='owner',dynamic=False,dimension=3,fix_group='all',moves=None,audit=None,fixed_ids=True):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=set(s.ids if ids is None else ids);model=ChunkSprings.from_state(s,labels,stiffness=stiffness,ids=ids,chunks=range(1,max(labels)+1));commands=deck(s,style,labels,ids,stiffness,dimension,fix_group,fixed_ids);snapshots=[]
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(model,),dt=.001,steps=8,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:
        if moves is None:moves=tuple((.025*label,-.02*label,0. if dimension==2 else .015*label) if mode=='chunk' else (.01*(i+1),-.02*(i%2),0. if dimension==2 else .03*label) for i,label in enumerate(labels))
        moves=tuple(row if pid in chosen and label else (0.,)*3 for pid,label,row in zip(s.ids,labels,moves));current=replace(s,positions=tuple(tuple(v+d for v,d in zip(position,delta)) for position,delta in zip(s.positions,moves)));commands += ['run 0','write_dump all custom before.dump id xu yu zu fx fy fz modify sort id format float %.17g']
        for i,move in enumerate(moves,1):
            if any(move):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete']
        commands += ['run 0','write_dump all custom after.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,2 if fixed_ids else 3);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));snapshots=[s,current]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source chunk spring frame count')
    native=[evaluate(current,(model,),virial=True) for current in snapshots];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        expected=np.array((result.energy,*np.array(current.positions).ravel(),*np.array(result.forces).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        last=native[-1];source_energy=rows[-1][1];source_force=source[-1][:,4:7]
        if audit=='small-collective-shift':
            if source_energy!=0. or last.energy!=1/524288 or not np.array_equal(source_force,np.zeros((2,3))):raise AssertionError('source rounded COM loses collective spring motion')
        elif audit=='energy-range':
            if source_energy==last.energy or not np.all(np.isfinite(source_force)):raise AssertionError('source squared displacement loses finite spring energy')
        elif audit=='force-prefactor':
            if np.all(np.isfinite(source_force)) or not np.isfinite(last.energy):raise AssertionError('source spring force prefactor overflows before mass division')
        elif audit=='total-mass':
            if np.isfinite(source_energy) and np.all(np.isfinite(source_force)):raise AssertionError('source dimensional mass overflow must affect spring observables')
        elif audit=='uninitialized-chunks':
            if source_energy!=0. or any(row[2]!=0 for row in rows) or np.any(source_force) or last.energy<=0.:raise AssertionError('source locks default-every variable chunks before their initial setup')
        if not np.all(np.isfinite(last.forces)) or not np.isfinite(last.energy):raise AssertionError('native audited spring quantities must remain finite')
    elif not np.isfinite(error) or error>4e-12:raise AssertionError((name,error,rows,native))
    (root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');(root/'native.json').write_text(json.dumps([asdict(value) for value in native],indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(energy=[[v if np.isfinite(v) else str(v) for v in row] for row in rows],owners=[[[v if np.isfinite(v) else str(v) for v in row] for row in frame.tolist()] for frame in source]),indent=2)+'\n');record=dict(case=name,frames=len(rows),trajectory=dynamic)
    if audit:record['reason']=audit
    else:record.update(max_scaled_error=error,source_fix_group=fix_group)
    print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(627)
    for case,stiffness in product(range(12),(0.,.4,-.4)):
        s=State(range(5),tuple(rng.uniform(.5,3.) for i in range(5)),tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for i in range(5)),((0.,)*3,)*5);labels=(1,1,2,2,0);current=replace(s,positions=tuple(tuple(v+rng.uniform(-.1,.1) for v in row) for row in s.positions));model=ChunkSprings.from_state(s,labels,stiffness=stiffness);r=evaluate(current,(model,));energy,forces=literal(s,current,labels,stiffness);error=max(abs(r.energy-energy),float(np.max(abs(np.array(r.forces)-forces))))
        geometry=max(abs(v) for row in (*s.positions,*current.positions) for v in row);bound=4*ulp(geometry)*abs(stiffness)
        if error>bound:raise AssertionError('100-digit spring discrepancy exceeds geometry-rounding bound')
        records.append(dict(case='100-digit',sample=case,stiffness=stiffness,max_absolute_error=error,geometry_force_error_bound=bound))
    s=binary_system();labels=(1,1,2,2);model=ChunkSprings.from_state(s,labels,stiffness=.4);errors=[]
    for dt in (.01,.005,.0025):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(model,),dt=dt,steps=round(.08/dt)));frame=frames[-1];error=0.
        for chunk in model.reference.chunks:
            mass=sum(chunk.masses);omega=sqrt(.4/mass);shift=tuple(v*sin(omega*.08)/omega for v in chunk.velocity);expected=tuple(c+d for c,d in zip(chunk.center,shift));indices=tuple(s.ids.index(pid) for pid in chunk.ids);actual=tuple(sum(s.masses[i]*frame.positions[i][k] for i in indices)/mass for k in range(3));error=max(error,max(abs(a-b) for a,b in zip(actual,expected)))
        errors.append(error);records.append(dict(case='closed-COM-oscillator',dt=dt,time=.08,max_absolute_error=error))
    if not errors[2]<errors[1]<errors[0] or not all(3.7<a/b<4.3 for a,b in zip(errors,errors[1:])):raise AssertionError('second-order COM oscillator convergence')
    from matterweave.minimization import minimize,MinimizationSettings
    current=replace(s,positions=tuple((x+.1,y-.2,z+.3) for x,y,z in s.positions));relaxed=minimize(current,(model,),MinimizationSettings(ftol=1e-11,maxiter=300))
    if not relaxed.converged or relaxed.evaluation.energy>1e-20:raise AssertionError('closed fixed-reference zero-energy minimum')
    records.append(dict(case='closed-zero-energy-minimum',energy=relaxed.evaluation.energy,force_norm=relaxed.force_norm,iterations=relaxed.iterations))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=ChunkSprings.from_state(s,(1,1,2,2),stiffness=.1,virial_mode='position');records=[]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),p),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None and not np.array_equal(getattr(a,field),getattr(b,field)):raise AssertionError('chunk spring trajectory after exact restart')
                if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.potentials[1]!=p:raise AssertionError('chunk spring thermodynamics and saved reference after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(dict(steps=[f.step for f in frames],energies=[f.potential_energy for f in frames],reference=p.reference.to_dict()),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[];patterns=((1,1,2,2),(0,1,1,1),(1,3,3,1))
    for shape,geometry,group,labels,stiffness,mode in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),patterns,(0.,.4,-.4),('chunk','owner')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-{labels}-{stiffness}-{mode}',s,labels,stiffness,mode=mode,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    for shape,geometry,group,labels,stiffness in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),patterns,(0.,.4)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{labels}-{stiffness}',s,labels,stiffness,dynamic=True,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,labels,stiffness,mode in product(('point','sphere','body','mixed'),('all','half','empty'),patterns,(0.,.4,-.4),('chunk','owner')):records.append(compare(args,f'planar-{shape}-{group}-{labels}-{stiffness}-{mode}',shaped(planar,shape),labels,stiffness,mode=mode,dimension=2,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    for shape,stiffness in product(('point','sphere','body','mixed'),(0.,.4,-.4)):records.append(compare(args,f'empty-fix-group-{shape}-{stiffness}',shaped(base,shape),(1,1,2,2),stiffness,fix_group='empty'))
    origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2,Cell((float(2**48),)*3));audits.append(compare(args,'audit-small-collective-shift',s,(1,1),1.,moves=((1/128,0.,0.),(0.,)*3),audit='small-collective-shift'))
    for stiffness,delta in ((1e200,1e-200),(1e-200,1e200),(1.7e308,1.1)):
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,Cell((4e200,8.,8.) if delta>1e100 else (8.,)*3,periodic=(False,)*3));audits.append(compare(args,'audit-range-'+str(stiffness),s,(1,1),stiffness,moves=((delta,0.,0.),)*2,audit='force-prefactor' if stiffness>1e300 else 'energy-range'))
    audits.append(compare(args,'audit-uninitialized-variable-chunks',base,(1,1,2,2),.4,mode='chunk',fixed_ids=False,audit='uninitialized-chunks'))
    s=State((0,1),(1e308,)*2,((0.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3));audits.append(compare(args,'audit-total-mass',s,(1,1),1.,moves=((1.,0.,0.),)*2,audit='total-mass'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
