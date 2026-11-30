"""Chunk centers, finite inertia/spin, orbital omega and prescribed force couples."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,chunk_mechanics
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.gyration import boxed
from tests.test_chunk_mechanics import fixture
from tests.test_mass_rotation import point_oracle
from tests.test_group_rotation import near_line


def values(record):
    return (record.count,record.mass,*record.center,*record.center_velocity,*record.inertia,
        *record.angular_momentum,*record.angular_velocity,record.gyration.radius,
        *record.gyration.tensor,*record.force,*record.torque)


def compare(args,label,s,labels,*,ids=None,wrap=False,dimension=3,audit_scale=None,couples=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));nchunk=max(labels);chunks=tuple(range(1,nchunk+1));torques=None
    if couples:
        from benchmarks.dipole_analysis import write_dipoles
        s=replace(s,charges=(0.,)*len(s.ids));write_dipoles(root/'system.data',s,((1.,2.,3.),)*len(s.ids));style='hybrid sphere dipole';lines=(root/'system.data').read_text().splitlines();start=lines.index('Velocities')+2
        for offset,(velocity,omega) in enumerate(zip(s.velocities,s.angular_velocities)):lines[start+offset]=' '.join(map(str,(offset+1,*velocity,*omega)))
        (root/'system.data').write_text('\n'.join(lines)+'\n');torques=((-1.3,.5,.1),)*len(s.ids)
    else:style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if couples:commands += [f'set atom {i} diameter {2*radius:.17g}' for i,radius in enumerate(s.radii,1)]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['variable labels atom '+'+'.join(f'{value}*(id=={i})' for i,value in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact','variable fx atom .1*id','variable fy atom -.05*id','variable fz atom .02*id','fix applied all addforce v_fx v_fy v_fz']
    if couples:commands += ['fix electric all efield .1 .3 -.2']
    commands += ['compute populations selected property/chunk labels count','compute data all property/atom mass fx fy fz','compute sums selected reduce/chunk labels sum c_data[1] c_data[2] c_data[3] c_data[4]','compute center selected com/chunk labels wrap '+('yes' if wrap else 'no'),'compute velocity selected vcm/chunk labels','compute inertia selected inertia/chunk labels','compute momentum selected angmom/chunk labels','compute omega selected omega/chunk labels','compute radius selected gyration/chunk labels','compute shape selected gyration/chunk labels tensor','compute torque selected torque/chunk labels'];fields=[]
    for j in chunks:fields += [f'c_populations[{j}]',f'c_sums[{j}][1]']+[f'c_center[{j}][{k}]' for k in range(1,4)]+[f'c_velocity[{j}][{k}]' for k in range(1,4)]+[f'c_inertia[{j}][{k}]' for k in range(1,7)]+[f'c_momentum[{j}][{k}]' for k in range(1,4)]+[f'c_omega[{j}][{k}]' for k in range(1,4)]+[f'c_radius[{j}]']+[f'c_shape[{j}][{k}]' for k in range(1,7)]+[f'c_sums[{j}][{k}]' for k in range(2,5)]+[f'c_torque[{j}][{k}]' for k in range(1,4)]
    commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 1']
    if couples:commands += ['compute own all property/atom tqx tqy tqz','run 0','write_dump all custom own.dump id c_own[1] c_own[2] c_own[3] modify sort id format float %.17g']
    (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==len(fields)+1 and row[0] in ('0','1'):rows.append(tuple(map(float,row)))
    if len(rows)!=(3 if couples else 2):raise AssertionError('source chunk-mechanics frame count')
    force=tuple((.1*i,-.05*i,.02*i) for i in range(1,len(s.ids)+1));native=chunk_mechanics(s,labels,force,torques=torques,chunks=chunks,ids=ids,wrap_center=wrap);expected=np.array(tuple(v for record in native.chunks for v in values(record)));observed=np.array(rows)[:,1:];mask=np.ones(len(expected),dtype=bool);record=dict(case=label,frames=len(rows))
    if audit_scale is not None:
        mask[17:20]=False;predicted=(0.,-.2,.3) if audit_scale<=1 else (.1,-.2,.3);prediction_error=float(np.max(abs(observed[:,17:20]-predicted)))
        if prediction_error>2e-11:raise AssertionError('source chunk omega determinant prediction')
        record.update(reason='source chunk omega uses its dimensional determinant branch; native relative rank is consistent',source_omega=predicted,source_prediction_error=prediction_error,native_omega=native.chunks[0].angular_velocity)
    error=float(np.max(abs(observed[:,mask]-expected[mask])/np.maximum(1.,abs(expected[mask]))))
    if not np.isfinite(error) or error>3e-11:raise AssertionError((label,error,rows,native))
    if couples:
        lines=(root/'own.dump').read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));own=np.array([list(map(float,line.split()))[1:] for line in lines[start+1:start+1+len(s.ids)]])
        if np.max(abs(own-torques))>3e-15:raise AssertionError('source owner torque probe')
        record['source_chunk_torque_excludes_nonzero_owner_torque']=True
    record['max_scaled_error']=error;(root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=binary_system();labels=(1,1,2,2)
    for ids in (None,s.ids[::2],()):
        result=chunk_mechanics(s,labels,((.1,.2,.3),)*4,ids=ids,intrinsic=False)
        for chunk in result.chunks:
            inertia,momentum=point_oracle(s,chunk.ids);pairs=tuple(zip((*chunk.inertia,*chunk.angular_momentum),(*inertia,*momentum)));error=max(abs(a-b) for a,b in pairs);scaled=max(abs(a-b)/max(1.,abs(b)) for a,b in pairs)
            if scaled>3e-16:raise AssertionError('100-digit chunk inertia and momentum')
            relation=abs(sum(chunk.inertia[:3])-2*chunk.mass*sum(chunk.gyration.tensor[:3]))
            if relation>3e-15:raise AssertionError('chunk inertia/gyration identity')
            records.append(dict(case='100-digit-point-moments',selected=chunk.ids,max_absolute_error=error,max_scaled_error=scaled,inertia_gyration_error=relation))
    base=fixture();result=chunk_mechanics(base,labels,((0.,0.,.1),(0.,0.,-.1),(0.,0.,.2),(0.,0.,-.2)))
    for chunk,radius,torque in zip(result.chunks,(1.,2.),((0.,-.2,0.),(.8,0.,0.))):
        error=max(abs(a-b) for a,b in zip((*chunk.angular_velocity,chunk.gyration.radius,*chunk.torque),(0.,0.,.3,radius,*torque)))
        if error>2e-16:raise AssertionError('closed rotating line chunks and force couples')
        records.append(dict(case='closed-rotating-chunk',selected=chunk.ids,max_absolute_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin,evaluate
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step,radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);result=evaluate(current,(p,));return [asdict(chunk_mechanics(current,(1,1,2,2),result,rotation_intrinsic=intrinsic,torque_intrinsic=intrinsic)) for intrinsic in (False,True)]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('chunk mechanical observations after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,geometry,group,labels,wrap in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),((1,1,2,2),(0,1,2,0),(1,3,3,1)),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{geometry}-{group}-{labels}-{wrap}',s,labels,ids=ids,wrap=wrap))
    for shape,group in product(('point','sphere','body','mixed'),('all','half','empty')):
        s=shaped(base,shape);s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)));records.append(compare(args,f'planar-{shape}-{group}',s,(1,1,2,2),ids=None if group=='all' else s.ids[::2] if group=='half' else (),dimension=2))
    records.append(compare(args,'nonzero-intrinsic-couples',shaped(base,'sphere'),(1,1,2,2),couples=True));audits=[]
    for scale in (.1,1.,10.):
        s=boxed(near_line(),scale);s=replace(s,velocities=tuple(tuple(v*scale for v in row) for row in s.velocities));audits.append(compare(args,'audit-near-line-'+str(scale),s,(1,)*len(s.ids),audit_scale=scale))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
