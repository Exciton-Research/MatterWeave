"""Group net force, orbital torque and finite-body power against source."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,Evaluation,force_moments
from matterweave.rotation import to_space
from benchmarks.mass_rotation import shaped
from benchmarks.dipole_analysis import write_dipoles
from tests.test_force_moments import system,FORCES,TORQUES,oracle


FIELD=(.02,-.01,.03)


def inputs(s,shape):
    moments=tuple((.1*(i+1),-.05,.2) if shape!='point' else (0.,)*3 for i in range(len(s.ids)))
    if s.semiaxes is not None:moments=tuple(to_space(q,row) if any(axes) else (0.,)*3 for q,row,axes in zip(s.quaternions,moments,s.semiaxes))
    forces=tuple(tuple(f+q*e for f,e in zip(row,FIELD)) for q,row in zip(s.charges,FORCES));ex,ey,ez=FIELD;torques=tuple((y*ez-z*ey,z*ex-x*ez,x*ey-y*ex) for x,y,z in moments)
    return moments,Evaluation(0.,forces,torques=torques)


def compare(args,label,s,shape,ids=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);moments,evaluation=inputs(s,shape);write_dipoles(root/'system.data',s,moments);angular=s.spin_angular_velocities or ((0.,)*3,)*len(s.ids);lines=(root/'system.data').read_text().splitlines();start=lines.index('Velocities')+2
    for index,(velocity,omega) in enumerate(zip(s.velocities,angular)):lines[start+index]=' '.join(map(str,(index+1,*velocity,*omega)))
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style hybrid sphere dipole','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    for i,(mass,force) in enumerate(zip(s.masses,FORCES),1):commands += [f'set atom {i} mass {mass:.17g}',f'group owner{i} id {i}',f'fix load{i} owner{i} addforce '+' '.join(map(str,force))]
    commands += ['fix polar all efield '+' '.join(map(str,FIELD)),'compute components all property/atom tqx tqy tqz omegax omegay omegaz']+[f'variable f{axis} equal fcm(selected,{axis})' for axis in 'xyz']+[f'variable t{axis} equal torque(selected,{axis})' for axis in 'xyz']+[f'variable q{axis} atom c_components[{k}]' for k,axis in enumerate('xyz',1)]+['variable fp atom fx*vx+fy*vy+fz*vz','variable sp atom c_components[1]*c_components[4]+c_components[2]*c_components[5]+c_components[3]*c_components[6]','compute sums selected reduce sum v_qx v_qy v_qz v_fp v_sp'];fields=['v_f'+axis for axis in 'xyz']+['v_t'+axis for axis in 'xyz']+[f'c_sums[{k}]' for k in range(1,6)];commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 dump id fx fy fz tqx tqy tqz','dump_modify samples sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        fields=line.split()
        if fields and fields[0]=='Step':reading=True
        elif fields and fields[0]=='Loop':reading=False
        elif reading and len(fields)==12 and fields[0] in ('0','1'):rows.append(tuple(map(float,fields)))
    if len(rows)!=2:raise AssertionError('expected two static group force frames')
    orbital=force_moments(s,evaluation,ids=ids);full=force_moments(s,evaluation,ids=ids,intrinsic=True);expected=np.array(orbital.force+orbital.torque+full.intrinsic_torque+(orbital.power,full.power-orbital.power));error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))))
    if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,rows,orbital,full))
    raw=(root/'dump').read_text().splitlines();frames=[]
    for i,line in enumerate(raw):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in raw[i+1:i+1+len(s.ids)]]))
    if len(frames)!=2:raise AssertionError('source force sample frame count')
    sample_error=max(float(np.max(abs(frame[:,1:]-np.column_stack((evaluation.forces,evaluation.torques))))) for frame in frames)
    if sample_error>3e-16:raise AssertionError('prescribed source force and field-couple samples')
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(dict(orbital=asdict(orbital),intrinsic=asdict(full),forces=evaluation.forces,torques=evaluation.torques),indent=2)+'\n');record=dict(case=label,frames=len(rows),max_scaled_error=error,max_sample_error=sample_error);print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),masses=(1.,2.,3.,4.),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)
    for ids,origin,intrinsic in product((None,(0,2),(1,),()),(None,(.5,-.3,.2)),(False,True)):
        expected=oracle(s,FORCES,TORQUES,ids,origin,intrinsic);r=force_moments(s,FORCES,torques=TORQUES,ids=ids,origin=origin,intrinsic=intrinsic);actual=r.force+r.orbital_torque+r.intrinsic_torque+(r.power,);target=expected[0]+expected[1]+expected[2]+(expected[3],);error=max(abs(a-b) for a,b in zip(actual,target))
        if error>3e-16:raise AssertionError('100-digit group force moments')
        records.append(dict(case='100-digit',ids=ids,origin=origin,intrinsic=intrinsic,max_absolute_error=error))
    for length,force in ((1e-200,1e200),(1e200,1e-200)):
        state=State((0,1),(1.,1.),((-length,0.,0.),(length,0.,0.)),((0.,-length,0.),(0.,length,0.)));r=force_moments(state,((0.,-force,0.),(0.,force,0.)));error=max(abs(r.torque[2]-2),abs(r.power-2))
        if error>3e-16:raise AssertionError('closed force couple and reciprocal units')
        records.append(dict(case='closed-couple',length=length,force=force,max_absolute_error=error))
    state=State((17,-7),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((0.,-.3,0.),(0.,.3,0.)),radii=(.2,.2),angular_velocities=((0.,0.,.2),)*2);r=force_moments(state,((0.,-2.,0.),(0.,2.,0.)),torques=((0.,0.,.1),)*2,intrinsic=True);error=max(abs(r.torque[2]-4.2),abs(r.power-1.24))
    if error>3e-16:raise AssertionError('closed rigid-motion virtual power')
    records.append(dict(case='rigid-motion-power',max_absolute_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);evaluation=Evaluation(frame.potential_energy,frame.forces,torques=frame.torques);return [asdict(force_moments(current,evaluation,ids=ids,intrinsic=intrinsic)) for ids,intrinsic in product((None,(0,2)),(False,True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('group force moments after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];base=replace(system(),masses=(1.,2.,3.,4.))
    for shape,geometry,group in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single','empty')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{group}',s,shape,ids))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
