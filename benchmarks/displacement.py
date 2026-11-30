"""Configuration displacements, quaternion updates and robust rotation axes."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import cos,pi
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,State,displace_particles,translate_particles,displace_ramp,
    displace_random,rotate_particles)
from matterweave.velocity_initialization import _position
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from tests.test_displacement import rotation_oracle


OPERATIONS=('move','long-move','field','ramp','random','rotate-z','rotate-oblique')


def compare(args,label,s,operation,*,ids=None,lattice=None,dimension=3,a='x',b='y',audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines];(root/'system.data').write_text('\n'.join(lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group];options=dict(ids=ids,lattice=lattice,dimension=dimension)
    if lattice is not None:commands += ['lattice '+('sq' if dimension==2 else 'sc')+' 1 spacing '+' '.join(map(str,lattice))]
    units='lattice' if lattice is not None else 'box'
    if operation in ('move','long-move'):
        delta=(.25,-.5,.75) if operation=='move' else (17.,-25.,9.);action='move '+' '.join(map(str,delta));native=translate_particles(s,delta,**options)
    elif operation=='field':
        commands += ['variable dx atom .125*id','variable dy atom .0625*y','variable dz atom -.03125*z'];action='move v_dx v_dy v_dz';rows=tuple((.125*(i+1),.0625*_position(s,i,True)[1],-.03125*_position(s,i,True)[2]) for i in range(len(s.ids)));native=displace_particles(s,rows,**options)
    elif operation=='ramp':action=f'ramp {a} -.1 .2 {b} 1 4';native=displace_ramp(s,a,(-.1,.2),b,(1.,4.),**options)
    elif operation=='random':
        amplitudes=(.125,-.25,.375 if dimension==3 else 0.);action='random '+' '.join(map(str,amplitudes))+' 81797';native=displace_random(s,amplitudes,81797,**options)
    else:
        axis=(0.,0.,1.) if operation=='rotate-z' else (1.,2.,3.);degrees=90. if operation=='rotate-z' else 23.
        if audit:axis=(1e200 if audit=='large-axis' else 1e-200,0.,0.);degrees=60.
        action='rotate 1 1 1 '+' '.join(map(str,axis))+' '+str(degrees);native=rotate_particles(s,axis,(pi/180)*degrees,origin=(1.,)*3,**options)
    spin=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';orientation=' c_orient[1] c_orient[2] c_orient[3] c_orient[4]' if s.semiaxes is not None else '';columns=' id xu yu zu vx vy vz'+spin+orientation+' modify sort id format float %.17g'
    if orientation:commands += ['compute orient all property/atom quatw quati quatj quatk']
    commands += ['thermo_style custom step','run 0','write_dump all custom before.dump'+columns,'displace_atoms selected '+action+' units '+units]
    if orientation:commands += ['uncompute orient','compute orient all property/atom quatw quati quatj quatk']
    commands += ['thermo_style custom step','run 0','write_dump all custom after.dump'+columns];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if audit=='small-axis':
        if not completed.returncode or 'Zero length rotation vector' not in completed.stdout:raise AssertionError('expected source squared-axis underflow')
        record=dict(case=label,frames=0,reason='source finite axis squares underflow and are rejected as a zero vector',native_finite=True);(root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');print(json.dumps(record),flush=True);return record
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[]
    for name in ('before.dump','after.dump'):
        lines=(root/name).read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));frames.append(np.array([list(map(float,row.split())) for row in lines[start+1:start+1+len(s.ids)]]))
    record=dict(case=label,frames=1);error=float(np.max(abs(frames[1][:,1:4]-native.positions)));quaternion_error=0.
    if audit=='large-axis':
        prediction=1.+cos((pi/180)*60.)*(np.array(s.positions)-1.);prediction_error=float(np.max(abs(frames[1][:,1:4]-prediction)))
        if prediction_error>1e-14 or error<.1:raise AssertionError('source overflowing-axis zero-direction prediction')
        record.update(reason='source squared-axis overflow makes its normalized direction zero',max_position_difference=error,source_prediction_error=prediction_error)
    else:
        if orientation:
            mask=np.array([any(row) for row in s.semiaxes]);quaternion_error=float(np.max(abs(frames[1][mask,10:14]-np.array(native.quaternions)[mask])))
        if not np.isfinite(error+quaternion_error) or max(error,quaternion_error)>3e-12:raise AssertionError((label,error,quaternion_error,frames,native))
        record.update(max_position_error=error,max_quaternion_error=quaternion_error)
    if not np.array_equal(frames[0][:,4:10 if spin else 7],frames[1][:,4:10 if spin else 7]):raise AssertionError('source configuration displacement changed velocities or spin')
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps([frame.tolist() for frame in frames],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(binary_system(),cell=None)
    for axis,angle,origin in product(((1.,2.,3.),(0.,0.,1.)),(.37,pi/2),((0.,)*3,(.5,-.3,.2))):
        actual=rotate_particles(s,axis,angle,origin=origin);expected=rotation_oracle(s.positions,axis,angle,origin);error=float(np.max(abs(np.array(actual.positions)-expected)))
        if error>1e-15:raise AssertionError('100-digit rigid configuration rotation')
        records.append(dict(case='100-digit-rotation',axis=axis,angle=angle,origin=origin,max_absolute_error=error))
    for scale in (1e-200,1e200):
        state=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=rotate_particles(state,(1.,2.,3.),.37);expected=rotation_oracle(s.positions,(1.,2.,3.),.37);error=float(np.max(abs(np.array(actual.positions)/scale-expected)))
        if error>2e-15:raise AssertionError('rigid displacement length units')
        records.append(dict(case='rotation-length-units',scale=scale,max_normalized_error=error))
        if rotate_particles(s,(scale,0.,0.),.37).positions!=rotate_particles(s,(1.,0.,0.),.37).positions:raise AssertionError('rotation-axis normalization units')
        records.append(dict(case='axis-normalization',scale=scale,exact=True))
    state=State(range(5),(1.,)*5,tuple((0.,y,0.) for y in (-1.,0.,1.,2.,3.)),((0.,)*3,)*5);r=displace_ramp(state,'x',(-2.,4.),'y',(0.,2.))
    if tuple(row[0] for row in r.positions)!=(-2.,-2.,1.,4.,4.):raise AssertionError('closed ramp displacement')
    records.append(dict(case='closed-clamped-ramp',exact=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(value) for value in (translate_particles(current,(.1,-.2,.3)),displace_ramp(current,'x',(-.1,.2),'y',(1.,4.)),displace_random(current,(.1,.2,.3),81797),rotate_particles(current,(1.,2.,3.),.37,origin=(2.,2.,2.)))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('configuration transforms after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=binary_system()
    for shape,geometry,group,lattice,operation in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(None,(2.,3.,4.)),OPERATIONS):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{geometry}-{group}-{lattice}-{operation}',s,operation,ids=ids,lattice=lattice))
    for geometry,a,b,lattice,group in product(('orthogonal','skew'),'xyz','xyz',(None,(2.,3.,4.)),('all','half')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base;records.append(compare(args,f'ramp-axes-{geometry}-{a}-{b}-{lattice}-{group}',s,'ramp',a=a,b=b,lattice=lattice,ids=None if group=='all' else s.ids[::2]))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,lattice,operation in product(('point','sphere','body','mixed'),('all','half','empty'),(None,(2.,3.,4.)),OPERATIONS[:-1]):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{group}-{lattice}-{operation}',s,operation,dimension=2,lattice=lattice,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    closed=replace(base,positions=((2.,.5,2.),(2.,1.,2.),(2.,2.5,2.),(2.,4.5,2.)));records.append(compare(args,'closed-clamped-ramp',closed,'ramp'))
    for audit in ('large-axis','small-axis'):audits.append(compare(args,'audit-'+audit,base,'rotate-oblique',audit=audit))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
