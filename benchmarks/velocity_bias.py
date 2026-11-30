"""Ramp and deforming-cell kinetic fields against source and literal geometry."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,ramp_velocity_bias,deformation_velocity_bias,kinetic_analysis
from benchmarks.mass_rotation import write_data,shaped
from tests.test_velocity_bias import affine_oracle,system


def compare(args,label,s,*,kind='ramp',velocity_axis='x',coordinate_axis='y',lattice=None,ids=None,internal='temp',profile='full'):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group];options=dict(ids=ids)
    if kind=='ramp':
        if lattice is not None:commands += ['lattice sc 1 spacing '+' '.join(map(str,lattice))]
        commands += [f'compute flow selected temp/ramp v{velocity_axis} -.1 .2 {coordinate_axis} .5 1.5 units '+('lattice' if lattice else 'box')];bias=ramp_velocity_bias(s,velocity_axis,(-.1,.2),coordinate_axis,(.5,1.5),ids=ids,lattice=lattice)
    else:
        if not any(s.cell.tilts):commands += ['change_box all triclinic']
        lx,ly,lz=s.cell.lengths
        if profile=='full':
            commands += ['fix shape all deform 1 x trate .01 y trate -.02 z trate .005 xy erate .003 xz erate -.001 yz erate .002 remap v units box'];rates=(.01*lx,-.02*ly,.005*lz,.003*ly,-.001*lz,.002*lz)
        else:
            commands += ['fix shape all deform 1 xy erate .003 remap v units box'];rates=(0.,0.,0.,.003*ly,0.,0.)
        internal_style='temp/partial 1 0 1' if internal=='partial' else 'temp/com' if internal=='com' else 'temp';commands += ['compute inner selected '+internal_style,'compute flow selected temp/deform temp inner'];options.update(axes=(1,0,1) if internal=='partial' else None,remove_com=internal=='com');bias=deformation_velocity_bias(s,rates,origin_velocity=tuple(-.5*v for v in rates[:3]),ids=ids)
    commands += ['thermo_style custom step c_flow '+' '.join(f'c_flow[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        parts=line.split()
        if parts and parts[0]=='Step':reading=True
        elif parts and parts[0]=='Loop':reading=False
        elif reading and len(parts)==8 and parts[0]=='0':rows.append(tuple(map(float,parts)))
    if len(rows)!=1:raise AssertionError('expected one static source flow frame')
    result=kinetic_analysis(s,bias=bias,**options);expected=np.array((result.temperature,*result.tensor));error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))))
    if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,rows,result,bias))
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(dict(bias=bias,kinetics=asdict(result)),indent=2)+'\n');record=dict(case=label,frames=1,max_scaled_error=error);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(81);records=[];s=system()
    for case in range(30):
        rates=tuple(rng.uniform(-.3,.3) for k in range(6));origin=tuple(rng.uniform(-.1,.1) for k in range(3));expected=affine_oracle(s,rates,origin);actual=deformation_velocity_bias(s,rates,origin_velocity=origin,wrapped=False);error=float(np.max(abs(np.array(actual)-expected)))
        if error>6e-17:raise AssertionError('100-digit tilted affine field')
        records.append(dict(case=case,max_absolute_error=error))
    for scale in (1e-200,1.,1e200):
        state=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),cell=Cell(tuple(v*scale for v in s.cell.lengths),tuple(v*scale for v in s.cell.tilts)));rates=(.1,-.04,.02,.03,-.01,.02);actual=deformation_velocity_bias(state,tuple(v*scale for v in rates),wrapped=False);expected=affine_oracle(s,rates);error=float(np.max(abs(np.array(actual)/scale-expected)))
        if error>1e-17:raise AssertionError('deformation field unit scaling')
        records.append(dict(case='length-time-units',scale=scale,max_normalized_error=error))
    state=State(range(5),(1.,)*5,tuple((0.,y,0.) for y in (-1.,0.,1.,2.,3.)),((0.,)*3,)*5);actual=ramp_velocity_bias(state,'x',(-2.,4.),'y',(0.,2.));expected=((-2.,0.,0.),(-2.,0.,0.),(1.,0.,0.),(4.,0.,0.),(4.,0.,0.))
    if actual!=expected:raise AssertionError('closed clamped ramp')
    records.append(dict(case='closed-clamped-ramp',exact=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));biases=(deformation_velocity_bias(current,(.1,-.04,.02,.03,-.01,.02)),ramp_velocity_bias(current,'x',(-.1,.2),'y',(1.,4.)));return [dict(bias=bias,kinetics=asdict(kinetic_analysis(current,bias=bias,axes=axes,remove_com=com))) for bias,axes,com in product(biases,((1,1,1),(1,0,1)),(False,True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('velocity fields after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];base=replace(system(),masses=(1.,2.,3.,4.))
    for geometry,group,lattice,a,b in product(('orthogonal','skew','unwrapped'),('all','half','single','empty'),(None,(2.,3.,4.)),'xyz','xyz'):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'ramp-{geometry}-{group}-{lattice}-{a}-{b}',s,velocity_axis=a,coordinate_axis=b,lattice=lattice,ids=ids))
    for geometry,group,profile,internal in product(('orthogonal','skew','unwrapped'),('all','half','single','empty'),('full','shear'),('temp','partial','com')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'deform-{geometry}-{group}-{profile}-{internal}',s,kind='deform',profile=profile,internal=internal,ids=ids))
    for shape,kind in product(('sphere','body','mixed'),('ramp','deform')):records.append(compare(args,'finite-'+shape+'-'+kind,shaped(base,shape),kind=kind))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
