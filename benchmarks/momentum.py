"""Snapshot momentum projection against source fixes and independent equations."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,momentum_correction,kinetic_analysis,profile_kinetics
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.gyration import boxed
from tests.test_momentum import system,oracle,disparate_rotation
from tests.test_group_rotation import near_line


def compare(args,label,s,flags,angular,rescale,ids=None,audit=None,scale=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    extra=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';commands += ['fix correction selected momentum 1 linear '+' '.join(map(str,flags))+(' angular' if angular else '')+(' rescale' if rescale else ''),'thermo_style custom step','thermo 1','dump samples all custom 1 dump id vx vy vz'+extra,'dump_modify samples sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    lines=(root/'dump').read_text().splitlines();frames=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    if len(frames)!=2:raise AssertionError('expected before/after source momentum frames')
    result=momentum_correction(s,ids=ids,linear=flags,angular=angular,rescale=rescale);errors=[float(np.max(abs(frame[:,1:4]-expected))) for frame,expected in zip(frames,(s.velocities,result.state.velocities))];error=float(np.max(errors));record=dict(case=label,frames=len(frames),max_absolute_error=error if np.isfinite(error) else 'nonfinite')
    if audit=='rescale-ratio':
        if np.all(np.isfinite(frames[1][:,1:4])):raise AssertionError('expected overflowing source kinetic-energy ratio')
        record.update(reason='source kinetic-energy ratio overflows before its representable square root',native_rescale_factor=result.rescale_factor,native_energy_relative_error=abs(result.kinetic_after/result.kinetic_before-1))
    elif audit:
        expected_omega=(0.,-.2,.3) if scale<=1. else (.1,-.2,.3);center=np.mean(s.positions,axis=0);prediction=np.array(s.velocities)-np.cross(expected_omega,np.array(s.positions)-center);prediction_error=float(np.max(abs(frames[1][:,1:4]-prediction)))
        if prediction_error>2e-12:raise AssertionError(('source unit-dependent omega prediction',label,prediction_error))
        record.update(reason=audit,source_prediction_error=prediction_error,source_branch_omega=expected_omega)
    elif not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,frames,result))
    if extra and not np.array_equal(frames[0][:,4:],frames[1][:,4:]):raise AssertionError('source orbital correction changed particle spin')
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[[str(v) if not np.isfinite(v) else v for v in row] for row in frame.tolist()] for frame in frames],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),masses=(1.,2.,3.,4.))
    for flags,angular,rescale in product(tuple(product((0,1),repeat=3)),(False,True),(False,True)):
        expected,omega,factor=oracle(s,flags,angular,rescale);r=momentum_correction(s,linear=flags,angular=angular,rescale=rescale);error=max(float(np.max(abs(np.array(r.state.velocities)-expected))),max(abs(a-b) for a,b in zip(r.removed_angular_velocity,omega)));factor_error=abs(r.rescale_factor/factor-1)
        if error>3e-16 or factor_error>5e-15:raise AssertionError('100-digit momentum projection')
        records.append(dict(case='100-digit',flags=flags,angular=angular,rescale=rescale,max_absolute_error=error,rescale_relative_error=factor_error))
    s=disparate_rotation();r=momentum_correction(s,angular=True);restored=momentum_correction(s,angular=True,rescale=True)
    if r.state.velocities[:6]!=((0.,)*3,)*6 or r.state.velocities[6:]!=s.velocities[6:]:raise AssertionError('disparate rigid and thermal velocities')
    with localcontext() as ctx:
        ctx.prec=100;factor=float((Decimal(r.kinetic_before)/Decimal(r.kinetic_after)).sqrt())
    energy_error=abs(restored.kinetic_after/restored.kinetic_before-1);factor_error=abs(restored.rescale_factor-factor)/ulp(factor)
    if energy_error>4e-16 or factor_error>1:raise AssertionError('finite square root of an overflowing energy ratio')
    records.append(dict(case='disparate-rotation-rescale',energy_before=r.kinetic_before,remaining_thermal_energy=r.kinetic_after,rescale_factor=restored.rescale_factor,rescale_error_ulps=factor_error,energy_relative_error=energy_error))
    velocities=((1e150,0.,0.),(-1e150,0.,0.),(1e-150,0.,0.),(-1e-150,0.,0.));s=State(range(4),(1.,)*4,((1.,)*3,)*4,velocities,Cell((8.,)*3))
    for name,result in (('momentum',momentum_correction(s).state.velocities),('kinetic',kinetic_analysis(s,remove_com=True).thermal_velocities),('profile',profile_kinetics(s,(1,1,1)).kinetics.thermal_velocities)):
        if result!=velocities:raise AssertionError('independently stored small thermal rows')
        records.append(dict(case='mixed-velocity-scales',analysis=name,exact=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(momentum_correction(current,linear=flags,angular=angular,rescale=True)) for flags,angular in (((1,1,1),False),((1,0,1),True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('identical correction after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=replace(system(),masses=(1.,2.,3.,4.))
    for shape,geometry,group,flags,angular,rescale in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single'),tuple(product((0,1),repeat=3)),(False,True),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],);records.append(compare(args,f'{shape}-{geometry}-{group}-{flags}-angular{angular}-rescale{rescale}',s,flags,angular,rescale,ids))
    for scale in (.1,1.,10.):
        s=boxed(near_line(),scale);s=replace(s,velocities=tuple(tuple(v*scale for v in row) for row in s.velocities));audits.append(compare(args,'audit-near-line-'+str(scale),s,(0,0,0),True,False,audit='source dimensional determinant selects different angular modes after changing length units',scale=scale))
    binary_box=replace(boxed(disparate_rotation()),cell=Cell((16.,)*3))
    audits.append(compare(args,'audit-rescale-ratio',binary_box,(1,1,1),True,True,audit='rescale-ratio'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
