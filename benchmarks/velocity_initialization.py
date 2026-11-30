"""Seeded source velocity streams, thermal creation and independent RNG checks."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,velocity_initialization
from matterweave.velocity_initialization import _ParkMiller
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.native_physics import write_data as write_full
from tests.test_velocity_initialization import system,gaussian_oracle


def binary_system():
    return replace(system(),masses=(1.,2.,3.,4.),positions=((2.,2.,2.),(3.,2.5,2.),(2.5,3.5,2.25),(4.25,3.,2.75)),cell=Cell((8.,)*3,(1.,-.5,.25)))


def compare(args,label,s,temperature,seed,*,distribution='uniform',loop='all',linear=True,angular=False,add=False,ids=None,extra=None,dimension=3,constraints=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)))
    if constraints:write_full(root/'system.data',s,dict(bonds=((0,1,1),(2,3,1))));style='full'
    else:style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines];(root/'system.data').write_text('\n'.join(lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen);commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style not in ('atomic','full'):commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if constraints:commands += ['bond_style harmonic','bond_coeff 1 0 1','fix locks all shake 1e-8 100 0 b 1']
    commands += ['compute measure selected temp']
    if extra is not None:commands += [f'compute_modify measure extra/dof {extra}']
    extra_fields=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';dump=' id vx vy vz'+extra_fields+' modify sort id format float %.17g';commands += ['write_dump all custom before.dump'+dump,f'velocity selected create {temperature:.17g} {seed} dist {distribution} loop {loop} mom '+('yes' if linear else 'no')+' rot '+('yes' if angular else 'no')+' sum '+('yes' if add else 'no')+' temp measure','thermo_style custom step c_measure '+' '.join(f'c_measure[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 0','write_dump all custom after.dump'+dump];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        parts=line.split()
        if parts and parts[0]=='Step':reading=True
        elif parts and parts[0]=='Loop':reading=False
        elif reading and len(parts)==8 and parts[0]=='0':rows.append(tuple(map(float,parts)))
    if len(rows)!=1:raise AssertionError('expected one source initialized frame')
    frames=[]
    for name in ('before.dump','after.dump'):
        lines=(root/name).read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));frames.append(np.array([list(map(float,row.split())) for row in lines[start+1:start+1+len(s.ids)]]))
    result=velocity_initialization(s,temperature,seed,ids=ids,distribution=distribution,loop=loop,remove_linear=linear,remove_angular=angular,add=add,dimension=dimension,extra_dof=extra,constraint_dof=2 if constraints else 0);record=dict(case=label,frames=1,uniform_draws=result.uniform_draws)
    if audit:
        source=float(rows[0][1]);native=result.final_kinetics.temperature
        if np.isfinite(source) and source!=0.:raise AssertionError('expected source raw kinetic intermediate range loss')
        if abs(native/temperature-1)>2e-15:raise AssertionError('finite native initialized temperature')
        record.update(source_temperature=str(source),native_temperature=native,reason='source raw velocity squares overflow before applying finite small masses')
    else:
        error=float(np.max(abs(frames[1][:,1:4]-result.state.velocities)));expected=np.array((result.final_kinetics.temperature,*result.final_kinetics.tensor));moment_error=float(np.max(abs(np.array(rows)[0,1:]-expected)/np.maximum(1.,abs(expected))))
        if not np.isfinite(error+moment_error) or max(error,moment_error)>3e-12:raise AssertionError((label,error,moment_error,frames,rows,result))
        record.update(max_velocity_error=error,max_scaled_moment_error=moment_error)
    if extra_fields and not np.array_equal(frames[0][:,4:],frames[1][:,4:]):raise AssertionError('source velocity creation changed particle spin')
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[str(v) if not np.isfinite(v) else v for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=_ParkMiller(1,[10000])
    for n in range(1,10001):
        value=rng.uniform()
        if n in (1,2,3,100,10000):
            expected=pow(16807,n,2147483647)
            if rng.seed!=expected or value!=(1./2147483647)*expected:raise AssertionError('modular RNG jump-ahead')
            records.append(dict(case='modular-jump-ahead',draw=n,state=rng.seed,exact=True))
    for seed in (1,81797,2147483646):
        rng=_ParkMiller(seed,[1000]);expected=gaussian_oracle(seed,12);actual=tuple(rng.gaussian() for k in expected);error=max(abs(a-b) for a,b in zip(actual,expected))
        if error>3e-15:raise AssertionError('100-digit Gaussian polar transform')
        records.append(dict(case='100-digit-gaussian',seed=seed,max_absolute_error=error))
    size=4096;s=State(range(size),tuple(float((1+i%4)**2) for i in range(size)),((0.,)*3,)*size,((0.,)*3,)*size)
    for distribution,expected,tolerance in (('uniform',1/12,.004),('gaussian',1.,.06)):
        result=velocity_initialization(s,1.,81797,distribution=distribution);values=tuple(v*sqrt(m) for m,row in zip(s.masses,result.raw_velocities) for v in row);mean=fsum(values)/len(values);second=fsum(v*v for v in values)/len(values)
        if abs(mean)>.04 or abs(second-expected)>tolerance:raise AssertionError('mass-scaled raw velocity moments')
        records.append(dict(case='raw-distribution-moments',distribution=distribution,samples=len(values),mean=mean,second_moment=second,expected_second_moment=expected,final_temperature=result.final_kinetics.temperature))
    for mass in (1e-309,1e308):
        result=velocity_initialization(replace(system(),masses=(mass,)*4),.2,71219,distribution='gaussian');error=abs(result.final_kinetics.temperature/.2-1)
        if error>3e-15:raise AssertionError('extreme-mass initialization')
        records.append(dict(case='extreme-masses',mass=mass,target_relative_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(velocity_initialization(current,.1,81797,distribution='gaussian',loop=loop,add=add)) for loop,add in (('all',False),('geom',True))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('seeded initialization after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=binary_system()
    for loop,distribution,linear,angular,add,target,group,seed in product(('all','local','geom'),('uniform','gaussian'),(False,True),(False,True),(False,True),(.01,1.),('all','half'),(1,2147483646)):
        ids=None if group=='all' else base.ids[::2];records.append(compare(args,f'core-{loop}-{distribution}-mom{linear}-rot{angular}-add{add}-T{target}-{group}-seed{seed}',base,target,seed,loop=loop,distribution=distribution,linear=linear,angular=angular,add=add,ids=ids))
    for shape,geometry,loop,distribution,group,angular in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','local','geom'),('uniform','gaussian'),('all','half'),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'{shape}-{geometry}-{loop}-{distribution}-{group}-rot{angular}',s,.2,71219,ids=ids,loop=loop,distribution=distribution,angular=angular))
    for loop,distribution,group in product(('all','local','geom'),('uniform','gaussian'),('all','half')):
        ids=None if group=='all' else base.ids[::2]
        for target,extra in ((.2,0.),(0.,None)):records.append(compare(args,f'extra{extra}-T{target}-{loop}-{distribution}-{group}',base,target,81797,ids=ids,loop=loop,distribution=distribution,extra=extra))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for loop,distribution,linear,angular in product(('all','local','geom'),('uniform','gaussian'),(False,True),(False,True)):records.append(compare(args,f'planar-{loop}-{distribution}-mom{linear}-rot{angular}',planar,.2,81797,loop=loop,distribution=distribution,linear=linear,angular=angular,dimension=2))
    for loop,distribution in product(('all','local'),('uniform','gaussian')):records.append(compare(args,'shake-'+loop+'-'+distribution,base,.2,81797,loop=loop,distribution=distribution,constraints=True))
    for distribution,group in product(('uniform','gaussian'),('all','half')):records.append(compare(args,'geometry-max-seed-'+distribution+'-'+group,base,.2,2147483647,loop='geom',distribution=distribution,ids=None if group=='all' else base.ids[::2]))
    s=State(range(16),(3e-308,)*16,tuple((1.+i%4,1.+i//4,2.) for i in range(16)),((0.,)*3,)*16,Cell((8.,)*3));audits.append(compare(args,'audit-small-mass-squares',s,.2,71219,distribution='gaussian',audit=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
