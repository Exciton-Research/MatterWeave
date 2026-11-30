"""Muller-Plathe ranked exchanges, source trajectories and independent reflections."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,LennardJones,thermal_swap,velocity_verlet
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_thermal_swap import fixture,literal


def shaped(s,shape):
    n=len(s.ids)
    if shape=='sphere':return replace(s,radii=tuple(.2+.05*(i%4) for i in range(n)),angular_velocities=((.1,.2,.3),)*n)
    if shape in ('body','mixed'):
        axes=tuple((0.,)*3 if shape=='mixed' and i%4==0 else (.2,.3,.4) for i in range(n));return replace(s,semiaxes=axes,angular_momenta=tuple((.01,.02,.03) if any(row) else (0.,)*3 for row in axes))
    return s


def compare(args,name,s,*,axis='x',bins=4,swaps=1,ids=None,every=1,dimension=3,dynamic=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines();lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += [f'fix exchange selected thermal/conductivity {every} {axis} {bins} swap {swaps}','timestep .0001','thermo_style custom step f_exchange','thermo_modify norm no format float %.17g']
    if dynamic:commands += ['pair_style lj/cut 2.5','pair_coeff * * .003 1','pair_modify shift yes','fix integrate all nve']
    output=every;steps=12 if dynamic else every;commands += [f'thermo {output}',f'dump samples all custom {output} owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g',f'run {steps}'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));states=[s];tallies=[0.];events=[];current=s;tally=0.
    if dynamic:
        potential=LennardJones(epsilon=.003)
        for step in range(1,steps+1):
            current=list(velocity_verlet(current,(potential,),.0001,1))[-1][0]
            if step%every==0:
                result=thermal_swap(current,axis,bins,swaps=swaps,ids=ids);current=result.state;tally+=result.energy_transfer;events.append(asdict(result))
            states.append(current);tallies.append(tally)
    else:
        result=thermal_swap(replace(s,step=every),axis,bins,swaps=swaps,ids=ids);states.append(result.state);tallies.append(result.energy_transfer);events.append(asdict(result))
    if dynamic:states=states[::every];tallies=tallies[::every]
    if len(rows)!=(12//every+1 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('thermal-swap source frame count')
    error=0.
    for row,owners,current,tally in zip(rows,source,states,tallies):
        expected=np.array((tally,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(states[-1].velocities);observed=source[-1][:,4:7]
        if np.isfinite(rows[-1][1]) and np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-12,atol=0.) and abs(rows[-1][1]-tallies[-1])<=1e-12*max(1.,abs(tallies[-1])):raise AssertionError('audited source exchange must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native exchange audit must remain finite')
    elif not np.isfinite(error) or error>3e-11:raise AssertionError((name,error,rows,events))
    (root/'native.json').write_text(json.dumps(dict(tallies=tallies,events=events),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(81);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));result=thermal_swap(s,'xyz'[index%3],4 if index%2 else 8,swaps=1+index%3);velocities,transfers=literal(s,result.pairs);error=max(max(abs(a-b) for row,target in zip(result.state.velocities,velocities) for a,b in zip(row,target)),max((abs(a-b) for a,b in zip(result.pair_transfers,transfers)),default=0.))
        if error>4e-14 or abs(result.kinetic_change)>8e-14 or max(map(abs,result.momentum_change))>2e-14:raise AssertionError(('100-digit exchange',index,error,result))
        records.append(dict(case='100-digit-random',index=index,max_absolute_error=error,kinetic_change=result.kinetic_change,momentum_change=result.momentum_change))
    s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((3.,0.,0.),(0.,)*3),Cell((8.,)*3));result=thermal_swap(s,'x',4)
    if result.energy_transfer!=4.5 or result.state.velocities!=tuple(reversed(s.velocities)) or result.kinetic_change!=0. or result.momentum_change!=(0.,)*3:raise AssertionError('closed equal-mass swap')
    records.append(dict(case='closed-equal-mass',energy_transfer=4.5,kinetic_change=0.,momentum_change=result.momentum_change));result=thermal_swap(replace(s,masses=(1.,3.)),'x',4)
    if result.energy_transfer!=3.375 or result.state.velocities!=((-1.5,0.,0.),(1.5,0.,0.)) or result.kinetic_change!=0. or result.momentum_change!=(0.,)*3:raise AssertionError('closed unequal-mass reflection')
    records.append(dict(case='closed-unequal-mass',energy_transfer=3.375,kinetic_change=0.,momentum_change=result.momentum_change));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));result=thermal_swap(current,'x',4,swaps=2);return result.state.velocities,result.pairs,result.energy_transfer,result.kinetic_change,result.momentum_change
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*8)),('body',dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.003),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('thermal swap after exact trajectory restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    for shape,axis,bins,group,swaps,every in product(('point','sphere','body','mixed'),'xyz',(4,8),('all','half'),(1,2,9),(1,3)):
        s=shaped(base,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'snapshot-{shape}-{axis}-{bins}-{group}-{swaps}-{every}',s,axis=axis,bins=bins,swaps=swaps,ids=ids,every=every))
    for shape,axis,bins,group,swaps,every in product(('point','sphere','body','mixed'),'xy',(4,8),('all','half'),(1,2),(1,3)):
        s=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities));s=shaped(s,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'planar-{shape}-{axis}-{bins}-{group}-{swaps}-{every}',s,axis=axis,bins=bins,swaps=swaps,ids=ids,every=every,dimension=2))
    for shape,axis,group,swaps,every in product(('point','sphere','body','mixed'),'xyz',('all','half'),(1,2),(1,3)):
        s=shaped(base,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'trajectory-{shape}-{axis}-{group}-{swaps}-{every}',s,axis=axis,swaps=swaps,ids=ids,every=every,dynamic=True))
    for axis in 'xyz':
        s=replace(base,positions=tuple(tuple(x+8*((i%3)-1) for x in row) for i,row in enumerate(base.positions)));records.append(compare(args,'unwrapped-'+axis,s,axis=axis,swaps=2));records.append(compare(args,'empty-'+axis,base,axis=axis,ids=()));records.append(compare(args,'nonperiodic-'+axis,replace(base,cell=Cell((8.,)*3,periodic=(False,)*3)),axis=axis,swaps=2))
    s=State((0,1),(2.,)*2,((.2,0.,0.),(4.2,0.,0.)),((2e5,0.,0.),(1e5,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-energy-sentinel',s,audit='valid-cold-energy-equals-BIG'))
    s=replace(s,masses=(1e308,)*2,velocities=((.5,0.,0.),(.25,0.,0.)));audits.append(compare(args,'audit-total-mass',s,audit='mass-sum-overflow'))
    s=replace(s,masses=(1e-200,)*2,velocities=((2e200,0.,0.),(1e200,0.,0.)));audits.append(compare(args,'audit-weighted-squares',s,audit='raw-square-overflow'))
    s=replace(s,masses=(1.,3.),velocities=((2.**53+4.,0.,0.),(2.**53,0.,0.)));audits.append(compare(args,'audit-boosted-transfer',s,audit='lab-energy-transfer-rounding'))
    tied=replace(base,masses=(1.,)*8,velocities=((.1,.2,.3),)*8);records.append(compare(args,'equal-energies-inactive',tied,swaps=2))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
