"""Muller-Plathe momentum exchanges, finite targets and independent reflections."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,LennardJones,momentum_swap,velocity_verlet
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_momentum_swap import fixture,literal


def shaped(s,shape):
    n=len(s.ids)
    if shape=='sphere':return replace(s,radii=tuple(.2+.05*(i%4) for i in range(n)),angular_velocities=((.1,.2,.3),)*n)
    if shape in ('body','mixed'):
        axes=tuple((0.,)*3 if shape=='mixed' and i%4==0 else (.2,.3,.4) for i in range(n));return replace(s,semiaxes=axes,angular_momenta=tuple((.01,.02,.03) if any(row) else (0.,)*3 for row in axes))
    return s


def compare(args,name,s,*,axis='z',velocity_axis='x',bins=4,swaps=1,target=None,ids=None,every=1,dimension=3,dynamic=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines();lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += [f'fix exchange selected viscosity {every} {velocity_axis} {axis} {bins} swap {swaps} vtarget {"INF" if target is None else format(target,".17g")}','timestep .0001','thermo_style custom step f_exchange','thermo_modify norm no format float %.17g']
    if dynamic:commands += ['pair_style lj/cut 2.5','pair_coeff * * .003 1','pair_modify shift yes','fix integrate all nve']
    output=every;steps=12 if dynamic else every;commands += [f'thermo {output}',f'dump samples all custom {output} owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g',f'run {steps}'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));states=[s];tallies=[0.];events=[];current=s;tally=0.
    if dynamic:
        potential=LennardJones(epsilon=.003)
        for step in range(1,steps+1):
            current=list(velocity_verlet(current,(potential,),.0001,1))[-1][0]
            if step%every==0:
                result=momentum_swap(current,velocity_axis,axis,bins,swaps=swaps,target=target,ids=ids);current=result.state;tally+=result.momentum_transfer;events.append(asdict(result))
            states.append(current);tallies.append(tally)
    else:
        result=momentum_swap(replace(s,step=every),velocity_axis,axis,bins,swaps=swaps,target=target,ids=ids);states.append(result.state);tallies.append(result.momentum_transfer);events.append(asdict(result))
    if dynamic:states=states[::every];tallies=tallies[::every]
    if len(rows)!=(12//every+1 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('momentum-swap source frame count')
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
    rng=Random(82);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple((-1. if 3<=i<=5 else 1.)*rng.uniform(.01,2.) for k in range(3)) for i in s.ids));component=index%3;result=momentum_swap(s,'xyz'[component],'xyz'[(component+1)%3],4 if index%2 else 8,swaps=1+index%3,target=(None,.3,1.)[index%3]);velocities,transfers=literal(s,result.pairs,component);error=max(max(abs(a-b) for row,expected in zip(result.state.velocities,velocities) for a,b in zip(row,expected)),max((abs(a-b) for a,b in zip(result.pair_transfers,transfers)),default=0.))
        if error>3e-14 or abs(result.kinetic_change)>5e-14 or max(map(abs,result.momentum_change))>2e-14:raise AssertionError(('100-digit momentum exchange',index,error,result))
        records.append(dict(case='100-digit-random',index=index,max_absolute_error=error,kinetic_change=result.kinetic_change,momentum_change=result.momentum_change))
    s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((3.,2.,1.),(-1.,4.,5.)),Cell((8.,)*3));result=momentum_swap(s,'x','x',4)
    if result.momentum_transfer!=-4. or result.state.velocities!=((-1.,2.,1.),(3.,4.,5.)) or result.kinetic_change!=0. or result.momentum_change!=(0.,)*3:raise AssertionError('closed equal-mass component swap')
    records.append(dict(case='closed-equal-mass',momentum_transfer=-4.,kinetic_change=0.,momentum_change=result.momentum_change));result=momentum_swap(replace(s,masses=(1.,3.)),'x','x',4)
    if result.momentum_transfer!=-6. or result.state.velocities!=((-3.,2.,1.),(1.,4.,5.)) or result.kinetic_change!=0. or result.momentum_change!=(0.,)*3:raise AssertionError('closed unequal-mass component reflection')
    records.append(dict(case='closed-unequal-mass',momentum_transfer=-6.,kinetic_change=0.,momentum_change=result.momentum_change));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));result=momentum_swap(current,'x','z',4,swaps=2,target=.4);return result.state.velocities,result.pairs,result.momentum_transfer,result.kinetic_change,result.momentum_change
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*8)),('body',dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,82)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.003),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('momentum swap after exact trajectory restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[];axes=tuple((v,p) for v in 'xyz' for p in 'xyz' if v!=p)
    for shape,(velocity_axis,axis),bins,group,swaps,target,every in product(('point','sphere','body','mixed'),axes,(4,8),('all','half'),(1,2),(None,.2,.6),(1,3)):
        s=shaped(base,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'snapshot-{shape}-{velocity_axis}-{axis}-{bins}-{group}-{swaps}-{target}-{every}',s,axis=axis,velocity_axis=velocity_axis,bins=bins,swaps=swaps,target=target,ids=ids,every=every))
    for shape,(velocity_axis,axis),bins,group,swaps,target,every in product(('point','sphere','body','mixed'),(('x','y'),('y','x')),(4,8),('all','half'),(1,2),(None,.2),(1,3)):
        s=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities));s=shaped(s,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'planar-{shape}-{velocity_axis}-{axis}-{bins}-{group}-{swaps}-{target}-{every}',s,axis=axis,velocity_axis=velocity_axis,bins=bins,swaps=swaps,target=target,ids=ids,every=every,dimension=2))
    for shape,(velocity_axis,axis),group,swaps,target,every in product(('point','sphere','body','mixed'),axes,('all','half'),(1,2),(None,.4),(1,3)):
        s=shaped(base,shape);ids=None if group=='all' else (0,2,3,5);records.append(compare(args,f'trajectory-{shape}-{velocity_axis}-{axis}-{group}-{swaps}-{target}-{every}',s,axis=axis,velocity_axis=velocity_axis,swaps=swaps,target=target,ids=ids,every=every,dynamic=True))
    for axis in 'xyz':
        s=replace(base,positions=tuple(tuple(x+8*((i%3)-1) for x in row) for i,row in enumerate(base.positions)));records.append(compare(args,'unwrapped-'+axis,s,axis=axis,swaps=2));records.append(compare(args,'empty-'+axis,base,axis=axis,ids=()));records.append(compare(args,'nonperiodic-'+axis,replace(base,cell=Cell((8.,)*3,periodic=(False,)*3)),axis=axis,swaps=2))
    s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((0.,0.,0.),(-1.,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-zero-candidate-sentinel',s,axis='x',audit='zero-velocity-equals-BIG-distance'))
    s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),(-.05,0.,0.)));audits.append(compare(args,'audit-total-mass',s,axis='x',audit='mass-sum-overflow'))
    s=replace(s,masses=(1e308,1e-308),velocities=((2.,0.,0.),(-1.,0.,0.)));audits.append(compare(args,'audit-weighted-momentum',s,axis='x',audit='mass-velocity-product-overflow'))
    s=replace(base,velocities=tuple(((2e10+1. if i==0 else 3e10 if i==1 else .1) if i<3 else -.1*(i+1),0.,0.) for i in base.ids));audits.append(compare(args,'audit-true-infinite-target',s,axis='x',audit='INF-is-finite-BIG-in-source'))
    audits.append(compare(args,'audit-large-finite-target',base,axis='x',target=1e300,audit='target-subtraction-loses-ranks'))
    s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((1e10+1.,0.,0.),(-1.,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-finite-target-sentinel',s,axis='x',target=1.,audit='finite-target-distance-equals-BIG'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
