"""Atom-style HEX fields, requested/measured heat and source range audits."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from math import ulp
from random import Random
import subprocess

import numpy as np

from matterweave import (State,Cell,BlockRegion,SphereRegion,MovingRegion,LennardJones,
    heat_exchange,particle_heat_exchange,particle_heat_rate_exchange,velocity_verlet)
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_particle_heat import literal,fixture
from matterweave.velocity_initialization import _position


def region_for(kind,dimension):
    if kind=='none':return None
    if kind=='sphere':return SphereRegion((2.7,2.7,0. if dimension==2 else 2.3),1.4)
    if kind=='moving':return MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.))
    return BlockRegion((-1.,3.3,-1.,4.,-1.,4.))


def prepare(root,s,ids,region,dimension,every,dt,rate,equal):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if region is not None:commands += source_regions(region,dual=False)
    if equal:commands += [f'variable heatrate equal "{rate:.17g}*(1+.01*step)"']
    commands += [f'fix heating selected heat {every} '+('v_heatrate' if equal else format(rate,'.17g'))+(' region container' if region is not None else ''),f'timestep {dt:.17g}','thermo_style custom step f_heating','thermo_modify norm no format float %.17g'];return s,commands


def field_rates(s,rate,mode,step,timed):
    weights=tuple((i+1)/len(s.ids)*(-1. if mode=='signed' and i%2 else 1.) for i in range(len(s.ids))) if mode!='spatial' else tuple(.4+.1*_position(s,i,True)[0] for i in range(len(s.ids)))
    return tuple(rate*w*(1+.01*step if timed else 1.) for w in weights)


def compare(args,name,s,*,ids=None,region=None,dimension=3,every=1,fraction=.25,mode='owner',timed=False,dynamic=False,rate=None,dt=.001,audit=None):
    before=heat_exchange(replace(s,step=every),0.,ids=ids,region=region,dimension=dimension)
    if rate is None:rate=fraction*before.thermal_before/(every*dt)
    root=args.out/name;s,commands=prepare(root,s,ids,region,dimension,every,dt,rate,False);weights=tuple((i+1)/len(s.ids)*(-1. if mode=='signed' and i%2 else 1.) for i in range(len(s.ids)));expression='(.4+.1*x)' if mode=='spatial' else '('+'+'.join(f'({w:.17g})*(id=={i})' for i,w in enumerate(weights,1))+')';variable=f'variable heatrate atom "{rate:.17g}*{expression}'+('*(1+.01*step)' if timed else '')+'"'
    for index,line in enumerate(commands):
        if line.startswith('fix heating '):commands[index]=f'fix heating selected heat {every} v_heatrate'+(' region container' if region is not None else '');commands.insert(index,variable);break
    if dynamic:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','fix integrate all nve']
    output=1 if dynamic else every;steps=12 if dynamic else every;commands += [f'thermo {output}',f'dump samples all custom {output} owners.dump id xu yu zu vx vy vz v_heatrate','dump_modify samples sort id format float %.17g',f'run {steps}'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));states=[s];scales=[1.];events=[];current=s
    if dynamic:
        potential=LennardJones(epsilon=.03);scale=1.
        for step in range(1,steps+1):
            current=list(velocity_verlet(current,(potential,),dt,1))[-1][0]
            if step%every==0:
                rates=field_rates(current,rate,mode,step,timed);result=particle_heat_rate_exchange(current,rates,dt,every=every,ids=ids,region=region,dimension=dimension);current=result.state;scale=result.mean_factor;events.append(asdict(result))
            states.append(current);scales.append(scale)
    else:
        current=replace(current,step=every);rates=field_rates(current,rate,mode,every,timed);result=particle_heat_rate_exchange(current,rates,dt,every=every,ids=ids,region=region,dimension=dimension);states.append(result.state);scales.append(result.mean_factor);events.append(asdict(result))
    if len(rows)!=(13 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('particle heat source frame count')
    error=0.
    for row,owners,current,factor in zip(rows,source,states,scales):
        rates=field_rates(current,rate,mode,int(row[0]),timed);expected=np.array((factor,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel(),*rates));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7]))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        expected=np.array(states[-1].velocities);observed=source[-1][:,4:7]
        if np.isfinite(rows[-1][1]) and np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-10,atol=0.):raise AssertionError('particle heat source audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native particle heat audit must remain finite')
    elif not np.isfinite(error) or error>1e-11:raise AssertionError((name,error,rows,events))
    (root/'native.json').write_text(json.dumps(dict(scales=scales,events=events),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(83);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));ids=None if index%2 else s.ids[::2];dimension=2 if index%3 else 3;before=heat_exchange(s,0.,ids=ids,dimension=dimension).thermal_before;fields=tuple(rng.uniform(-.6,.6)*before for _ in s.ids);result=particle_heat_exchange(s,fields,ids=ids,dimension=dimension);velocities,factors,change=literal(s,fields,ids,dimension);error=max(max(abs(a-b) for row,expected in zip(result.state.velocities,velocities) for a,b in zip(row,expected)),max(abs(a-b) for a,b in zip(result.factors,factors)),abs(result.actual_energy-change))
        if error>4e-14 or max(map(abs,result.momentum_change))>3e-14:raise AssertionError(('100-digit atom-style heat',index,error,result))
        records.append(dict(case='100-digit-random',index=index,max_absolute_error=error,momentum_change=result.momentum_change))
    s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1.,0.,0.),(-1.,0.,0.)));result=particle_heat_exchange(s,(3.,0.))
    if result.state.velocities!=((1.5,0.,0.),(-1.5,0.,0.)) or result.actual_energy!=1.25 or result.requested_energy!=3. or result.factors!=(2.,1.):raise AssertionError('closed nonuniform source heat rule')
    records.append(dict(case='closed-nonuniform',requested=3.,actual=1.25,factors=result.factors));result=particle_heat_exchange(replace(s,velocities=((3.,0.,0.),(1.,0.,0.))),(3.,0.))
    if result.actual_energy!=5.25 or result.state.velocities!=((4.5,0.,0.),(-.5,0.,0.)):raise AssertionError('closed common-boost dependence')
    records.append(dict(case='closed-boost-dependence',requested=3.,actual=5.25));result=particle_heat_exchange(s,(.5,)*2)
    if abs(result.actual_energy-.5)>3e-16 or result.state!=heat_exchange(s,.5).state:raise AssertionError('uniform field equals one scalar impulse')
    records.append(dict(case='closed-uniform',requested_sum=1.,actual=result.actual_energy));result=particle_heat_exchange(s,(-1.,0.))
    if result.state.velocities!=((.5,0.,0.),(-.5,0.,0.)) or result.actual_energy!=-.75:raise AssertionError('closed zero individual scale')
    records.append(dict(case='closed-zero-individual-scale',requested=-1.,actual=-.75));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities);r=particle_heat_exchange(current,(.0001,.0002,.0003,.0004));return r.state.velocities,r.factors,r.actual_energy,r.thermal_before,r.thermal_after,r.momentum_change
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,83)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('particle heat after exact trajectory restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,geometry,dimension):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,)*3,(s.cell.tilts[0],0.,0.)))
        return shaped(s,shape)
    for shape,geometry,group,region_kind,dimension,every,mode,fraction in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),('none','block','sphere'),(2,3),(1,3),('owner','signed'),(.25,-.25)):
        s=state(shape,geometry,dimension);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{region_kind}-{dimension}-{every}-{mode}-{fraction}',s,ids=ids,region=region_for(region_kind,dimension),dimension=dimension,every=every,mode=mode,fraction=fraction))
    for shape,geometry,group,dimension,fraction in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half'),(2,3),(.25,-.25)):
        s=state(shape,geometry,dimension);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'spatial-{shape}-{geometry}-{group}-{dimension}-{fraction}',s,ids=ids,dimension=dimension,mode='spatial',fraction=fraction,timed=True))
    for shape,group,every in product(('point','sphere','body','mixed'),('all','half'),(1,3)):
        s=state(shape,'orthogonal',3);records.append(compare(args,f'zero-{shape}-{group}-{every}',s,ids=None if group=='all' else s.ids[::2],every=every,fraction=0.))
    for shape,group,region_kind,dimension,every,mode,rate in product(('point','sphere','body','mixed'),('all','half'),('none','moving'),(2,3),(1,3),('owner','signed','spatial'),(.01,-.01)):
        s=state(shape,'orthogonal',dimension);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{group}-{region_kind}-{dimension}-{every}-{mode}-{rate}',s,ids=ids,region=region_for(region_kind,dimension),dimension=dimension,every=every,mode=mode,rate=rate,timed=True,dynamic=True))
    origin=float(2**30);s=State((0,1),(1.,3.),((1.,1.,1.),(2.,1.,1.)),((origin-1.,0.,0.),(origin+1.,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-boosted-subtraction',s,fraction=.25,audit='laboratory-KE-cancellation'))
    s=replace(s,masses=(1.,)*2,velocities=((1e-150,0.,0.),(-1e-150,0.,0.)));audits.append(compare(args,'audit-scale-ratio',s,rate=1e303,audit='energy-ratio-overflow'))
    s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),(-.1,0.,0.)));audits.append(compare(args,'audit-total-mass',s,fraction=.25,dt=1.,audit='mass-sum-overflow'))
    s=replace(s,masses=(1e-200,)*2,velocities=((1e200,0.,0.),(-1e200,0.,0.)));audits.append(compare(args,'audit-weighted-squares',s,fraction=.25,audit='bare-square-overflow'))
    s=replace(s,masses=(1.,)*2,velocities=((1.,0.,0.),(-1.,0.,0.)));audits.append(compare(args,'audit-rate-product',s,rate=1e308,every=3,dt=1e-300,audit='rate-product-overflow'));s=replace(s,velocities=((0.,)*3,)*2);audits.append(compare(args,'audit-zero-motion-zero-field',s,rate=0.,audit='zero-over-zero'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
