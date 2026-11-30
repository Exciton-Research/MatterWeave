"""Scalar HEX impulses, preserved selected momentum and thermal range audits."""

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
    heat_exchange,heat_rate_exchange,velocity_verlet)
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_heat_exchange import literal,fixture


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


def compare(args,name,s,*,ids=None,region=None,dimension=3,every=1,fraction=.25,equal=False,dynamic=False,rate=None,dt=.001,audit=None):
    # Snapshot region membership is evaluated at the heat event's step.
    before=heat_exchange(replace(s,step=every),0.,ids=ids,region=region,dimension=dimension)
    if rate is None:rate=fraction*before.thermal_before/(every*dt)
    root=args.out/name;s,commands=prepare(root,s,ids,region,dimension,every,dt,rate,equal)
    if dynamic:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','fix integrate all nve']
    output=1 if dynamic else every;steps=12 if dynamic else every;commands += [f'thermo {output}',f'dump samples all custom {output} owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g',f'run {steps}'];rows=run_source(args,root,commands);source=dump_rows(root/'owners.dump',len(s.ids));states=[s];scale=1.;scales=[scale];reports=[];current=s
    if dynamic:
        potential=LennardJones(epsilon=.03)
        for step in range(1,steps+1):
            current=list(velocity_verlet(current,(potential,),dt,1))[-1][0]
            if step%every==0:
                result=heat_rate_exchange(current,rate*(1+.01*step) if equal else rate,dt,every=every,ids=ids,region=region,dimension=dimension);current=result.state;scale=result.factor;reports.append(asdict(result))
            states.append(current);scales.append(scale)
    else:
        current=replace(current,step=every);result=heat_rate_exchange(current,rate*(1+.01*every) if equal else rate,dt,every=every,ids=ids,region=region,dimension=dimension);states.append(result.state);scales.append(result.factor);reports.append(asdict(result))
    if len(rows)!=(13 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source heat-exchange frame count')
    error=0.
    for row,owners,current,factor in zip(rows,source,states,scales):
        expected=np.array((factor,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel()));observed=np.array((row[1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        observed=source[-1][:,4:7];expected=np.array(states[-1].velocities)
        if np.isfinite(rows[-1][1]) and np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-10,atol=0.):raise AssertionError('source heat audit must differ from the finite native update')
        if not np.all(np.isfinite(expected)):raise AssertionError('native heat update must remain finite')
    elif not np.isfinite(error) or error>9e-12:raise AssertionError((name,error,rows,reports))
    (root/'native.json').write_text(json.dumps(dict(scales=scales,events=reports),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def rejected(args,name,s,ids=None,region=None):
    root=args.out/name;s,commands=prepare(root,s,ids,region,3,1,.001,0.,False);commands += ['run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Fix heat group has no atoms' not in completed.stdout:raise AssertionError('source empty heat selection rejects even zero heat')
    actual=heat_exchange(s,0.,ids=ids,region=region)
    if actual.state is not s:raise AssertionError('native zero heat leaves an empty selection unchanged')
    (root/'native.json').write_text(json.dumps(asdict(actual),indent=2)+'\n');return dict(case=name,source_rejected=True,native_zero_heat_unchanged=True)


def independent():
    rng=Random(80);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));ids=None if index%2 else s.ids[::2];dimension=2 if index%3 else 3;before=heat_exchange(s,0.,ids=ids,dimension=dimension).thermal_before;energy=(.25,-.5,0.)[index%3]*before;actual=heat_exchange(s,energy,ids=ids,dimension=dimension);factor,thermal,velocities=literal(s,energy,ids,dimension);error=max(abs(actual.factor-factor),abs(actual.thermal_before-thermal),abs(actual.actual_energy-energy),max(abs(a-b) for row,target in zip(actual.state.velocities,velocities) for a,b in zip(row,target)))
        if error>3e-14:raise AssertionError(('100-digit scalar heat impulse',index,error))
        records.append(dict(case='100-digit-random',index=index,max_absolute_error=error,max_momentum_change=max(map(abs,actual.momentum_change))))
    s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((3.,1.,0.),(1.,1.,0.)));actual=heat_exchange(s,3.)
    if actual.factor!=2. or actual.thermal_before!=1. or actual.thermal_after!=4. or actual.state.velocities!=((4.,1.,0.),(0.,1.,0.)) or actual.momentum_change!=(0.,)*3:raise AssertionError('closed moving-reservoir heating impulse')
    records.append(dict(case='closed-moving-reservoir',factor=2.,thermal_before=1.,thermal_after=4.,momentum_change=actual.momentum_change))
    for rate in (.1,-.1):
        current=s;delivered=0.
        for event in range(1,11):
            result=heat_rate_exchange(replace(current,step=3*event),rate,.01,every=3);current=result.state;delivered+=result.actual_energy
        expected=1.+rate*.3;actual=heat_exchange(current,0.);error=abs(actual.thermal_before-expected)
        bound=4*10*sum(s.masses)*1.1*ulp(4.)
        if error>bound or abs(delivered-rate*.3)>bound:raise AssertionError('closed ten-event energy ramp')
        records.append(dict(case='closed-energy-ramp',rate=rate,events=10,time=.3,thermal_energy=actual.thermal_before,max_absolute_error=error,delivered_error=abs(delivered-rate*.3),velocity_rounding_bound=bound))
    cooled=heat_exchange(s,-1.)
    if cooled.thermal_after!=0. or cooled.factor!=0. or cooled.state.velocities!=((2.,1.,0.),)*2:raise AssertionError('closed complete cooling with retained COM')
    records.append(dict(case='closed-complete-cooling',factor=0.,thermal_after=0.,retained_center=(2.,1.,0.)));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities);result=heat_exchange(current,.0001,ids=(0,2));return result.state.velocities,result.factor,result.actual_energy,result.thermal_before,result.thermal_after,result.momentum_change
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('heat impulse observations after exact trajectory restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,geometry,dimension):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,)*3,(s.cell.tilts[0],0.,0.)))
        return shaped(s,shape)
    for shape,geometry,group,region_kind,dimension,every,fraction in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half'),('none','block','sphere','moving'),(2,3),(1,3),(0.,.25,-.5)):
        s=state(shape,geometry,dimension);ids=None if group=='all' else s.ids[::2];region=region_for(region_kind,dimension);records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{region_kind}-{dimension}-{every}-{fraction}',s,ids=ids,region=region,dimension=dimension,every=every,fraction=fraction))
    for shape,every,fraction in product(('point','sphere','body','mixed'),(1,3),(0.,.25,-.5)):
        s=state(shape,'orthogonal',3);records.append(compare(args,f'equal-rate-{shape}-{every}-{fraction}',s,every=every,fraction=fraction,equal=True))
    for shape,geometry,group,region_kind,dimension,every,rate in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),('none','block','moving'),(2,3),(1,3),(.01,-.01)):
        s=state(shape,geometry,dimension);ids=None if group=='all' else s.ids[::2];region=region_for(region_kind,dimension);records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{region_kind}-{dimension}-{every}-{rate}',s,ids=ids,region=region,dimension=dimension,every=every,rate=rate,dynamic=True,equal=region_kind=='moving'))
    records.append(compare(args,'tiny-unresolved-heat',base,rate=1e-97))
    origin=float(2**30);s=State((0,1),(1.,3.),((1.,1.,1.),(2.,1.,1.)),((origin-1.,0.,0.),(origin+1.,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-boosted-thermal-subtraction',s,fraction=1.,audit='laboratory-KE-cancellation'))
    s=replace(s,masses=(1.,)*2,velocities=((1e-150,0.,0.),(-1e-150,0.,0.)));audits.append(compare(args,'audit-thermal-ratio',s,rate=1e303,audit='energy-ratio-overflow'))
    s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),(-.1,0.,0.)));audits.append(compare(args,'audit-total-mass',s,fraction=.25,dt=1.,audit='mass-sum-overflow'))
    s=replace(s,masses=(1e-200,)*2,velocities=((1e200,0.,0.),(-1e200,0.,0.)));audits.append(compare(args,'audit-weighted-kinetic-energy',s,fraction=.25,audit='raw-square-overflow'))
    s=replace(s,masses=(1.,)*2,velocities=((1.,0.,0.),(-1.,0.,0.)));audits.append(compare(args,'audit-rate-product',s,rate=1e308,dt=1e-300,every=3,audit='rate-product-overflow'));zero=replace(s,velocities=((0.,)*3,)*2);audits.append(compare(args,'audit-zero-heat-zero-motion',zero,rate=0.,audit='zero-over-zero'))
    from matterweave import OpenRegion
    opened=OpenRegion(BlockRegion((-1.,3.3,-1.,4.,-1.,4.)),(1,));audits.append(compare(args,'audit-open-region',base,region=opened,audit='open-membership'));audits.append(rejected(args,'audit-empty-group',s,ids=()));audits.append(rejected(args,'audit-empty-region',s,region=SphereRegion((100.,100.,100.),1.)));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
