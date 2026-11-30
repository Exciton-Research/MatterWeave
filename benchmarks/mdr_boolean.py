#!/usr/bin/env python3
"""Complete Boolean MDR boundaries against source and independent foundations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (MDRContact,UnionRegion,IntersectionRegion,SphereRegion,PlaneRegion,
    BlockRegion,CylinderRegion,MovingRegion,State,Cell,evaluate,NoseHoover,Langevin)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mdr import compare,continuation


def cases():
    a=SphereRegion((4.,4.,4.),2.);b=SphereRegion((5.,4.,4.),2.)
    planes=(PlaneRegion((3.499,0.,0.),(1.,0.,0.)),PlaneRegion((0.,3.499,0.),(0.,1.,0.)))
    yield 'intersect-planes',IntersectionRegion(planes),(4.,4.,4.),(-.3,-.2,.1)
    for name,point,velocity in (('left',(2.501,4.,4.),(-.4,.1,.02)),('right',(6.499,4.,4.),(.4,.1,.02)),('upper',(4.,5.499,4.),(.1,.4,.02))):
        yield 'union-spheres-'+name,UnionRegion((a,b)),point,velocity
    yield 'intersect-spheres',IntersectionRegion((a,b)),(4.5,4.+sqrt(1.499**2-.5**2),4.),(.02,.4,.1)
    yield 'difference',IntersectionRegion((BlockRegion((1.,10.)*3),replace(a,side='out'))),(6.501,4.,4.),(-.4,.1,.02)
    yield 'nested-union',UnionRegion((IntersectionRegion((a,PlaneRegion((3.,0.,0.),(1.,0.,0.)))),SphereRegion((7.,4.,4.),2.))),(4.,5.499,4.),(.1,.4,.02)
    yield 'nested-intersect',IntersectionRegion((UnionRegion((a,b)),PlaneRegion((0.,3.,0.),(0.,1.,0.)))),(2.501,4.,4.),(-.4,.1,.02)
    yield 'intersect-block',IntersectionRegion((BlockRegion((3.499,4.501)*3),SphereRegion((4.,)*3,10.))),(4.,)*3,(-.3,-.2,0.)
    yield 'intersect-capped-cylinder',IntersectionRegion((CylinderRegion(center=(4.,)*3,radius=2.,lower=3.,upper=6.),PlaneRegion((2.,0.,0.),(1.,0.,0.)))),(5.499,4.,3.501),(.3,.1,-.2)


def moved(region,mode):
    if mode=='fixed':return region
    if type(region) in (UnionRegion,IntersectionRegion):return replace(region,regions=tuple(moved(child,mode) for child in region.regions))
    # Translation is independent for every leaf. Rotating controls use the
    # two-plane intersection, where both source child contacts are exposed.
    sign=1. if type(region) is PlaneRegion and region.normal[0] else -1.
    return MovingRegion(region,displacement=(format(sign*.000001,'.17g')+'*s','-.000002*s',0.),origin=(4.,)*3,axis=(1.,2.,3.),angle='.00002*s' if mode=='rotate' else 0.)


def unit_axes(region):
    if type(region) in (UnionRegion,IntersectionRegion):return replace(region,regions=tuple(map(unit_axes,region.regions)))
    return replace(region,axis=region._unit) if type(region) is MovingRegion else region


def particle(point,velocity):
    return State((0,),(1.,),(point,),(velocity,),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))


def model(region,**options):
    return MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((region,None),),wall_dt=.0002,**options)


def independent():
    records=[]
    # Integrate distributed elastic springs, independently of MDR's closed
    # force formula and Boolean event implementation. The first region has
    # two perpendicular exposed flats; the second has one exposed sphere.
    for overlap in (.001,.02,.12):
        d=.5-overlap;n=16384;a=sqrt((overlap/2)*(1-overlap/2));values=[]
        for i in range(n+1):
            x=a*i/n;height=2*x*x/(.5+sqrt(.25-x*x));values.append(overlap-height)
        p=MDRContact(young=1000.,yield_stress=1e8);force=2*p.modulus*a/(3*n)*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]));force*=1+exp(10.7*overlap/.5-10.)
        planes=IntersectionRegion((PlaneRegion(normal=(1.,0.,0.)),PlaneRegion(normal=(0.,1.,0.))))
        union=UnionRegion((SphereRegion((4.,)*3,2.),SphereRegion((5.,4.,4.),2.)))
        for name,region,point,expected in (('two-flat-foundations',planes,(d,d,4.),(force,force,0.)),('exposed-sphere-foundation',union,(2.+d,4.,4.),(force,0.,0.))):
            actual=evaluate(particle(point,(0.,)*3),[replace(p,region_walls=((region,None),))]);error=max(abs(x-y) for x,y in zip(actual.forces[0],expected))
            if error>2e-8:raise AssertionError((name,overlap,error))
            records.append(dict(case=name,overlap=overlap,absolute_error=error))
    return records


def continuations(args):
    records=[]
    for name,region,point,velocity in cases():
        region=moved(region,'rotate' if name=='intersect-planes' else 'translate');p=model(region);s=particle(point,velocity)
        for bath,options in (('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93,omega=True)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=60,pressure=True,**options));continuation(args.out/(name+'-'+bath+'.npz'),frames,mid=40);records.append(dict(case=name+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    name,region,point,velocity=next(cases());p=model(moved(region,'rotate'));path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=[point],velocities=[velocity],masses=[1.],box=[12.]*3,periodic=[False]*3,radii=[.5],angular_velocities=[[.1,.2,.3]],potentials=[potential_spec(p)],dt=.0002,stages=[dict(name='contact',steps=60),dict(name='bath',steps=20,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[40]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[40:]):raise AssertionError('Boolean protocol frame count')
    for a,b in zip(after,frames[40:]):
        for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor:raise AssertionError('Boolean protocol memory')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def rotation_audit(args):
    name,region,point,velocity=next(cases());region=moved(region,'rotate');p=model(region);source=replace(p,region_walls=((unit_axes(region),0.),));row=compare(args,'audit-original-rotating-boolean',particle(point,velocity),p,steps=100,source_model=source,strict=False,checkpoint=False,source_geometry='original Boolean operation with unit child axes')
    if row['max_errors']['force']<1e-4:raise AssertionError('source redundant rotating child transform audit')
    return [row]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for (name,region,point,velocity),mode,damping,law,gamma in product(tuple(cases()),('fixed','translate'),(1,2),('linear_history','mindlin'),(0.,.01)):
        region=moved(region,mode);p=model(region,damping_type=damping,tangential=law,surface_energy=gamma);source=replace(p,region_walls=((unit_axes(region),gamma),));records.append(compare(args,f'{name}-{mode}-{damping}-{law}-{gamma}',particle(point,velocity),p,steps=100,source_model=source,source_geometry='original Boolean operation with unit child axes'))
    name,region,point,velocity=next(cases())
    for damping,law,gamma in product((1,2),('linear_history','mindlin'),(0.,.01)):
        shape=moved(region,'rotate');p=model(shape,damping_type=damping,tangential=law,surface_energy=gamma);source=replace(p,region_walls=tuple((unit_axes(child),gamma) for child in shape.regions));records.append(compare(args,f'{name}-rotate-{damping}-{law}-{gamma}',particle(point,velocity),p,steps=100,source_model=source,source_geometry='equivalent separate exposed rotating planes with unit axes'))
    checks=independent();audits=rotation_audit(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()
