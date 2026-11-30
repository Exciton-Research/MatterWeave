#!/usr/bin/env python3
"""Variable-radius region walls: source paths, independent work and restarts."""

import argparse
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (BreathingRegion,SphereRegion,CylinderRegion,MovingRegion,PlaneRegion,
    IntersectionRegion,MDRContact,RegionWall,PlanarWall,State,Cell,NoseHoover,Langevin,evaluate)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mdr import compare,continuation
from benchmarks.mdr_regions import cases as primitive_cases
from benchmarks.region_walls import source_region
from benchmarks.native_physics import reference


def cases():
    for name,region,point,normal in primitive_cases():
        if type(region) is not PlaneRegion:yield name,region,point,normal
    for axis in 'xyz':
        k='xyz'.index(axis);j=(k+1)%3;point=[4.]*3;point[k]=3.501;point[j]=5.499
        yield 'capped-'+axis,CylinderRegion(axis=axis,center=(4.,)*3,radius=2.,lower=3.,upper=6.),tuple(point),tuple(1. if n==k else -1. if n==j else 0. for n in range(3))


def particle(point,normal):
    return State((0,),(1.,),(point,),(tuple(.02*(k+1)-.4*n for k,n in enumerate(normal)),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))


def model(region,**options):
    return MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((region,None),),wall_dt=.0002,**options)


def independent():
    records=[]
    for name,base,point,normal in cases():
        for step in (1,7,31):
            region=BreathingRegion(base,'2-.000002*s');p=model(region);s=particle(point,normal);s=replace(s,step=step);rows=p._region_geometry(s,region)
            if not rows:
                # Place inside an active overlap while preserving exact axes.
                coordinate=next(k for k,n in enumerate(normal) if n);point=tuple(x-.02*n for x,n in zip(point,normal));s=replace(s,positions=(point,));rows=p._region_geometry(s,region)
            row=rows[0];signed=-1 if base.side=='in' else 1;rate=(Fraction(region.sample(step)[0])-Fraction(region.sample(step-1)[0]))/Fraction(.0002);expected=tuple(float(Fraction(v)-signed*rate*Fraction(n)) for v,n in zip(s.velocities[0],row[3]));error=max(abs(a-b) for a,b in zip(row[7],expected))
            if error:raise AssertionError(('independent rational radius velocity',name,step,error))
            records.append(dict(case=name+'-raw-radius-rate',step=step,absolute_error=error))
    # Integrate distributed springs rather than the native closed force law.
    # Every snapshot passes through the changing-radius implementation.
    for (name,base,point,normal),step,overlap in product(tuple(cases()),(7,31),(.001,.02,.12)):
        region=BreathingRegion(base,'2-.000002*s');coordinate=0 if type(base) is SphereRegion else ('xyz'.index(base.axis)+1)%3;sign=-1. if base.side=='in' else 1.;point=list(base.center);point[coordinate]+=region.sample(step)[0]+sign*(.5-overlap);s=replace(particle(tuple(point),(0.,)*3),velocities=((0.,)*3,),angular_velocities=((0.,)*3,),step=step);p=MDRContact(young=1000.,yield_stress=1e8,region_walls=((region,None),),wall_dt=.0002);actual=evaluate(s,[p]);a=sqrt((overlap/2)*(1-overlap/2));n=16384;values=[]
        for i in range(n+1):
            x=a*i/n;height=2*x*x/(.5+sqrt(.25-x*x));values.append(overlap-height)
        force=2*p.modulus*a/(3*n)*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]));force*=1+exp(10.7*overlap/.5-10.);expected=tuple(sign*force if k==coordinate else 0. for k in range(3));error=max(abs(v-w) for v,w in zip(actual.forces[0],expected))
        if error>2e-8:raise AssertionError(('independent changing-radius foundation',name,step,overlap,error))
        records.append(dict(case=name+'-independent-elastic-foundation',step=step,overlap=overlap,absolute_error=error))
    return records


def conservative(args):
    records=[]
    for (name,base,point,normal),method in product(tuple(cases()),('harmonic','lj93','morse')):
        region=BreathingRegion(base,'2-.000002*s');law=PlanarWall(method=method,epsilon=.1,sigma=.4,alpha=1.3,length=.9,cutoff=1.4);p=RegionWall(region,law);s=particle(point,normal);s=State(s.ids,s.masses,s.positions,s.velocities,s.cell);label='conservative-'+name+'-'+method;root=args.out/label;root.mkdir(parents=True,exist_ok=True);params='.1 1.3 .9 1.4' if method=='morse' else '.1 .4 1.4';commands=['pair_style zero 1.4','pair_coeff * *',source_region(region),'fix walls all wall/region container '+method+' '+params,'fix_modify walls energy yes virial yes'];thermo,atoms=reference(root,args.lmp,s,{},commands,.0002,40,independent_thermo=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=40,pressure=True));errors=np.zeros(5)
        for f,t,a in zip(frames,thermo,atoms):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
        if max(errors)>1e-8:raise AssertionError((label,errors))
        continuation(args.out/(label+'.npz'),frames);row=dict(case=label,frames=len(frames),max_errors=dict(zip(('position','velocity','force','energy','pressure'),map(float,errors))),exact_restart=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def continuations(args):
    records=[]
    for name,base,point,normal in cases():
        region=IntersectionRegion((BreathingRegion(base,'2-.000002*s'),PlaneRegion((0.,1.,0.),(0.,1.,0.))));p=model(region);s=particle(point,normal)
        for bath,options in (('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93,omega=True)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=60,pressure=True,**options));continuation(args.out/(name+'-'+bath+'.npz'),frames,mid=40);records.append(dict(case=name+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    region=MovingRegion(BreathingRegion(SphereRegion((4.,)*3,2.),'R-a*s',parameters=(('R',2.),('a',.000002))),displacement=('.000001*s',0.,0.),origin=(4.,)*3,angle='.00002*s');p=model(region);s=particle((5.499,4.,4.),(-1.,0.,0.));path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,periodic=s.cell.periodic,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[potential_spec(p)],dt=.0002,stages=[dict(name='radius',steps=60),dict(name='bath',steps=20,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[40]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[40:]):raise AssertionError('radius protocol frame count')
    for a,b in zip(after,frames[40:]):
        for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor:raise AssertionError('radius protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def rotation_audit(args):
    base=CylinderRegion(axis='x',center=(4.,)*3,radius=2.);region=MovingRegion(BreathingRegion(base,'2-.000002*s'),displacement=('.000001*s','-.000002*s',0.),origin=(4.,)*3,axis=(0.,0.,1.),angle='.00002*s');row=compare(args,'audit-source-rotated-cylinder-shape-velocity',particle((4.,5.499,4.),(0.,-1.,0.)),model(region),steps=100,strict=False,checkpoint=False)
    if row['max_errors']['force']<1e-6:raise AssertionError('rotated cylinder global-axis shape velocity audit')
    return [row]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for (name,base,point,normal),radius,damping,law,gamma in product(tuple(cases()),('linear','oscillating'),(1,2),('linear_history','mindlin'),(0.,.01)):
        region=BreathingRegion(base,'2-.000002*s' if radius=='linear' else '2-.002*(1-cos(.08*s))');p=model(region,damping_type=damping,tangential=law,surface_energy=gamma);records.append(compare(args,f'{name}-{radius}-{damping}-{law}-{gamma}',particle(point,normal),p,steps=100))
    for (name,base,point,normal),motion in product(tuple(cases()),('translate','rotate')):
        axis=tuple(1. if k=='xyz'.index(base.axis) else 0. for k in range(3)) if type(base) is CylinderRegion else (0.,0.,1.);region=MovingRegion(BreathingRegion(base,'2-.000002*s'),displacement=('.000001*s','-.000002*s',0.),origin=(4.,)*3,axis=axis,angle='.00002*s' if motion=='rotate' else 0.);records.append(compare(args,name+'-'+motion,particle(point,normal),model(region),steps=100))
    checks=independent();point_records=conservative(args);audits=rotation_audit(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_shape_contact_initialization='zero-angle rotation supplies source shape contact coordinates',source_controls=records,conservative_source_controls=point_records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records)+len(point_records),matched_frames=sum(r['frames'] for r in records+point_records),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(point_records)+len(restarts))),flush=True)


if __name__=='__main__':main()
