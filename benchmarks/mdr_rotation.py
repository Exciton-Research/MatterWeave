"""Rigid MDR wall rotation, source unit-axis controls and raw-angle audits."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

import numpy as np

from matterweave import (MDRContact,MovingRegion,SphereRegion,PlaneRegion,CylinderRegion,BlockRegion,
    State,Cell,evaluate,NoseHoover,AxisNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mdr import compare,continuation
from benchmarks.mdr_regions import cases as single_cases
from benchmarks.mdr_facets import cases as multiple_cases,separate_facets
from benchmarks.sphere_contacts import reference
from benchmarks.chunk_springs import dump_rows


def geometries():
    for name,region,point,normal in single_cases():yield name,region,point,normal
    for name,region,point in multiple_cases():yield 'enclosure-'+name,region,point,None


def unit_axis_facets(model):
    source=separate_facets(model)
    return replace(source,region_walls=tuple((replace(region,axis=region._unit) if type(region) is MovingRegion else region,gamma) for region,gamma in source.region_walls))


def independent():
    records=[];dt=.001;step=7;rate=.00003
    for axis,radius,coordinate in product(((1.,0.,0.),(0.,1.,0.),(1.,2.,3.)),(1.,2.,5.),range(3)):
        point=tuple(radius-.49 if k==coordinate else 0. for k in range(3));region=MovingRegion(SphereRegion((0.,)*3,radius),axis=axis,angle='.00003*s');p=MDRContact(region_walls=((region,None),),wall_dt=dt);s=State((0,),(1.,),(point,),((0.,)*3,),radii=(.5,),step=step);row=p._region_geometry(s,region)[0]
        with localcontext() as context:
            context.prec=100;D=Decimal;length=sum(D(v)**2 for v in axis).sqrt();omega=tuple((D(rate*step)-D(rate*(step-1)))/D(dt)*D(v)/length for v in axis);arm=tuple(D(radius) if k==coordinate else D(0) for k in range(3));expected=tuple(-v for v in (omega[1]*arm[2]-omega[2]*arm[1],omega[2]*arm[0]-omega[0]*arm[2],omega[0]*arm[1]-omega[1]*arm[0]));error=max(abs(v-float(w)) for v,w in zip(row[7],expected))
        if error>1e-14:raise AssertionError('100-digit sphere contact-point rigid velocity')
        records.append(dict(case='100-digit-surface-velocity',axis=axis,radius=radius,coordinate=coordinate,absolute_error=error))
    return records


def audits(args):
    root=args.out/'audit-raw-axis';root.mkdir(parents=True,exist_ok=True);region=MovingRegion(PlaneRegion((0.,0.,3.)),origin=(4.,)*3,axis=(1.,2.,3.),angle='.00004*s');p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((region,None),),wall_dt=.0002);s=State((0,),(1.,),((4.,4.,3.501),),((.3,.2,-.4),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));_,source=reference(root,args.lmp,s,p,.0002,80);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=80,pressure=True));raw_error=max(float(np.max(abs(f.forces-a[:,7:10]))) for f,a in zip(frames,source));unit=root/'unit-axis';unit.mkdir(exist_ok=True);_,source_unit=reference(unit,args.lmp,s,unit_axis_facets(p),.0002,80);unit_error=max(float(np.max(abs(f.forces-a[:,7:10]))) for f,a in zip(frames,source_unit));record=dict(case=root.name,axis=region.axis,axis_length=sqrt(14.),max_raw_axis_force_difference=raw_error,max_unit_axis_force_difference=unit_error)
    if raw_error<.1 or unit_error>1e-8:raise AssertionError('source raw versus unit rotation-axis audit')
    (root/'comparison.json').write_text(json.dumps(record,indent=2)+'\n');records=[record]
    root=args.out/'audit-angle-difference-overflow';root.mkdir(parents=True,exist_ok=True);region=MovingRegion(SphereRegion((0.,2.,2.),2.),origin=(0.,2.,2.),angle='1e308*cos(pi*s)');p=MDRContact(young=1000.,yield_stress=1e8,normal_damping=.3,region_walls=((region,None),),wall_dt=1e308);s=State((0,),(1.,),((1.51,2.,2.),),((0.,)*3,),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,));reference(root,args.lmp,s,p,1e308,0);path=root/'in.run';path.write_text(path.read_text()+'undump frames\nreset_timestep 1\nrun 0\nwrite_dump all custom final.dump id xu yu zu vx vy vz fx fy fz modify sort id format float %.17g\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr);source=dump_rows(root/'final.dump',1) if (root/'final.dump').exists() else [];forces=source[-1][0,7:10] if source else None;screen=completed.stdout+completed.stderr
    if completed.returncode and not any(word in screen.lower() for word in ('nan','infinite','non-numeric','nonfinite','non-finite')):raise RuntimeError(('angle audit setup failure',screen[-1000:]))
    initial=evaluate(s,[p]);state=replace(s,contact_history=initial.contact_history,radii=initial.updated_radii,step=1);native=evaluate(state,[p]);relative=p._region_geometry(state,region)[0][7]
    if not np.isfinite(native.forces).all() or (completed.returncode==0 and (forces is None or np.isfinite(forces).all())):raise AssertionError('raw angle-difference overflow snapshot audit')
    record=dict(case=root.name,source_returncode=completed.returncode,source_forces=None if forces is None else [float(v) if np.isfinite(v) else str(v) for v in forces],source_error=next((line for line in screen.splitlines() if line.startswith('ERROR:')),None),native_forces=native.forces,native_relative_velocity=relative,snapshot_only=True);(root/'native.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record);return records


def continuations(args):
    records=[];dt=.0002
    for name,base,point,normal in list(geometries())[:4]+list(geometries())[-5:]:
        region=MovingRegion(base,origin=(4.,)*3,axis=(1.,2.,3.),angle='.00002*s',displacement=('.000001*s',0.,0.));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),),wall_dt=dt);s=State((0,),(1.,),(point,),((.3,.2,-.4),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))
        for bath,options in (('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93,omega=True)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=dt,steps=30,pressure=True,**options));continuation(args.out/(name+'-'+bath+'.npz'),frames);records.append(dict(case=name+'-'+bath,frames=len(frames),exact_restart=True))
    for name,base,point,periodic,axes in (('periodic-plane',PlaneRegion(),(4.,4.,.501),(True,True,False),('x','y')),('periodic-cylinder',CylinderRegion(center=(4.,)*3,radius=2.),(5.499,4.,4.),(False,False,True),('z',))):
        region=MovingRegion(base,origin=(4.,)*3,axis=(0.,0.,1.),angle='.00002*s');p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),),wall_dt=dt);s=State((0,),(1.,),(point,),((.01,.02,-.02),),Cell((12.,)*3,periodic=periodic),radii=(.5,),angular_velocities=((.1,.2,.3),));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=dt,steps=8,pressure=True,npt=AxisNPT(.1,.001,.3,1.,axes=axes)));continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    region=MovingRegion(BlockRegion((3.499,4.501)*3),origin=(4.,)*3,axis=(1.,2.,3.),angle='.00002*s');p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),),wall_dt=dt);path=args.out/'deleted-source.json';path.write_text(json.dumps(dict(version=1,positions=((4.,)*3,),velocities=((.3,.2,-.4),),masses=(1.,),box=(8.,)*3,periodic=(False,)*3,radii=(.5,),angular_velocities=((.1,.2,.3),),potentials=[potential_spec(p)],dt=dt,stages=[dict(name='motion',steps=24),dict(name='bath',steps=16,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[20]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[20:]):raise AssertionError('rotating MDR protocol count')
    for a,b in zip(after,frames[20:]):
        for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.contact_history!=b.contact_history or a.pressure_tensor!=b.pressure_tensor:raise AssertionError('rotating MDR protocol memory')
    records.append(dict(case='deleted-source-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--tight-lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];tight_records=[];arithmetic=[];dt=.0002
    for (name,base,point,normal),mode,damping,law,gamma in product(tuple(geometries()),('steady','shake','combined'),(1,2),('linear_history','mindlin'),(0.,.01)):
        angle='.00004*s' if mode=='steady' else '.002*sin(.08*s)' if mode=='shake' else '.00003*s+.001*(1-cos(.08*s))';region=MovingRegion(base,origin=(4.,)*3,axis=(1.,2.,3.),angle=angle,displacement=('.000001*s','-.000001*s','.000001*s') if mode=='combined' else (0.,)*3);velocity=tuple(.02*(k+1)-.4*n for k,n in enumerate(normal)) if normal is not None else (.3,.2,-.4);s=State((0,),(1.,),(point,),(velocity,),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,damping_type=damping,tangential=law,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((region,gamma),),wall_dt=dt);label=f'{name}-{mode}-{damping}-{law}-{gamma}';source=unit_axis_facets(p)
        if gamma:
            arithmetic.append(compare(args,label,s,p,steps=80,dt=dt,source_model=source,strict=False,checkpoint=False));tight_records.append(compare(SimpleNamespace(out=args.out,lmp=args.tight_lmp),label+'-tight-root',s,p,steps=80,dt=dt,source_model=source))
        else:records.append(compare(args,label,s,p,steps=80,dt=dt,source_model=source))
    for name,base,point,normal in geometries():
        region=MovingRegion(base,origin=(4.,)*3,axis=(1.,2.,3.),angle='.2+.00004*s');rotation,translation,_,_=region.pose(0);world=tuple(4.+sum(a*(x-4.) for a,x in zip(row,point))+d for row,d in zip(rotation,translation));s=State((0,),(1.,),(world,),((.3,.2,-.4),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),));p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((region,None),),wall_dt=dt);records.append(compare(args,name+'-initial-angle',s,p,steps=80,dt=dt,source_model=unit_axis_facets(p)))
    for geometry,tilts in (('orthogonal',(0.,)*3),('skew',(.5,0.,0.))):
        region=MovingRegion(PlaneRegion(),axis=(0.,0.,1.),angle='.00004*s');p=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),region_walls=((region,None),),wall_dt=dt);s=State((0,),(1.,),((7.999+tilts[0]/8,1.,.501),),((.3,.2,-.4),),Cell((8.,)*3,tilts,periodic=(True,True,False)),radii=(.5,),angular_velocities=((.1,.2,.3),));records.append(compare(args,'periodic-winding-'+geometry,s,p,steps=80,dt=dt,source_model=unit_axis_facets(p)))
    for record in arithmetic:
        if max(record['max_errors'].values())>1e-8:raise AssertionError(('unchanged-source adhesive rotation',record['case']))
        record.pop('source_comparison',None);record['restart_counterpart']=record['case']+'-tight-root'
    records.extend(arithmetic)
    checks=independent();source_audits=audits(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_axis_inputs='unit vectors',source_controls=records,tightened_source_controls=tight_records,source_audits=source_audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),tightened_source_controls=len(tight_records),tightened_source_frames=sum(r['frames'] for r in tight_records),source_audits=len(source_audits),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()
