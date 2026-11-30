"""Region temperatures, moving selections and source spatial rescaling."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import fsum
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,BlockRegion,SphereRegion,PlaneRegion,CylinderRegion,
    ConeRegion,PrismRegion,EllipsoidRegion,OpenRegion,MovingRegion,UnionRegion,
    IntersectionRegion,region_kinetics,rescale_region_temperature,kinetic_analysis)
from benchmarks.boolean_regions import source_regions
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system


def geometries():
    block=BlockRegion((2.,4.,2.,3.,1.,4.));sphere=SphereRegion((3.,3.,2.),1.5)
    return dict(block=block,sphere=sphere,plane=PlaneRegion((3.,0.,0.),(1.,0.,0.)),cylinder=CylinderRegion(center=(3.,3.,0.),radius=1.,lower=1.,upper=4.),cone=ConeRegion(center=(3.,3.,0.),radii=(1.5,.5),lower=1.,upper=4.),prism=PrismRegion((2.,4.,2.,3.5,1.,4.),(.5,-.25,.125)),ellipsoid=EllipsoidRegion((3.,3.,2.),(1.5,1.,1.)),opened=OpenRegion(block,(1,2)),union=UnionRegion((block,sphere)),intersection=IntersectionRegion((block,sphere)),outside=replace(sphere,side='out'),moving=MovingRegion(block,displacement=('.125*s',0.,0.)),rotating=MovingRegion(block,origin=(3.,3.,2.),angle='.1*s'))


def compare(args,label,s,region,*,ids=None,dimension=3,extra=None,moving=False,rescale=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += source_regions(region,dual=False);commands += ['compute measure selected temp/region container','variable members equal count(selected,container)']
    if extra is not None:commands += [f'compute_modify measure extra/dof {extra}']
    commands += ['thermo_style custom step c_measure '+' '.join(f'c_measure[{k}]' for k in range(1,7))+' v_members','thermo_modify norm no format float %.17g','thermo 1']
    if rescale:commands += ['run 0','velocity selected scale .2 temp measure bias yes','run 0','write_dump all custom velocity.dump id vx vy vz modify sort id format float %.17g']
    else:commands += ['run '+('4' if moving else '1')]
    (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==9 and row[0] in ('0','1','2','3','4'):rows.append(tuple(map(float,row)))
    if len(rows)!=(5 if moving else 2):raise AssertionError('source region frame count')
    native=[];error=0.;states=[]
    for index,row in enumerate(rows):
        current=rescale_region_temperature(s,region,.2,ids=ids,dimension=dimension,extra_dof=extra).state if rescale and index else s;r=region_kinetics(current,region,ids=ids,step=int(row[0]),dimension=dimension,extra_dof=extra);expected=np.array((r.temperature,*r.tensor,len(r.ids)));observed=np.array(row[1:]);native.append(asdict(r));states.append(current)
        if audit=='open-membership':
            all_group=kinetic_analysis(current,ids=ids,dimension=dimension,extra_dof=extra,constraint_dof=0.);prediction=np.array((all_group.temperature,*all_group.tensor,len(all_group.ids)));error=max(error,float(np.max(abs(observed-prediction))))
            if len(r.ids)==len(all_group.ids):raise AssertionError('open-region audit must distinguish the volume from all owners')
        elif audit:
            if np.isfinite(observed[0]) or not np.all(np.isfinite(expected)):raise AssertionError('source region scalar range audit')
            error=max(error,float(np.max(abs(observed[1:]-expected[1:])/np.maximum(1.,abs(expected[1:])))))
        else:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,native))
    record=dict(case=label,frames=len(rows),max_scaled_error=error)
    if rescale:
        lines=(root/'velocity.dump').read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));values=np.array([list(map(float,line.split())) for line in lines[start+1:start+1+len(s.ids)]]);velocity_error=float(np.max(abs(values[:,1:]-states[-1].velocities)))
        if velocity_error>3e-13:raise AssertionError('source spatial velocity rescaling')
        record['max_velocity_error']=velocity_error
    if audit:record['reason']='source openflag makes every point match an open region; native retains its enclosed volume' if audit=='open-membership' else 'source scalar squares velocities before applying small mass; vector remains finite'
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    s=binary_system();records=[]
    for region in (BlockRegion((2.,4.,2.,3.,1.,4.)),SphereRegion((3.,3.,2.),1.5)):
        r=region_kinetics(s,region,extra_dof=0.);chosen=set(r.ids);energy=fsum(.5*m*fsum(v*v for v in row) for pid,m,row in zip(s.ids,s.masses,s.velocities) if pid in chosen);error=abs(r.energy-energy)
        if error>2e-18:raise AssertionError('direct selected kinetic energy')
        scaled=rescale_region_temperature(s,region,.2,extra_dof=0.);target_error=abs(scaled.after.temperature-.2)
        if target_error>6e-17:raise AssertionError('closed region target')
        if any(row!=s.velocities[i] for i,row in enumerate(scaled.state.velocities) if s.ids[i] not in chosen):raise AssertionError('unselected region owners changed')
        records.append(dict(case='closed-selected-energy-and-target',selected=r.ids,energy_error=error,target_error=target_error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);region=MovingRegion(BlockRegion((2.,3.1,0.,8.,0.,8.)),displacement=('.125*s',0.,0.));records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step,radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return dict(kinetics=asdict(region_kinetics(current,region,extra_dof=0.)),rescaling=asdict(rescale_region_temperature(current,region,.2,extra_dof=0.)))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('moving region selection after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];shapes=geometries()
    for shape,group,name,extra in product(('point','sphere','body','mixed'),('all','half','empty'),tuple(name for name in shapes if name!='opened'),(None,0.)):
        s=shaped(base,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{group}-{name}-{extra}',s,shapes[name],ids=ids,extra=extra,moving=name in ('moving','rotating')))
    for shape,group,name in product(('point','sphere','body','mixed'),('all','half'),('block','sphere')):
        s=shaped(base,shape);records.append(compare(args,f'scale-{shape}-{group}-{name}',s,shapes[name],ids=None if group=='all' else s.ids[::2],extra=0.,rescale=True))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)));region=BlockRegion((2.,4.,2.,3.,-.5,.5))
    for shape,group in product(('point','sphere','body','mixed'),('all','half','empty')):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{group}',s,region,dimension=2,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    moved=replace(base,positions=tuple(tuple(a+b for a,b in zip(row,base.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(base.positions)));records.append(compare(args,'unwrapped-primary-selection',moved,shapes['block']))
    audit=replace(base,masses=(1e-200,)*4,velocities=((1e200,0.,0.),)*4);audits=[compare(args,'audit-squared-velocity-overflow',audit,BlockRegion((0.,8.,0.,8.,0.,8.)),audit=True),compare(args,'audit-open-membership',base,shapes['opened'],audit='open-membership')];result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
