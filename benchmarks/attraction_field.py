"""Constant-magnitude attraction: source forces, periodic images and energy work."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,AttractionField,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_attraction_field import literal,fixture


def prepare(root,s,p,dimension):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if p.particles is None else p.particles;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    target=' '.join('NULL' if v is None else format(v,'.17g') for v in p.point);commands += [f'fix attraction selected drag {target} {p.magnitude:.17g} {p.dead_zone:.17g}','thermo_style custom step '+' '.join(f'f_attraction[{i}]' for i in range(1,4)),'thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,p,*,dynamic=False,dimension=3,audit=None):
    root=args.out/name;s,commands=prepare(root,s,p,dimension)
    if dynamic:commands += ['fix integrate all nve']
    commands += ['timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g',f'run {8 if dynamic else 1}'];rows=run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids))
    if dynamic:
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.001,steps=8,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:snapshots=[s,s]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source attraction frame count')
    native=[evaluate(current,(p,),virial=True) for current in snapshots];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        expected=np.array((*p.total_force(current),*np.array(current.positions).ravel(),*np.array(result.forces).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        actual=native[-1];observed=source[-1][:,4:7]
        if not np.isfinite(actual.energy) or not np.all(np.isfinite(actual.forces)) or (np.all(np.isfinite(observed)) and np.allclose(observed,actual.forces,rtol=1e-10,atol=0.)):raise AssertionError(('attraction audit must distinguish source',audit,rows,actual))
        if audit=='projected-tilt' and (observed[0][0]==0. or actual.forces[0][0]!=0.):raise AssertionError('source minimum image restores an excluded axis')
    elif not np.isfinite(error) or error>6e-12:raise AssertionError((name,error,rows,native))
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if np.isfinite(value) else str(value)
    (root/'model.json').write_text(json.dumps(potential_spec(p),indent=2)+'\n');(root/'native.json').write_text(json.dumps([asdict(value) for value in native],indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(total_force=safe(rows),owners=safe([v.tolist() for v in source]),energy_output='not supplied by source fix'),indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def rejected(args,name,s,p,*,negative=False):
    root=args.out/name;s,commands=prepare(root,s,p,3)
    if negative:commands=[command.replace(' 1 0',' 1 -1') if command.startswith('fix attraction ') else command for command in commands]
    commands += ['dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if negative:
        if completed.returncode or np.all(np.isfinite(dump_rows(root/'owners.dump',len(s.ids))[0][:,4:7])):raise AssertionError('source negative dead zone at coincidence must produce nonfinite force')
        try:AttractionField(1.,dead_zone=-1.)
        except ValueError:pass
        else:raise AssertionError('native rejects negative dead zone')
        result=dict(case=name,audit='negative-dead-zone',source_rejected=False,native_rejected=True)
    else:
        if not completed.returncode or 'moved too far apart' not in completed.stdout:raise AssertionError('source maximum image count rejection')
        actual=evaluate(s,(p,));(root/'native.json').write_text(json.dumps(asdict(actual),indent=2)+'\n');result=dict(case=name,audit='maximum-image-count',source_rejected=True,native_force=actual.forces)
    return result


def independent():
    rng=Random(76);records=[]
    for i in range(42):
        s=fixture();s=replace(s,positions=tuple(tuple(rng.uniform(-12.,12.) for k in range(3)) for _ in s.ids));mask=('xyz','xy','xz','yz','x','y','z')[i%7];point=tuple(value if axis in mask else None for axis,value in zip('xyz',(.1,.2,.3)));p=AttractionField((0.,.4,-.4)[i%3],point,(0.,.8,5.)[i%3],images='none' if i%2 else 'nearest');actual=evaluate(s,(p,));energy,forces=literal(s,p);error=max(abs(actual.energy-energy),max(abs(a-b) for row,target in zip(actual.forces,forces) for a,b in zip(row,target)))
        if error>4e-15:raise AssertionError(('100-digit attraction',i,error))
        records.append(dict(case='100-digit-random',index=i,images=p.images,max_absolute_error=error))
    # Outside the dead zone, collinear motion is uniformly accelerated.
    s=State((0,1),(2.,3.),((2.,0.,0.),(3.,0.,0.)),((.1,0.,0.),)*2,Cell((8.,)*3));p=AttractionField(.4,dead_zone=.8,images='none')
    for dt in (.01,.005,.0025):
        frame=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),dt=dt,steps=round(.08/dt)))[-1];expected=tuple(x[0]+.1*.08-.5*.4/m*.08**2 for x,m in zip(s.positions,s.masses));error=max(abs(row[0]-value) for row,value in zip(frame.positions,expected))
        if error>8e-15:raise AssertionError('closed uniformly accelerated attraction')
        records.append(dict(case='closed-constant-acceleration',dt=dt,time=.08,max_absolute_error=error))
    from matterweave.minimization import minimize,MinimizationSettings
    s=fixture();p=AttractionField(.4,(.1,.2,.3),.8,images='none');result=minimize(s,(p,),MinimizationSettings(ftol=1e-11,maxiter=400))
    if not result.converged or result.evaluation.energy!=0.:raise AssertionError('known dead-zone minimum')
    records.append(dict(case='closed-dead-zone-minimum',energy=result.evaluation.energy,force_norm=result.force_norm,iterations=result.iterations));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();p=AttractionField(.1,(.1,.2,.3),.8,virial_mode='position');records=[]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),p),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,frames[4:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                    if getattr(a,field) is not None and not np.array_equal(getattr(a,field),getattr(b,field)):raise AssertionError('attraction exact trajectory restart')
                if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.potentials[1]!=p:raise AssertionError('attraction settings and thermodynamics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(dict(steps=[f.step for f in frames],energies=[f.potential_energy for f in frames],model=potential_spec(p)),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[];masks=('xyz','xy','xz','yz','x','y','z')
    def state(geometry):
        s=replace(base,cell=Cell(base.cell.lengths,(0.,)*3 if 'orth' in geometry else base.cell.tilts,periodic=(False,)*3 if geometry.startswith('open') else (True,)*3))
        if geometry=='unwrapped-orth':s=replace(s,positions=tuple(tuple(v+d for v,d in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        return s
    def model(s,mask,magnitude,dead,group,images='nearest'):
        point=tuple(v if axis in mask else None for axis,v in zip('xyz',(.1,.2,.3)));particles=None if group=='all' else s.ids[::2] if group=='half' else ();return AttractionField(magnitude,point,dead,particles,images)
    for shape,geometry,group,mask,magnitude,dead in product(('point','sphere','body','mixed'),('open-orth','open-skew','periodic-orth','unwrapped-orth'),('all','half','empty'),masks,(.4,-.4),(.8,5.)):
        s=shaped(state(geometry),shape);records.append(compare(args,f'{shape}-{geometry}-{group}-{mask}-{magnitude}-{dead}',s,model(s,mask,magnitude,dead,group)))
    for shape,group,magnitude,dead in product(('point','sphere','body','mixed'),('all','half','empty'),(.4,-.4),(.8,5.)):
        s=shaped(state('periodic-skew'),shape);records.append(compare(args,f'{shape}-periodic-skew-{group}-{magnitude}-{dead}',s,model(s,'xyz',magnitude,dead,group)))
    for shape,geometry,group,mask in product(('point','sphere','body','mixed'),('open-orth','periodic-orth'),('all','half','empty'),masks):
        s=shaped(state(geometry),shape);records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{mask}',s,model(s,mask,.4,.8,group),dynamic=True))
    for shape,group in product(('point','sphere','body','mixed'),('all','half','empty')):
        s=shaped(state('periodic-skew'),shape);records.append(compare(args,f'trajectory-{shape}-skew-{group}',s,model(s,'xyz',.4,.8,group),dynamic=True))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.)))
    for shape,group,mask,magnitude,dead in product(('point','sphere','body','mixed'),('all','half','empty'),('xy','x','y'),(.4,-.4),(.8,5.)):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{group}-{mask}-{magnitude}-{dead}',s,model(s,mask,magnitude,dead,group),dimension=2))
    for shape,group in product(('point','sphere','body','mixed'),('all','half','empty')):
        s=shaped(state('periodic-orth'),shape);records.append(compare(args,f'zero-{shape}-{group}',s,model(s,'xyz',0.,.8,group)))
    for length,magnitude in ((1e-200,1.),(1e200,1e-200),(1e-160,1e200)):
        s=State((0,),(1.,),((length,0.,0.),),((0.,)*3,),Cell((4e200,8.,8.) if length>1e100 else (8.,)*3,periodic=(False,)*3));audits.append(compare(args,'audit-range-'+str(length),s,AttractionField(magnitude),audit='norm-or-prefactor-range'))
    s=State((0,),(1.,),((.1,3.9,2.),),((0.,)*3,),Cell((8.,)*3,(4.,0.,0.)));audits.append(compare(args,'audit-skew-closest',s,AttractionField(1.,(4.,0.,2.)),audit='closest-image'))
    s=replace(s,positions=((1.,7.9,2.),));audits.append(compare(args,'audit-projected-tilt',s,AttractionField(1.,(None,0.,None),images='none'),audit='projected-tilt'))
    try:evaluate(s,(AttractionField(1.,(None,0.,None)),))
    except ValueError:pass
    else:raise AssertionError('native tilted projected nearest-image scope must be explicit')
    s=State((0,),(1.,),((4.,0.,0.),),((0.,)*3,),Cell((8.,)*3));audits.append(compare(args,'audit-half-box-tie',s,AttractionField(1.,(-8.,0.,0.)),audit='half-box-tie'))
    s=replace(s,positions=((1.,0.,0.),));audits.append(rejected(args,'audit-maximum-image-count',s,AttractionField(1.,(200.,0.,0.))))
    s=replace(s,positions=((0.,)*3,));audits.append(rejected(args,'audit-negative-dead-zone',s,AttractionField(1.),negative=True));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
