"""Group tether/coupling springs: source vectors, conservative work and ranges."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import cos,sin,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,GroupSpring,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_group_spring import literal,fixture


def compare(args,name,s,model,*,dynamic=False,dimension=3,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');chosen=s.ids if model.particles is None else model.particles
    def group(name,ids):return 'group '+name+' id '+' '.join(str(s.ids.index(pid)+1) for pid in ids) if ids else 'group '+name+' empty'
    commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group('selected',chosen)]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if model.second_particles is not None:commands += [group('other',model.second_particles)]
    target=' '.join('NULL' if value is None else format(value,'.17g') for value in model.point);commands += [f'fix restraint selected spring '+('tether ' if model.second_particles is None else 'couple other ')+f'{model.stiffness:.17g} {target} {model.rest_length:.17g}','fix_modify restraint energy yes','thermo_style custom step f_restraint '+' '.join(f'f_restraint[{i}]' for i in range(1,5)),'thermo_modify norm no format float %.17g','thermo 1']
    if dynamic:
        commands += ['fix integrate all nve','timestep .001','dump samples all custom 1 owners.dump id xu yu zu fx fy fz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,6);source=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(model,),dt=.001,steps=8,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu fx fy fz modify sort id format float %.17g'];moves=tuple((.015*(i+1),-.02*(i%2),0. if dimension==2 else .01*(i+1)) if not audit else (0.,)*3 for i in range(len(s.ids)));current=replace(s,positions=tuple(tuple(v+d for v,d in zip(position,move)) for position,move in zip(s.positions,moves)))
        for i,move in enumerate(moves,1):
            if any(move):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete']
        commands += ['run 0','write_dump all custom after.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,6);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));snapshots=[s,current]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source group spring frame count')
    native=[evaluate(current,(model,),virial=True) for current in snapshots];responses=[];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        try:response=model.response(current);responses.append(asdict(response))
        except ValueError as exc:
            if audit!='force-prefactor':raise
            responses.append(dict(unrepresentable_total_force=str(exc)));response=None
        if not audit:
            expected=np.array((result.energy,*response.force,response.radial_force,*np.array(current.positions).ravel(),*np.array(result.forces).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()));error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        actual=native[-1];observed=source[-1][:,4:7];different=not np.all(np.isfinite(observed)) or not np.allclose(observed,actual.forces,rtol=1e-10,atol=0.) or not np.isclose(rows[-1][1],actual.energy,rtol=1e-10,atol=0.)
        if responses[-1].get('radial_force') is not None:different=different or not np.isclose(rows[-1][-1],responses[-1]['radial_force'],rtol=1e-10,atol=0.)
        if not np.isfinite(actual.energy) or not np.all(np.isfinite(actual.forces)) or not different:raise AssertionError(('group spring audit must distinguish source',audit,rows,actual,responses))
    elif not np.isfinite(error) or error>7e-12:raise AssertionError((name,error,rows,native))
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if np.isfinite(value) else str(value)
    (root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(asdict(value),response=response) for value,response in zip(native,responses)],indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(energy_and_force_vector=safe(rows),owners=safe([v.tolist() for v in source])),indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(75);records=[]
    for i in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,10.) for _ in s.ids),positions=tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for _ in s.ids));p=GroupSpring((.4,-.4,0.)[i%3],(.1,None,.3) if i%2 else (.1,.2,.3),.8,s.ids[:3],s.ids[1:] if i%2 else None);actual=evaluate(s,(p,));response=p.response(s);energy,radius,force,radial,forces=literal(s,p);error=max(abs(actual.energy-energy),abs(response.distance-radius),abs(response.radial_force-radial),max(abs(a-b) for a,b in zip(response.force,force)),max(abs(a-b) for row,target in zip(actual.forces,forces) for a,b in zip(row,target)))
        if error>8e-15:raise AssertionError(('100-digit group spring',i,error))
        records.append(dict(case='100-digit-random',index=i,max_absolute_error=error))
    for coupled in (False,True):
        s=State((0,1),(2.,3.),((2.,2.,2.),(3.,2.,2.)),((.1,0.,0.),)*2,Cell((8.,)*3));p=GroupSpring(.4,(0.,0.,0.) if coupled else (2.6,2.,2.),particles=(0,) if coupled else None,second_particles=(1,) if coupled else None);errors=[]
        for dt in (.01,.005,.0025):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),dt=dt,steps=round(.08/dt)));frame=frames[-1]
            if coupled:
                distance=cos(sqrt(.4*(1/2+1/3))*.08);center=2.6+.1*.08;expected=(center-3/5*distance,center+2/5*distance);error=max(abs(row[0]-target) for row,target in zip(frame.positions,expected))
            else:
                center=sum(m*row[0] for m,row in zip(s.masses,frame.positions))/5;omega=sqrt(.4/5);error=abs(center-(2.6+.1*sin(omega*.08)/omega))
            errors.append(error);records.append(dict(case='closed-coupled-oscillator' if coupled else 'closed-tether-oscillator',dt=dt,time=.08,max_absolute_error=error))
        if not all(3.7<a/b<4.3 for a,b in zip(errors,errors[1:])):raise AssertionError(('second-order group spring convergence',coupled,errors))
    from matterweave.minimization import minimize,MinimizationSettings
    s=fixture();p=GroupSpring(.4,rest_length=.6,virial_mode='position');result=minimize(s,(p,),MinimizationSettings(ftol=1e-11,maxiter=400))
    if not result.converged or result.evaluation.energy>1e-20:raise AssertionError('known group-rest-length minimum')
    records.append(dict(case='closed-rest-length-minimum',energy=result.evaluation.energy,distance=p.response(result.state).distance,target=.6,force_norm=result.force_norm,iterations=result.iterations));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    for mode in ('tether','couple'):
        p=GroupSpring(.1,(.1,None,.2),.8,s.ids[:2],s.ids[2:] if mode=='couple' else None,'position')
        for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),p),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+mode+'-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
                for a,b in zip(after,frames[4:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None and not np.array_equal(getattr(a,field),getattr(b,field)):raise AssertionError('group spring exact trajectory restart')
                    if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.potentials[1]!=p:raise AssertionError('group spring settings and thermodynamics after exact restart')
                (args.out/(name+'.json')).write_text(json.dumps(dict(steps=[f.step for f in frames],energies=[f.potential_energy for f in frames],model=potential_spec(p)),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def model(s,mode,stiffness,rest,mask):
    point=tuple(value if axis in mask else None for axis,value in zip('xyz',(.1,-.2,.3)));first=None if mode=='tether' else s.ids[:2] if mode=='couple' else s.ids[:3];second=None if mode=='tether' else s.ids[2:] if mode=='couple' else s.ids[1:];return GroupSpring(stiffness,point,rest,first,second)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[];modes=('tether','couple','overlap');masks=('xyz','xy','xz','yz','x','y','z')
    for shape,geometry,mode,mask,stiffness,rest in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),modes,masks,(.4,-.4),(0.,.8)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'{shape}-{geometry}-{mode}-{mask}-{stiffness}-{rest}',shaped(s,shape),model(s,mode,stiffness,rest,mask)))
    for shape,geometry,mode,mask in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),modes,masks):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'trajectory-{shape}-{geometry}-{mode}-{mask}',shaped(s,shape),model(s,mode,.4,.8,mask),dynamic=True))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,mode,mask,stiffness,rest in product(('point','sphere','body','mixed'),modes,('xy','x','y'),(.4,-.4),(0.,.8)):records.append(compare(args,f'planar-{shape}-{mode}-{mask}-{stiffness}-{rest}',shaped(planar,shape),model(planar,mode,stiffness,rest,mask),dimension=2))
    for shape,mode in product(('point','sphere','body','mixed'),modes):records.append(compare(args,f'zero-{shape}-{mode}',shaped(base,shape),model(base,mode,0.,.8,'xyz')))
    def audit(name,s,p):audits.append(compare(args,'audit-'+name,s,p,audit=name))
    for length in (0.,1e-12):
        s=State((0,),(1.,),((length,0.,0.),),((0.,)*3,),Cell((8.,)*3));audit('radius-floor-'+str(length),s,GroupSpring(1.,rest_length=1.))
    audit('empty-tether',base,GroupSpring(.4,(.1,.2,.3),.8,()));audit('empty-couple',base,GroupSpring(.4,(.1,.2,.3),.8,(),base.ids))
    origin=float(2**45);s=State((0,1),(1.,3.),((origin+1/128,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2,Cell((float(2**48),)*3));audit('rounded-COM',s,GroupSpring(1.,(origin+.75,None,None)))
    for length,stiffness in ((1e-200,1e200),(1e200,1e-200),(1.1,1.7e308),(1.,1e200),(1.,1e-200)):
        s=State((0,1),(1.,)*2,((length,0.,0.),)*2,((0.,)*3,)*2,Cell((4e200,8.,8.) if length>1e100 else (8.,)*3));name='force-prefactor' if stiffness>1e300 else 'force-norm-'+str(stiffness) if length==1. else 'radius-range-'+str(length);audit(name,s,GroupSpring(stiffness))
    s=State((0,1),(1e308,)*2,((1.,0.,0.),)*2,((0.,)*3,)*2,Cell((8.,)*3));audit('total-mass',s,GroupSpring(1.));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
