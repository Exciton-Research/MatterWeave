"""Source group force averaging, equal offsets, exact means and wall motion."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import State,Cell,AverageForce,ForceOverride,UniformField,evaluate,velocity_verlet
from benchmarks.force_override import compare,prepare,BASE,POST
from benchmarks.intrinsic_torque import region_for
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture,shaped


FIELDS=dict(preserve=(None,)*3,average=(0.,)*3,mixed=(None,.01,-.02),equal=('drive*(1+.01*s)',)*3,geometry=('drive*lx',None,'-drive*volume/lx/ly/lz'))


def audits(args):
    records=[]
    for name,values,offset in (('sum-before-mean-overflow',(1e308,1e308,-1e308),0.),('unrounded-mean-offset',(1.,0.,0.),-1/3),('finite-force-unrepresentable-total',(1e308,)*3,-1e308)):
        s=State((0,1,2),(1.,)*3,((1.,1.,1.),(2.,1.,1.),(3.,1.,1.)),((0.,)*3,)*3,Cell((8.,)*3));root=args.out/('audit-'+name);s,commands=prepare(root,s,s.ids,(offset,None,None),None,False,False,True);index=next(i for i,line in enumerate(commands) if line.startswith('fix override '));expression=f'({values[0]:.17g})*(id==1)+({values[1]:.17g})*(id==2)+({values[2]:.17g})*(id==3)';commands[index:index]=['variable old atom "'+expression+'"','fix previous all addforce v_old 0 0'];commands += ['run 0','write_dump all custom owners.dump id fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,11);source=dump_rows(root/'owners.dump',3)[0][:,1:4];old=tuple((v,0.,0.) for v in values);model=AverageForce((offset,None,None));old_native=tuple(ForceOverride((v,0.,0.),particles=(i,)) for i,v in enumerate(values));native=evaluate(s,(*old_native,model)).forces
        if np.all(np.isfinite(source)) and np.allclose(source,np.array(native),rtol=1e-12,atol=0.):raise AssertionError('source averaging arithmetic audit must differ')
        try:response=asdict(model.apply(s,old));reason=None
        except ValueError as exc:response=None;reason=str(exc)
        if not np.all(np.isfinite(native)):raise AssertionError('native averaged forces must remain finite')
        (root/'native.json').write_text(json.dumps(dict(forces=native,response=response,response_unrepresentable_reason=reason),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');records.append(dict(case=root.name,source_difference=name,native_force_finite=True,diagnostics_representable=response is not None))
    return records


def independent():
    rng=Random(95);records=[]
    for index in range(36):
        s=fixture();forces=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for i in s.ids);velocities=tuple(tuple(rng.uniform(-1.,1.) for k in range(3)) for i in s.ids);s=replace(s,velocities=velocities);ids=None if index%2 else s.ids[::2];chosen=set(s.ids if ids is None else ids);indices=tuple(i for i,pid in enumerate(s.ids) if pid in chosen);mask=tuple(bool((index+1)&(1<<k)) for k in range(3));offsets=tuple(rng.uniform(-.2,.2) if active else None for active in mask);r=AverageForce(offsets,particles=ids).apply(s,forces)
        with localcontext() as context:
            context.prec=100;D=Decimal;means=tuple(sum(D(forces[i][k]) for i in indices)/len(indices) for k in range(3));expected=tuple(tuple(float(means[k]+D(offsets[k])) if pid in chosen and mask[k] else v for k,v in enumerate(row)) for pid,row in zip(s.ids,forces));power=float(sum((D(expected[i][k])-D(forces[i][k]))*D(velocities[i][k]) for i in indices for k in range(3)))
        error=max(abs(a-b) for row,target in zip(r.forces,expected) for a,b in zip(row,target));error=max(error,abs(r.mechanical_power_change-power))
        if error:raise AssertionError('100-digit averaged force/power')
        records.append(dict(case='100-digit-mean-offset-work',index=index,max_absolute_error=error))
    s=State((0,1),(1.,3.),((0.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2);model=AverageForce((0.,None,None));final=list(velocity_verlet(s,(UniformField(acceleration=(1.,0.,0.)),model),.01,100))[-1][0];error=max(abs(final.positions[0][0]-1.),abs(final.positions[1][0]-(2.+1/3)));center=(final.positions[0][0]+3*final.positions[1][0])/4
    if error>2e-14 or abs(center-2.)>2e-14:raise AssertionError('closed arithmetic-force unequal-mass motion')
    records.append(dict(case='closed-unequal-mass-equal-force',forces=((2.,0.,0.),)*2,positions=final.positions,mass_center=center,max_absolute_error=error));s=State((0,1),(1.,)*2,((0.,)*3,)*2,((1.,0.,0.),(-1.,0.,0.)));old=((1.,0.,0.),(3.,0.,0.));r=AverageForce((0.,None,None)).apply(s,old)
    if r.forces!=((2.,0.,0.),)*2 or r.force_change!=(0.,)*3 or r.mechanical_power_change!=2.:raise AssertionError('closed averaged force redistribution can add power')
    records.append(dict(case='closed-redistribution-power',force_change=r.force_change,power_change=r.mechanical_power_change));r=AverageForce((.5,None,None)).apply(s,old)
    if r.resulting_force!=(5.,0.,0.) or r.force_change!=(1.,0.,0.):raise AssertionError('closed per-owner offset changes total by N*offset')
    records.append(dict(case='closed-offset-total',original_force=r.original_force,resulting_force=r.resulting_force,force_change=r.force_change));r=AverageForce(('1/s',None,None),particles=()).apply(s,old)
    if r.forces!=old or r.ids:raise AssertionError('empty averaging skips equal formula')
    records.append(dict(case='closed-empty-noop',unchanged_forces=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    records=[]
    for shape in ('point','sphere','body','mixed'):
        s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=BASE),AverageForce((0.,None,'drive*(1+.01*s)+.001*lx'),parameters=(('drive',.01),)),UniformField(force=POST));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,95)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);after=list(restart(path,steps=4,pressure=True))
            if after[0].settings.potentials!=terms:raise AssertionError('average force order must survive continuation')
            for a,b in zip(after,frames[4:]):
                for name in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                    if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                if a.pressure_tensor!=b.pressure_tensor or a.extended_energy is not None:raise AssertionError('average force pressure/energy continuation')
            records.append(dict(case='ensemble-'+shape+'-'+bath,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def state(shape,geometry):
        s=fixture() if shape=='point' else shaped(fixture(),shape);s=replace(s,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for shape,geometry,group,(name,force),mode,region in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),FIELDS.items(),('bare','base','post'),('none','moving')):
        s=state(shape,geometry);ids=s.ids if group=='all' else (s.ids[::2] if group=='half' else ());records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{name}-{mode}-{region}',s,force,ids=ids,region=region_for(region),base=mode!='bare',post=mode=='post',average=True))
    for shape,geometry,group,(name,force),region,post in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),FIELDS.items(),('none','moving'),(False,True)):
        s=state(shape,geometry);ids=s.ids if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{name}-{region}-{post}',s,force,ids=ids,region=region_for(region),base=True,post=post,dynamic=True,average=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits(args),independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(result['source_audits']),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
