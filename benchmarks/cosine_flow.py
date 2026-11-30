"""Source cosine-profile temperatures/tensors and independent viscosity scaling."""

import argparse
from dataclasses import asdict,replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,pi,remainder
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (State,Cell,LennardJones,cosine_flow_kinetics,
    cosine_viscosity,temperature_rescaling,velocity_verlet)
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_cosine_flow import literal,fixture,PI


def compare(args,name,s,*,ids=None,extra=3.,constraint=0.,rescale=False,dynamic=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','processors 1 1 1','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['compute profile selected viscosity/cos',f'compute_modify profile extra/dof {extra+constraint:.17g}'];columns='step c_profile '+' '.join('c_profile['+str(i)+']' for i in range(1,8))
    if not audit:commands += ['variable eta equal ".5*.1*lz*lz/(4*PI*PI*c_profile[7])"'];columns+=' v_eta'
    commands += ['thermo_style custom '+columns,'thermo_modify norm no format float %.17g','thermo 1'];states=[s]
    if dynamic:
        commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','fix integrate all nve','timestep .0001','dump samples all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g','run 8'];potential=LennardJones(epsilon=.03);current=s
        for step in range(1,9):current=list(velocity_verlet(current,(potential,),.0001,1))[-1][0];states.append(current)
        rows=run_source(args,root,commands,10);source=dump_rows(root/'owners.dump',len(s.ids))
    else:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu vx vy vz modify sort id format float %.17g'];before=cosine_flow_kinetics(s,ids=ids,extra_dof=extra,constraint_dof=constraint)
        if rescale:
            target=1.5*before.temperature;commands += [f'velocity selected scale {target:.17g} temp profile bias yes'];current=temperature_rescaling(s,target,ids=ids,bias=before.bias,extra_dof=extra,constraint_dof=constraint).state
        else:current=s
        states.append(current);commands += ['run 0','write_dump all custom after.dump id xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,9 if audit else 10);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids))
    error=0.;native=[]
    if len(rows)!=len(states) or len(source)!=len(states):raise AssertionError('source cosine-flow frame count')
    for row,owners,current in zip(rows,source,states):
        actual=cosine_flow_kinetics(current,ids=ids,extra_dof=extra,constraint_dof=constraint);values=(actual.temperature,*actual.vector);native.append(asdict(actual))
        if not audit:values+= (cosine_viscosity(actual.amplitude,.1,.5,current.cell.lengths[2]),)
        expected=np.array((*values,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit:
        observed=np.array(rows[-1][1:]);expected=np.array((actual.temperature,*actual.vector))
        if np.all(np.isfinite(observed)) and np.allclose(observed,expected,rtol=1e-11,atol=0.):raise AssertionError('cosine-flow source audit must differ')
        if not np.all(np.isfinite(expected)):raise AssertionError('native cosine-flow audit must remain finite')
    elif not np.isfinite(error) or error>2e-11:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def transport_audit(args):
    root=args.out/'audit-viscosity-products';root.mkdir(parents=True,exist_ok=True);commands=['units lj','region box block 0 8 0 8 0 8','create_box 1 box','mass 1 1','pair_style zero .1','pair_coeff * *','variable eta equal "1e-200*1e-200*1e200*1e200/(4*PI*PI)"','thermo_style custom step v_eta','thermo_modify norm no format float %.17g','run 0'];rows=run_source(args,root,commands);actual=cosine_viscosity(1.,1e-200,1e-200,1e200)
    if rows[-1][1]!=0. or not 0.<actual<1.:raise AssertionError('finite viscosity after source raw underflow')
    (root/'native.json').write_text(json.dumps(dict(viscosity=actual,source=rows[-1][1]),indent=2)+'\n');return dict(case=root.name,source_viscosity=0.,native_viscosity=actual)


def independent():
    rng=Random(84);records=[]
    for index in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),positions=tuple(tuple(rng.uniform(0.,8.) for k in range(3)) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));ids=None if index%2 else s.ids[::2];result=cosine_flow_kinetics(s,ids=ids);amplitude,tensor,energy,temperature=literal(s,ids);error=max(abs(result.amplitude-amplitude),abs(result.energy-energy),abs(result.temperature-temperature),max(abs(a-b) for a,b in zip(result.tensor,tensor)))
        if error>5e-14:raise AssertionError(('100-digit trigonometric flow',index,error))
        records.append(dict(case='100-digit-random',index=index,max_absolute_error=error))
    s=State(tuple(range(4)),(1.,)*4,tuple((1.,1.,z) for z in (0.,2.,4.,6.)),((2.,1.,0.),(0.,1.,0.),(-2.,1.,0.),(0.,1.,0.)),Cell((8.,)*3));result=cosine_flow_kinetics(s)
    if result.amplitude!=2. or result.energy!=2. or abs(result.temperature-4/9)>6e-17 or result.tensor[0]>1e-30:raise AssertionError('closed uniformly sampled cosine profile')
    records.append(dict(case='closed-uniform-phases',amplitude=2.,thermal_energy=2.,temperature=result.temperature));s=State((0,1),(1.,)*2,((1.,1.,0.),(1.,1.,4.)),((2.,0.,0.),(-2.,0.,0.)),Cell((8.,)*3));result=cosine_flow_kinetics(s)
    if result.amplitude!=4. or result.energy!=4.:raise AssertionError('fixed factor two is not discrete least-squares normalization')
    records.append(dict(case='closed-nonuniform-phases',amplitude=4.,thermal_energy=4.))
    with localcontext() as context:
        context.prec=100;D=Decimal;expected=float(D('.5')*D('.1')*64/(4*D(PI)**2*D('.2')));actual=cosine_viscosity(.2,.1,.5,8.);error=abs(actual-expected)
        if error>6e-17:raise AssertionError('closed explicit viscosity units')
        records.append(dict(case='100-digit-viscosity',viscosity=actual,max_absolute_error=error));expected=float(D(1e-200)*D(1e-200)*D(1e200)**2/(4*D(PI)**2));actual=cosine_viscosity(1.,1e-200,1e-200,1e200);error=abs(actual/expected-1.)
        if error>5e-16:raise AssertionError('factored viscosity products')
        records.append(dict(case='100-digit-dimensional-viscosity',viscosity=actual,relative_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):return cosine_flow_kinetics(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box)))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,84)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('cosine-flow analysis after exact trajectory restart')
            (args.out/(name+'.json')).write_text(json.dumps([asdict(value) for value in expected],indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[]
    def state(shape,geometry,pattern):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if pattern!='raw':s=replace(s,velocities=tuple((x+(.3 if pattern=='boost' else .2*cos(2*pi*(remainder(position[2],8.)/8.))),y,z) for position,(x,y,z) in zip(s.positions,s.velocities)))
        return shaped(s,shape)
    for shape,geometry,group,extra,constraint,pattern,rescale in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half'),(0.,3.),(0.,1.),('raw','boost','flow'),(False,True)):
        s=state(shape,geometry,pattern);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'snapshot-{shape}-{geometry}-{group}-{extra}-{constraint}-{pattern}-{rescale}',s,ids=ids,extra=extra,constraint=constraint,rescale=rescale))
    for shape,geometry,group,pattern,extra in product(('point','sphere','body','mixed'),('orthogonal','skew'),('all','half'),('raw','flow'),(0.,3.)):
        s=state(shape,geometry,pattern);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'trajectory-{shape}-{geometry}-{group}-{pattern}-{extra}',s,ids=ids,extra=extra,dynamic=True))
    s=State((0,1),(1e308,)*2,((1.,1.,0.),(1.,1.,4.)),((.01,0.,0.),(-.01,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-mass-normalization',s,audit='mass-sum-and-prefactor-overflow'));s=replace(s,masses=(1e-300,1e300),velocities=((1e300,0.,0.),(0.,)*3));audits.append(compare(args,'audit-weighted-squares',s,audit='bare-square-overflow'))
    s=replace(s,masses=(1.,)*2,positions=((.01,.01,0.),(.01,.01,5e307)),velocities=((.1,0.,0.),(-.1,0.,0.)),cell=Cell((.1,.1,1e308)));audits.append(compare(args,'audit-phase-products',s,audit='raw-phase-overflow'));audits.append(compare(args,'audit-empty-selection',base,ids=(),audit='zero-over-zero-amplitude'));audits.append(transport_audit(args))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
