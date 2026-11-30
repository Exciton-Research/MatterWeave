"""Core/shell pair-center temperatures, source tensors and bias rescaling."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,LennardJones,core_shell_kinetics,core_shell_temperature_rescaling
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_core_shell_kinetics import literal,fixture


def prepare(root,s,pairs,ids,dimension,extra):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));write_data(root/'system.data',s,dict(bonds=tuple((*pair,1) for pair in pairs)) if pairs else {})
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    def group(name,values):return 'group '+name+' id '+' '.join(str(s.ids.index(pid)+1) for pid in values) if values else 'group '+name+' empty'
    commands=['units lj',f'dimension {dimension}','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq','comm_modify vel yes',group('cores',tuple(row[0] for row in pairs)),group('shells',tuple(row[1] for row in pairs)),group('selected',s.ids if ids is None else ids)]
    if pairs:commands += ['bond_style harmonic','bond_coeff * 0 0']
    commands += ['compute kinetic selected temp/cs cores shells']
    if extra is not None:commands += [f'compute_modify kinetic extra/dof {extra}']
    commands += ['thermo_style custom step c_kinetic '+' '.join(f'c_kinetic[{i}]' for i in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,pairs,*,ids=None,dimension=3,extra=None,target=None,dynamic=False,audit=None):
    root=args.out/name;s,commands=prepare(root,s,pairs,ids,dimension,extra);options=dict(ids=ids,dimension=dimension,extra_dof=extra)
    if target is not None:
        commands += ['run 0','write_dump all custom before.dump id xu yu zu vx vy vz modify sort id format float %.17g',f'velocity selected scale {target:.17g} temp kinetic bias yes','run 0','write_dump all custom after.dump id xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,8);source=dump_rows(root/'before.dump',len(s.ids))+dump_rows(root/'after.dump',len(s.ids));corrected=core_shell_temperature_rescaling(s,pairs,target,**options);snapshots=[s,corrected.state]
    else:
        if dynamic:commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes','special_bonds lj/coul 1 1 1','fix integrate all nve']
        commands += ['timestep .0001','dump samples all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify samples sort id format float %.17g',f'run {8 if dynamic else 1}'];rows=run_source(args,root,commands,8);source=dump_rows(root/'owners.dump',len(s.ids))
        if dynamic:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(LennardJones(epsilon=.03),),dt=.0001,steps=8,pressure=True));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
        else:snapshots=[s,s]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source core/shell frame count')
    native=[core_shell_kinetics(current,pairs,**options) for current in snapshots];error=0.
    for row,owners,current,result in zip(rows,source,snapshots,native):
        expected=np.array((result.temperature,*result.source_tensor,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()))
        if not audit:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
    if audit=='laboratory-tensor':
        if not np.allclose(rows[0][2:],native[0].source_tensor,rtol=1e-13,atol=0.) or np.allclose(rows[0][2:],native[0].tensor,rtol=1e-10,atol=0.):raise AssertionError('source temp/cs vector uses laboratory velocities')
    elif audit:
        if np.isclose(rows[0][1],native[0].temperature,rtol=1e-10,atol=0.):raise AssertionError(('source core/shell scalar audit',audit,rows,native))
    elif not np.isfinite(error) or error>6e-12:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps([asdict(value) for value in native],indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def invalid(args,name,s,pairs,ids=None):
    root=args.out/name;s,commands=prepare(root,s,pairs,ids,3,0.);commands += ['run 0'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise AssertionError(('source must accept this ambiguous observation',name,completed.stdout[-1500:]))
    try:core_shell_kinetics(s,pairs,ids=ids,extra_dof=0.)
    except ValueError as exc:reason=str(exc)
    else:raise AssertionError('native rejects incomplete pairs or ambiguous partners')
    result=dict(case=name,source_accepted=True,native_rejected=reason);(root/'native.json').write_text(json.dumps(result,indent=2)+'\n');return result


def independent():
    rng=Random(77);records=[]
    for i in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));pairs=(((0,1),),((0,1),(2,3)),())[i%3];dimension=2 if i%2 else 3;actual=core_shell_kinetics(s,pairs,dimension=dimension,extra_dof=0.);expected=literal(s,pairs,dimension=dimension,extra_dof=0.);error=max(max(abs(a-b) for a,b in zip(getattr(actual,key),value)) if isinstance(value,tuple) else abs(getattr(actual,key)-value) for key,value in expected.items())
        if error>3e-14:raise AssertionError(('100-digit core/shell',i,error))
        records.append(dict(case='100-digit-random',index=i,max_absolute_error=error))
    s=State((0,1),(1.,3.),((1.,1.,1.),(2.,1.,1.)),((1.,0.,0.),(-1.,0.,0.)));actual=core_shell_kinetics(s,((0,1),),extra_dof=0.)
    if actual.energy!=.5 or actual.internal_energy!=1.5 or actual.tensor!=(1.,0.,0.,0.,0.,0.) or actual.source_tensor!=(4.,0.,0.,0.,0.,0.):raise AssertionError('closed pair kinetic decomposition')
    records.append(dict(case='closed-unequal-mass-pair',thermal_energy=.5,internal_energy=1.5,thermal_xx=1.,laboratory_xx=4.))
    s=fixture()
    for pairs,target in product((((0,1),),((0,1),(2,3))),(0.,.2,.8)):
        result=core_shell_temperature_rescaling(s,pairs,target);error=abs(result.after.temperature-target);internal_error=abs(result.after.internal_energy-result.before.internal_energy)
        if error>1e-15 or internal_error>1e-16:raise AssertionError('closed target temperature with unchanged internal energy')
        records.append(dict(case='closed-COM-rescaling',pairs=pairs,target=target,temperature_error=error,internal_energy_error=internal_error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();pairs=((0,1),(2,3));records=[]
    def observe(frame):
        state=replace(s,positions=frame.positions,velocities=frame.velocities);return core_shell_kinetics(state,pairs),core_shell_temperature_rescaling(state,pairs,.2).state.velocities
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('core/shell observations and rescaling after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps([dict(kinetics=asdict(row[0]),rescaled_velocities=row[1]) for row in expected],indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[];profiles=((),((0,1),),((1,0),),((0,1),(2,3)))
    def state(masses,velocities,geometry,dimension,pairs):
        s=replace(base,masses=(1.,2.,3.,4.) if masses==0 else (.1,4.,2.,.2),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if velocities=='boost':s=replace(s,velocities=tuple((x+.4,y-.2,z+.1) for x,y,z in s.velocities))
        if velocities=='internal':
            rows=[list(row) for row in s.velocities]
            for a,b in pairs:rows[a][0]+=.3;rows[b][0]-=.3*s.masses[a]/s.masses[b]
            s=replace(s,velocities=rows)
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,8.,8.),(s.cell.tilts[0],0.,0.)))
        return s
    def groups(pairs):return (None,()) if len(pairs)==2 else (None,(0,1,2),()) if pairs else (None,(0,2),())
    for pairs,masses,velocities,geometry,dimension,extra in product(profiles,(0,1),('ordinary','boost','internal'),('orthogonal','skew','unwrapped'),(2,3),(None,0.)):
        s=state(masses,velocities,geometry,dimension,pairs)
        for ids in groups(pairs):records.append(compare(args,f'snapshot-{pairs}-{masses}-{velocities}-{geometry}-{dimension}-{extra}-{ids}',s,pairs,ids=ids,dimension=dimension,extra=extra))
    for pairs,masses,velocities,geometry,dimension,target in product(profiles,(0,1),('ordinary','boost','internal'),('orthogonal','skew'),(2,3),(.2,.8)):
        s=state(masses,velocities,geometry,dimension,pairs)
        for ids in groups(pairs):
            if ids!=():records.append(compare(args,f'rescale-{pairs}-{masses}-{velocities}-{geometry}-{dimension}-{target}-{ids}',s,pairs,ids=ids,dimension=dimension,target=target))
    for pairs,masses,velocities,geometry,dimension in product(profiles,(0,1),('ordinary','boost','internal'),('orthogonal','skew'),(2,3)):
        s=state(masses,velocities,geometry,dimension,pairs);records.append(compare(args,f'trajectory-{pairs}-{masses}-{velocities}-{geometry}-{dimension}',s,pairs,dimension=dimension,dynamic=True))
    audits.append(compare(args,'audit-laboratory-tensor',base,((0,1),(2,3)),audit='laboratory-tensor'));audits.append(compare(args,'audit-unselected-global-pairs',base,((0,1),),ids=(2,3),audit='global-shell-count'))
    s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1e16+2.,0.,0.),(-1e16,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-internal-cancellation',s,((0,1),),extra=0.,audit='internal-subtraction'))
    s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),)*2);audits.append(compare(args,'audit-pair-mass-overflow',s,((0,1),),extra=0.,audit='mass-sum-overflow'));audits.append(invalid(args,'audit-partial-pair-selection',base,((0,1),),ids=(0,2)));audits.append(invalid(args,'audit-ambiguous-partners',base,((0,1),(0,3),(2,1),(2,3))));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
