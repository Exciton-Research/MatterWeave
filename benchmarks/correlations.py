"""Displacement statistics on source trajectories and explicit saved references."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,displacements,mean_squared_displacement,
    non_gaussian_displacement,velocity_autocorrelation,DisplacementTracker)
from benchmarks.snap import write_data
from tests.test_correlations import system,moved,oracle


def compare(args,label,s,bath='nve',restricted=False,com=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);ids=s.ids[::2] if restricted else s.ids
    # The source atomic writer declares one particle type per distinct mass.
    class Metadata:
        _labels=dict.fromkeys(range(1,len(s.ids)+1),'A')
    typed=replace(s,types=tuple(range(1,len(s.ids)+1)));write_data(root/'system.data',Metadata(),typed)
    if not any(s.cell.tilts):
        path=root/'system.data';path.write_text('\n'.join(line for line in path.read_text().splitlines() if not line.endswith('xy xz yz'))+'\n')
    flag='yes' if com else 'no';group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in ids);fix='fix integrate all nve'
    if bath=='nvt':fix='fix integrate all nvt temp .1 .1 .3'
    elif bath=='npt':fix='fix integrate all npt temp .1 .1 .3 iso .001 .001 1'
    fields=[f'c_{name}[{k}]' for name,width in (('msd',4),('ng',3),('vacf',4),('average',4)) for k in range(1,width+1)]
    commands=['units lj','atom_style atomic','boundary p p p','read_data system.data','pair_style nm/cut 3','pair_coeff * * .03 1.1 12 6','neighbor .3 nsq',group,'compute displace selected displace/atom',f'compute msd selected msd com {flag}',f'compute ng selected msd/nongauss com {flag}','compute vacf selected vacf',f'compute average selected msd com {flag} average yes',fix,'timestep .005','thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','dump positions all custom 1 dump id xu yu zu vx vy vz c_displace[1] c_displace[2] c_displace[3] c_displace[4]','dump_modify positions sort id format float %.17g','run 8'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[]
    for line in completed.stdout.splitlines():
        values=line.split()
        if len(values)==len(fields)+1 and values[0].isdigit():rows.append(tuple(map(float,values)))
    if len(rows)!=9:raise AssertionError('expected nine source correlation frames')
    stream=iter((root/'dump').read_text().splitlines());states=[];particle_rows=[]
    for step in range(9):
        if next(stream)!='ITEM: TIMESTEP' or int(next(stream))!=step:raise AssertionError('source frame order')
        next(stream);count=int(next(stream));header=next(stream);bounds=[list(map(float,next(stream).split())) for k in range(3)];lengths=[row[1]-row[0] for row in bounds];xy=xz=yz=0.
        if 'xy xz yz' in header:
            xy,xz,yz=(row[2] for row in bounds);lengths[0]-=max(0.,xy,xz,xy+xz)-min(0.,xy,xz,xy+xz);lengths[1]-=max(0.,yz)-min(0.,yz)
        next(stream);data=np.array([list(map(float,next(stream).split())) for i in range(count)]);states.append(replace(s,positions=data[:,1:4],velocities=data[:,4:7],cell=Cell(lengths,(xy,xz,yz))));particle_rows.append(data[:,7:11])
    reference=states[0];tracker=DisplacementTracker.capture(reference,ids=ids,remove_com=com,average=True);seeded=replace(tracker,samples=1);errors=np.zeros(4);native=[];origin_audit=False;selection=[s.ids.index(pid) for pid in ids];masses=np.array([s.masses[i] for i in selection]);source_reference=np.array(reference.positions)[selection].copy();triclinic=any(s.cell.tilts);prediction_error=0.;average_difference=0.;matched_average_error=0.
    if com:source_reference-=np.average(source_reference,axis=0,weights=masses)
    for current,row,per_atom in zip(states,rows,particle_rows):
        d=displacements(current,reference,ids=ids);msd=mean_squared_displacement(current,reference,ids=ids,remove_com=com);ng=non_gaussian_displacement(current,reference,ids=ids,remove_com=com);vacf=velocity_autocorrelation(current,reference,ids=ids);tracker,average=tracker.sample(current);ng_error=max(abs(np.array(ng[:2])-row[5:7]))
        if row[0]==0:
            origin_audit=not isfinite(row[7])
            if row[5]>1e-24 or ng!=(0.,)*3:raise AssertionError('zero-displacement NGP convention')
        else:ng_error=max(ng_error,abs(ng[2]-row[7]))
        seeded,seeded_average=seeded.sample(current);coordinates=np.array(current.positions)[selection].copy()
        if com:coordinates-=np.average(coordinates,axis=0,weights=masses)
        count=int(row[0])+1;source_reference=(source_reference*count+coordinates)/(count+1)
        if triclinic:source_reference[:,1]=source_reference[:,2]=(source_reference[:,0]*count+coordinates[:,0])/(count+1)
        components=np.mean((coordinates-source_reference)**2,axis=0);predicted=tuple(components)+(float(np.sum(components)),);prediction_error=max(prediction_error,float(np.max(abs(np.array(predicted)-row[12:16]))));average_difference=max(average_difference,float(np.max(abs(np.array(average)-row[12:16]))))
        if not triclinic:matched_average_error=max(matched_average_error,float(np.max(abs(np.array(seeded_average)-row[12:16]))))
        errors=np.maximum(errors,[np.max(abs(np.array(d.rows)-per_atom)),max(abs(np.array(msd)-row[1:5])),ng_error,max(abs(np.array(vacf)-row[8:12]))]);native.append(dict(displacements=d.rows,msd=msd,non_gaussian=ng,vacf=vacf,average_msd=average,source_average_prediction=predicted,samples=tracker.samples))
    if not np.all(np.isfinite(errors)) or max(errors)>2e-9 or not isfinite(prediction_error) or prediction_error>2e-9 or matched_average_error>2e-9:raise AssertionError((label,errors,prediction_error,matched_average_error))
    (root/'thermo.json').write_text(json.dumps([[v if isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');(root/'native.json').write_text(json.dumps(native,indent=2)+'\n');record=dict(case=label,frames=len(rows),source_zero_step_ngp_nonfinite=origin_audit,source_zero_step_ngp_roundoff=not origin_audit,source_zero_step_ngp=float(rows[0][7]) if not origin_audit else 'nonfinite',max_errors=dict(zip(('per_atom','msd','non_gaussian','vacf'),map(float,errors))),source_average_prediction_error=prediction_error,source_native_average_difference=average_difference,source_average_triclinic_audit=bool(triclinic),source_seeded_average_error=matched_average_error if not triclinic else None);print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),masses=(1.,2.,3.,4.));offsets=((.1,.2,.3),(-.2,.1,.4),(.3,-.1,.2),(.4,.3,-.2))
    for amplitude,group,com in product((.01,.1,1.,2.),(None,s.ids[::2]),(False,True)):
        t=moved(s,tuple(tuple(v*amplitude for v in row) for row in offsets));msd,ng=oracle(t,s,group,com);actual=mean_squared_displacement(t,s,ids=group,remove_com=com)+non_gaussian_displacement(t,s,ids=group,remove_com=com);error=max(abs(a-b) for a,b in zip(actual,msd+ng))
        if error>4e-15:raise AssertionError('100-digit displacement moments')
        records.append(dict(amplitude=amplitude,group=group,remove_com=com,max_absolute_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def current(frame):return replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
    def observable(frame):
        state=current(frame);return dict(displacements=asdict(displacements(state,s)),msd=mean_squared_displacement(state,s,remove_com=True),non_gaussian=non_gaussian_displacement(state,s),vacf=velocity_autocorrelation(state,s))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);tracker=DisplacementTracker.capture(s,average=True,remove_com=True);averages=[]
            for frame in frames[:4]:tracker,value=tracker.sample(current(frame));averages.append(value)
            refpath=args.out/(name+'-reference.json');refpath.write_text(json.dumps(tracker.to_dict(),indent=2)+'\n');loaded=DisplacementTracker.from_dict(json.loads(refpath.read_text()))
            for left,right in zip(restart(path,steps=4,pressure=True),frames[4:]):
                if observable(left)!=observable(right):raise AssertionError('snapshot correlations after exact restart')
                loaded,a=loaded.sample(current(left));tracker,b=tracker.sample(current(right));averages.append(b)
                if a!=b or loaded!=tracker:raise AssertionError('running reference after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(dict(observables=[observable(frame) for frame in frames],running_msd=averages),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True,reference_samples=loaded.samples))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for geometry,bath,restricted,com in product(('orthogonal','skew','unwrapped'),('nve','nvt','npt'),(False,True),(False,True)):
        s=replace(system(),masses=(1.,2.,3.,4.))
        if geometry=='orthogonal':s=replace(s,cell=Cell(s.cell.lengths))
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(x+y for x,y in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'{geometry}-{bath}-group-{restricted}-com-{com}',s,bath,restricted,com))
    independent_rows=independent();native=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent_rows,source_audits=dict(zero_step_ngp_nonfinite_cases=sum(r['source_zero_step_ngp_nonfinite'] for r in records),zero_step_ngp_roundoff_cases=sum(r['source_zero_step_ngp_roundoff'] for r in records),native_zero_step_ngp=0.,triclinic_average_cases=sum(r['source_average_triclinic_audit'] for r in records),initial_reference_pseudocount=True),native_continuations=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(independent_rows),exact_continuations=len(native))),flush=True)


if __name__=='__main__':main()
