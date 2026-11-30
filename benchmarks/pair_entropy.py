"""Pair entropy source grids, density neighborhoods and independent quadrature."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite,pi
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,pair_entropy
from benchmarks.structure import write_data
from tests.test_pair_entropy import oracle,system
from tests.test_ackland import profiles


def compare(args,label,s,sigma,cutoff,local=False,average=None,images=False,restricted=False,skin=.2,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s);ids=s.ids[::2] if restricted else None;pair_cut=cutoff+(average or 0.);density_cut=pair_cut+skin;boundary=' '.join('p' if p else 'f' for p in s.cell.periodic)
    lines=['units lj','atom_style full','boundary '+boundary,'read_data system.data',f'pair_style zero {pair_cut}','pair_coeff * *',f'neighbor {skin:.17g} nsq','special_bonds lj/coul 1 1 1'];lines+=['group centers id '+' '.join(str(s.ids.index(pid)+1) for pid in ids)] if restricted else ['group centers union all']
    command=f'compute entropy centers entropy/atom {sigma} {cutoff} local '+('yes' if local else 'no')
    if average is not None:command+=' avg yes '+str(average)
    lines += [command,'dump output all custom 1 dump id c_entropy','dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([float(row.split()[1]) for row in lines[i+1:i+1+len(s.ids)]]))
    options=dict(local=local,average_cutoff=average,images=images,ids=ids)
    if local:options['density_cutoff']=density_cut
    native=pair_entropy(s,sigma,cutoff,**options);error=max(float(np.max(abs(frame-native.values))) for frame in frames) if audit!='origin' else None
    if not audit and (not isfinite(error) or error>3e-12):raise AssertionError((label,error,native.values,frames))
    if audit=='origin' and all(np.all(np.isfinite(frame)) for frame in frames):raise AssertionError('expected source origin singularity')
    if audit=='grid' and (not isfinite(error) or error<1e-4):raise AssertionError('expected grid-window boundary sensitivity')
    (root/'native.json').write_text(json.dumps(dict(ids=native.ids,values=native.values,raw_values=native.raw_values,neighbor_counts=native.neighbor_counts,density_counts=native.density_counts,scaled_densities=native.scaled_densities,radii=native.radii),indent=2)+'\n');record=dict(case=label,frames=len(frames),local=local,averaging_cutoff=average,complete_images=images,density_cutoff=density_cut if local else None,max_absolute_error=error)
    if audit:record.update(source_nonfinite=audit=='origin',grid_boundary=audit=='grid',native_values=native.values)
    print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),cell=Cell((12.,)*3))
    for sigma,cutoff,local,average in product((.1,.2),(2.4,2.8),(False,True),(None,1.7,0.)):
        options=dict(local=local,average_cutoff=average)
        if local:options['density_cutoff']=3.3
        r=pair_entropy(s,sigma,cutoff,**options);expected,raw=oracle(s,sigma,cutoff,local,3.3,average);error=max(abs(a-b) for a,b in zip(r.values+r.raw_values,expected+raw))
        if error>1e-14:raise AssertionError(('80-digit entropy',error))
        records.append(dict(case='80-digit-quadrature',sigma=sigma,cutoff=cutoff,local=local,average=average,max_absolute_error=error))
    s=State((17,),(1.,),((1.,)*3,),((0.,)*3,),Cell((10.,)*3));continuous=-2*pi*.001/3;errors=[]
    for count in (4,8,16,32):
        width=1/count;r=pair_entropy(s,width,1.);expected=-2*pi*.001*width**3*count*(2*count*count+1)/6;error=abs(r.values[0]-expected)
        if error>2e-18:raise AssertionError('closed empty shell')
        errors.append(abs(r.values[0]-continuous));records.append(dict(case='closed-empty-shell',bins=count+1,max_absolute_error=error,continuum_error=errors[-1]))
    ratios=[a/b for a,b in zip(errors,errors[1:])]
    if not all(abs(r-4)<1e-11 for r in ratios):raise AssertionError(('trapezoid refinement',ratios))
    s=system()
    for local,scale in product((False,True),(1e-200,1e-160,1e200)):
        options=dict(local=local)
        if local:options['density_cutoff']=3.3
        expected=pair_entropy(s,.2,2.8,**options);t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),cell=Cell(tuple(v*scale for v in s.cell.lengths),tuple(v*scale for v in s.cell.tilts)))
        if local:options['density_cutoff']*=scale
        r=pair_entropy(t,.2*scale,2.8*scale,**options);error=max(abs(a-b) for a,b in zip(r.values,expected.values))
        if error>2e-14:raise AssertionError('entropy unit covariance')
        records.append(dict(case='length-unit-covariance',local=local,scale=scale,max_absolute_error=error))
    return records,ratios


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,cell=frame.settings.cell or Cell(frame.settings.box));rows=[]
        for local,average in product((False,True),(None,1.7)):
            options=dict(local=local,average_cutoff=average)
            if local:options['density_cutoff']=3.3
            r=pair_entropy(current,.2,2.8,**options);rows.append(dict(values=r.values,raw_values=r.raw_values,scaled_densities=r.scaled_densities,neighbor_counts=r.neighbor_counts,density_counts=r.density_counts))
        return rows
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+geometry+'-'+bath;saved=args.out/(name+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames]
            if [observables(f) for f in restart(saved,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('entropy after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];s=replace(system(),cell=Cell((12.,)*3))
    for sigma,cutoff,local,average,restricted in product((.1,.2),(2.4,2.8),(False,True),(None,1.7),(False,True)):records.append(compare(args,f'cluster-{sigma}-{cutoff}-{local}-{average}-{restricted}',s,sigma,cutoff,local,average,restricted=restricted))
    for primitive,(name,(s,cut)),local,average in product((False,True),enumerate(profiles(True)),(False,True),(None,.7)):
        large=profiles()[name][0];s=s if primitive else large;density_cut=cut+(average or 0.)+.2;images=primitive or local and density_cut>min(s.cell.face_heights)/2;records.append(compare(args,f'lattice-{name}-primitive-{primitive}-{local}-{average}',s,.17,cut,local,average,images=images))
    for skin in (.1,.3,.7):records.append(compare(args,'explicit-density-skin-'+str(skin),replace(system(),cell=Cell((12.,)*3)),.2,2.8,True,1.7,skin=skin))
    empty=State((17,),(1.,),((1.,)*3,),((0.,)*3,),Cell((10.,)*3))
    for local in (False,True):records.append(compare(args,'empty-shell-'+str(local),empty,.1,1.,local))
    audits=[];s=replace(system(),cell=Cell((12.,)*3))
    for width in (.4,4.):audits.append(compare(args,'audit-origin-'+str(width),s,width,2.8,audit='origin'))
    s,cut=profiles()[2];audits.append(compare(args,'audit-grid-boundary',s,.2,cut,audit='grid'))
    independent_rows,ratios=independent();native=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent_rows,grid_refinement_ratios=ratios,native_continuations=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(independent_rows),source_audits=len(audits),exact_continuations=len(native))),flush=True)


if __name__=='__main__':main()
