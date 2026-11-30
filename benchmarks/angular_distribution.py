"""Typed angular PDFs and cumulative angle populations against source histograms."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,SpecialBonds,angular_distribution
from benchmarks.structure import write_data
from tests.test_structure import cluster
from tests.test_ackland import profiles
from tests.test_angular_distribution import triangle,oracle


def definitions(cutoff):
    return ((None,None,None,0.,cutoff,0.,cutoff),(1,2,3,0.,cutoff,0.,cutoff),
        (1,'1*2','2*3',.2,2.4,.4,cutoff),(3,1,1,.3,cutoff,.3,cutoff),
        ('1*2',1,2,0.,1.8,.6,2.4),(3,3,3,0.,cutoff,0.,cutoff))


def compare(args,label,s,cutoff=2.8,typed=False,ordinate='degree',restricted=False,images=False,special=None,bins=37,triples=None,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,special);ids=s.ids[::2] if restricted else None;spec=triples if triples is not None else definitions(cutoff) if typed else ((None,None,None,0.,cutoff,0.,cutoff),);outer=max(max(row[4],row[6]) for row in spec);arguments=' '.join(' '.join('*' if item is None else str(item) for item in row) for row in spec);boundary=' '.join('p' if p else 'f' for p in s.cell.periodic);commands=['units lj','atom_style full','boundary '+boundary,'read_data system.data',f'pair_style zero {outer+.01}','pair_coeff * *',f'neighbor {outer*.1} nsq']
    if special:
        commands += ['bond_style harmonic','bond_coeff 1 0 1','special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))]
    else:commands += ['special_bonds lj/coul 1 1 1']
    commands += ['group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in ids)] if restricted else ['group selected union all']
    commands += [f'compute adf selected adf {bins} {arguments} ordinate {ordinate}','fix output all ave/time 1 1 1 c_adf[*] file adf.dat mode vector format " %.17g"','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    lines=iter(line for line in (root/'adf.dat').read_text().splitlines() if line and not line.startswith('#'));frames=[]
    for header in lines:
        step,count=map(int,header.split());frames.append(np.array([list(map(float,next(lines).split()))[1:] for k in range(count)]))
    if len(frames)!=2:raise AssertionError('expected two static ADF frames')
    native=angular_distribution(s,triples=spec,bins=bins,ordinate=ordinate,ids=ids,images=images,special_bonds=special);values=np.array(native.rows);error=max(float(np.max(abs(frame-values))) for frame in frames)
    if not audit and (not np.isfinite(error) or error>3e-11):raise AssertionError((label,error))
    record=dict(case=label,frames=len(frames),max_absolute_error=error,centers=native.center_counts,total_angles=[sum(row[k] for row in native.counts) for k in range(len(spec))])
    if audit:
        source_counts=[]
        for column,population in enumerate(native.center_counts):
            cumulative=frames[0][:,2+2*column]*population;counts=np.diff(np.r_[0.,cumulative]);rounded=np.rint(counts)
            if np.max(abs(counts-rounded))>1e-9:raise AssertionError('source cumulative angle counts')
            difference=rounded-np.array(native.counts)[:,column]
            if np.any(difference[:-1]):raise AssertionError('unexpected ADF difference away from upper endpoint')
            source_counts.append(tuple(map(int,rounded)))
        record.update(source_counts=source_counts,endpoint_count_difference=[counts[-1]-native.counts[-1][k] for k,counts in enumerate(source_counts)])
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(cluster(),cell=None)
    for ordinate,restricted in product(('degree','radian','cosine'),(False,True)):
        ids=s.ids[::2] if restricted else None;r=angular_distribution(s,2.8,bins=37,ordinate=ordinate,ids=ids);expected=oracle(s,2.8,ordinate=ordinate,ids=ids)
        if tuple(row[0] for row in r.counts)!=expected:raise AssertionError('independent law-of-cosines count')
        records.append(dict(case='independent-triangles',ordinate=ordinate,restricted=restricted,total_angles=sum(expected)))
    for ordinate,scale in product(('degree','radian','cosine'),(1e-200,1e-160,1e200)):
        r=angular_distribution(s,2.8,bins=37,ordinate=ordinate);scaled=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=angular_distribution(scaled,2.8*scale,bins=37,ordinate=ordinate)
        if actual.counts!=r.counts:raise AssertionError('angular length-unit covariance')
        records.append(dict(case='length-unit-covariance',ordinate=ordinate,scale=scale,exact_counts=True))
    s=triangle();r=angular_distribution(s,2.,bins=12);expected=[0]*12;expected[3]=2;expected[6]=1
    if tuple(row[0] for row in r.counts)!=tuple(expected) or r.coordination[-1]!=(1.,):raise AssertionError('analytic triangle PDF')
    records.append(dict(case='closed-right-triangle',counts=expected,angles_per_center=1.))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(cluster(),cell=Cell((8.,9.,10.)),velocities=((.01,.02,.03),)*5);p=NMPair(epsilon=.03);records=[]
    def observable(frame):return asdict(angular_distribution(replace(s,positions=frame.positions,cell=frame.settings.cell or Cell(frame.settings.box)),triples=definitions(2.8),bins=37))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('angular distributions after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for ordinate,restricted,weighted,typed,tilted in product(('degree','radian','cosine'),(False,True),('all','excluded','fractional','coulomb'),(False,True),(False,True)):
        s=cluster();s=replace(s,cell=Cell(s.cell.lengths)) if not tilted else s;special=None
        if weighted!='all':special=SpecialBonds(tuple(zip(s.ids[:-1],s.ids[1:])),lj=(.2,.4,.6) if weighted=='fractional' else (0.,0.,0.),coul=(.1,.2,.3) if weighted=='coulomb' else (0.,0.,0.))
        records.append(compare(args,f'cluster-{ordinate}-{restricted}-{weighted}-{typed}-{tilted}',s,typed=typed,ordinate=ordinate,restricted=restricted,special=special))
    for primitive,restricted in product((False,True),repeat=2):
        for index,(s,cut) in enumerate(profiles(primitive)):records.append(compare(args,f'lattice-{index}-primitive-{primitive}-group-{restricted}',s,cut,ordinate='cosine',images=primitive,restricted=restricted))
    for parallel,ordinate in product((False,True),('degree','radian','cosine')):
        s=replace(triangle(),positions=((5.,)*3,(6.,5.,5.),((7. if parallel else 4.),5.,5.)),types=(1,2,2),cell=Cell((10.,)*3));records.append(compare(args,f'endpoint-{parallel}-{ordinate}',s,ordinate=ordinate,triples=((1,2,2,0.,2.,0.,2.),)))
    s=replace(triangle(),positions=((5.,)*3,(6.,5.,5.),(5.,7.,5.)),cell=Cell((10.,)*3));records.append(compare(args,'inclusive-shell-bounds',s,triples=((1,2,3,1.,1.2,1.5,2.),)))
    for bins,ordinate in product((12,36,53),('degree','radian','cosine')):records.append(compare(args,f'bin-count-{bins}-{ordinate}',cluster(),bins=bins,ordinate=ordinate))
    audits=[]
    for index,(s,cut) in enumerate(profiles()):audits.append(compare(args,f'audit-angular-upper-endpoint-{index}',s,cut,ordinate='degree',audit=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
