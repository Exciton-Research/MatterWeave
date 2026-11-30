"""Common-neighbor crystal classes against source and independent graph shells."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,common_neighbor_analysis
from benchmarks.structure import write_data
from tests.test_structure import crystal
from tests.test_common_neighbors import hcp,icosahedron,independent_signatures


def ico():
    s=icosahedron();return replace(s,positions=tuple(tuple(v+5 for v in row) for row in s.positions),cell=Cell((10.,)*3))


def shear(s,value):
    return replace(s,positions=tuple((x+value*y,y,z) for x,y,z in s.positions),cell=Cell(s.cell.lengths,(value*s.cell.lengths[1],0.,0.)))


def compare(args,label,s,cutoff,images=False,restricted=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s);ids=s.ids[::3] if restricted else None;lines=['units lj','atom_style full','boundary p p p','read_data system.data',f'pair_style zero {2*cutoff}','pair_coeff * *',f'neighbor {cutoff*.1:.17g} nsq','special_bonds lj/coul 1 1 1']
    lines+=['group centers id '+' '.join(str(s.ids.index(pid)+1) for pid in ids)] if restricted else ['group centers union all']
    lines += [f'compute cc centers cna/atom {cutoff}','dump output all custom 1 dump id c_cc','dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    native=common_neighbor_analysis(s,cutoff,ids=ids,images=images)
    for frame in frames:
        if tuple(map(int,frame[:,1]))!=native.patterns:raise AssertionError((label,tuple(map(int,frame[:,1])),native.patterns))
    (root/'native.json').write_text(json.dumps(dict(ids=native.ids,patterns=native.patterns,labels=native.labels,neighbor_counts=native.neighbor_counts,signatures=native.signatures),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),complete_images=images,exact_patterns=True,pattern_counts={str(value):native.patterns.count(value) for value in set(native.patterns)});print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for name,s,cutoff,label in (('fcc',crystal(),1.6,1),('hcp',hcp(),1.2,2),('bcc',crystal('bcc'),2.42,3),('icosahedral',ico(),2.3,4)):
        actual=common_neighbor_analysis(s,cutoff)
        if name=='icosahedral':
            if actual.patterns[0]!=label:raise AssertionError('analytic icosahedral class')
            oracle=independent_signatures(s,cutoff)
            for pid,rows in zip(actual.ids,actual.signatures):
                for neighbor,vector,signature in rows:
                    if signature!=oracle[pid][neighbor]:raise AssertionError('independent adjacency intersection')
        elif set(actual.patterns)!={label}:raise AssertionError(('analytic crystal shell',name))
        records.append(dict(crystal=name,center_pattern=actual.patterns[0],center_neighbors=actual.neighbor_counts[0],center_signatures=[row[2] for row in actual.signatures[0]]))
    for scale in (1e-200,1e200):
        s=icosahedron();s=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=common_neighbor_analysis(s,2.3*scale)
        if actual.patterns[0]!=4:raise AssertionError('extreme length-unit class covariance')
        records.append(dict(scale=scale,center_pattern=actual.patterns[0]))
    for primitive,large,cutoff,label in ((crystal(cells=1),crystal(),1.6,1),(hcp(cells=1),hcp(),1.2,2),(crystal('bcc',cells=1),crystal('bcc'),2.42,3)):
        a=common_neighbor_analysis(primitive,cutoff,images=True);b=common_neighbor_analysis(large,cutoff)
        if set(a.patterns)!={label} or set(b.patterns)!={label}:raise AssertionError('complete primitive crystal topology')
        for row in a.signatures:
            if sorted(v[2] for v in row)!=sorted(v[2] for v in b.signatures[0]):raise AssertionError('primitive common-neighbor signature identity')
        records.append(dict(primitive_atoms=len(primitive.ids),supercell_atoms=len(large.ids),pattern=label,signature_identity=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(ico(),velocities=((.01,.02,.03),)*13);p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));r=common_neighbor_analysis(current,2.3)
        return dict(patterns=r.patterns,neighbor_counts=r.neighbor_counts,signatures=r.signatures)
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*13)),('body',dict(semiaxes=((.2,.3,.4),)*13,angular_momenta=((.01,.02,.03),)*13))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames];actual=[observables(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('common-neighbor signatures after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    profiles=(('fcc',crystal(),1.6),('hcp',hcp(),1.2),('bcc',crystal('bcc'),2.42),('ico',ico(),2.3))
    for (name,s,cutoff),strain,restricted in product(profiles,(-.08,0.,.08),(False,True)):records.append(compare(args,f'{name}-strain-{strain}-group-{restricted}',shear(s,strain),cutoff,restricted=restricted))
    for name,s,cutoff in profiles[:3]:
        vacancy=replace(s,ids=tuple(s.ids[1:]),masses=s.masses[1:],positions=s.positions[1:],velocities=s.velocities[1:],types=s.types[1:],charges=s.charges[1:]);records.append(compare(args,name+'-vacancy',vacancy,cutoff))
    for name,s,cutoff in (('fcc',crystal(cells=1),1.6),('hcp',hcp(cells=1),1.2),('bcc',crystal('bcc',cells=1),2.42)):
        for strain in (-.08,0.,.08):records.append(compare(args,f'primitive-{name}-{strain}',shear(s,strain),cutoff,images=True))
    s=replace(crystal(),types=tuple(1+i%3 for i in crystal().ids));records.append(compare(args,'mixed-types-geometric',s,1.6));s=ico();s=replace(s,positions=(s.positions[0],)*13);records.append(compare(args,'degenerate-dense-shell',s,2.3));s=ico();records.append(compare(args,'incomplete-shell-cutoff',s,1.8))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records))),flush=True)


if __name__=='__main__':main()
