"""Ackland angular classes against both source variants and exact lattice shells."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,ackland_analysis
from benchmarks.structure import write_data
from benchmarks.common_neighbors import ico,shear
from tests.test_ackland import profiles,PROTOTYPES
from tests.test_structure import crystal
from tests.test_common_neighbors import icosahedron


def compare(args,label,s,cutoff,legacy=False,images=False,restricted=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s);ids=s.ids[::3] if restricted else None;boundary=' '.join('p' if p else 'f' for p in s.cell.periodic)
    lines=['units lj','atom_style full','boundary '+boundary,'read_data system.data',f'pair_style zero {cutoff}','pair_coeff * *',f'neighbor {cutoff*.1:.17g} nsq','special_bonds lj/coul 1 1 1']
    lines+=['group centers id '+' '.join(str(s.ids.index(pid)+1) for pid in ids)] if restricted else ['group centers union all']
    lines += ['compute cc centers ackland/atom legacy '+('yes' if legacy else 'no'),'dump output all custom 1 dump id c_cc','dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(tuple(int(float(row.split()[1])) for row in lines[i+1:i+1+len(s.ids)]))
    native=ackland_analysis(s,cutoff,ids=ids,legacy=legacy,images=images)
    if not audit:
        if any(frame!=native.patterns for frame in frames):raise AssertionError((label,frames,native.patterns))
    elif any(any(frame) for frame in frames) or native.patterns[0]!=2:raise AssertionError('source squared-distance underflow audit')
    (root/'native.json').write_text(json.dumps(dict(ids=native.ids,patterns=native.patterns,labels=native.labels,neighbor_counts=native.neighbor_counts,inner_counts=native.inner_counts,outer_counts=native.outer_counts,reference_distances=native.reference_distances,histograms=native.histograms),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),legacy=legacy,complete_images=images,exact_patterns=not audit,pattern_counts={str(value):native.patterns.count(value) for value in set(native.patterns)})
    if audit:record.update(source_center=frames[0][0],native_center=native.patterns[0])
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for legacy,((s,cut),(name,pattern,count,hist)) in product((False,True),zip(profiles(),PROTOTYPES)):
        r=ackland_analysis(s,cut,legacy=legacy)
        if set(r.patterns)!={pattern} or set(r.histograms)!={hist} or set(r.inner_counts)!={count}:raise AssertionError('analytic prototype angular multiplicities')
        records.append(dict(crystal=name,legacy=legacy,pattern=pattern,histogram=hist,shell_count=count))
    for legacy,scale in product((False,True),(1e-200,1e-160,1.,1e200)):
        s=icosahedron();s=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));r=ackland_analysis(s,2.3*scale,legacy=legacy);expected=4 if legacy else 2
        if r.patterns[0]!=expected or r.histograms[0]!=(6,0,0,30,0,0,30,0):raise AssertionError('icosahedral angular multiplicities')
        records.append(dict(crystal='icosahedral',scale=scale,legacy=legacy,pattern=expected,histogram=r.histograms[0]))
    for legacy,((s,cut),(large,_)) in product((False,True),zip(profiles(True),profiles())):
        a=ackland_analysis(s,cut,legacy=legacy,images=True);b=ackland_analysis(large,cut,legacy=legacy)
        if set(a.histograms)!=set(b.histograms) or set(a.patterns)!=set(b.patterns):raise AssertionError('primitive/supercell angular shell identity')
        records.append(dict(primitive_atoms=len(s.ids),supercell_atoms=len(large.ids),legacy=legacy,histogram_identity=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(ico(),velocities=((.01,.02,.03),)*13);p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));rows=[]
        for legacy in (False,True):
            r=ackland_analysis(current,2.3,legacy=legacy);rows.append(dict(patterns=r.patterns,histograms=r.histograms,inner_counts=r.inner_counts,outer_counts=r.outer_counts,reference_distances=r.reference_distances))
        return rows
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*13)),('body',dict(semiaxes=((.2,.3,.4),)*13,angular_momenta=((.01,.02,.03),)*13))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames];actual=[observables(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('Ackland observables after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),both_variants=True,exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    cases=[(name,s,cut) for (name,*_), (s,cut) in zip(PROTOTYPES,profiles())]+[('ico',ico(),2.3)]
    for (name,s,cut),strain,restricted,legacy in product(cases,(-.08,0.,.08),(False,True),(False,True)):records.append(compare(args,f'{name}-strain-{strain}-group-{restricted}-legacy-{legacy}',shear(s,strain),cut,restricted=restricted,legacy=legacy))
    for name,s,cut in cases[:3]:
        vacancy=replace(s,ids=tuple(s.ids[1:]),masses=s.masses[1:],positions=s.positions[1:],velocities=s.velocities[1:],types=s.types[1:],charges=s.charges[1:])
        for legacy in (False,True):records.append(compare(args,name+'-vacancy-'+str(legacy),vacancy,cut,legacy=legacy))
    for (name,*_), (s,cut) in zip(PROTOTYPES,profiles(True)):
        for strain,legacy in product((-.08,0.,.08),(False,True)):records.append(compare(args,f'primitive-{name}-{strain}-{legacy}',shear(s,strain),cut,images=True,legacy=legacy))
    for legacy,cut in product((False,True),(.5,1.3,1.6,2.1,2.8)):
        s=replace(crystal(),types=tuple(1+i%3 for i in crystal().ids));records.append(compare(args,f'mixed-types-cut-{cut}-{legacy}',s,cut,legacy=legacy,images=cut>min(s.cell.lengths)/2))
    for legacy in (False,True):
        s=replace(ico(),positions=((5.,)*3,)*13);records.append(compare(args,'coincident-'+str(legacy),s,2.3,legacy=legacy))
        for count in (1,2,5,6):
            s=State(range(count),(1.,)*count,tuple((1.+i,1.,1.) for i in range(count)),((0.,)*3,)*count,Cell((20.,)*3));records.append(compare(args,f'undercoordinated-{count}-{legacy}',s,8.,legacy=legacy))
    # An open central FCC shell, with representable coordinates but zero
    # source squared distances. Native normalizes lengths before squaring.
    vectors=tuple(tuple(v[(k+axis)%3] for k in range(3)) for axis in range(3) for v in ((0.,1.,1.),(0.,1.,-1.),(0.,-1.,1.),(0.,-1.,-1.)))
    points=((0.,)*3,)+vectors;scale=1e-200;s=State(range(13),(1.,)*13,tuple(tuple((v+2)*scale for v in row) for row in points),((0.,)*3,)*13,Cell((1.,)*3,periodic=(False,)*3));audit=compare(args,'audit-square-underflow',s,2.1*scale,audit=True)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=[audit],independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
