"""Projected hexatic order against source, angle sums and planar lattices."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,hypot,isfinite,sin
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,SpecialBonds,hexatic_order
from benchmarks.structure import write_data
from tests.test_structure import cluster,brute_neighbors
from tests.test_hexatic import triangular,oracle


def compare(args,label,s,cutoff,degree,neighbors=None,dimension=3,restricted=False,weights='all',images=False,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);ids=s.ids[::2] if restricted else None;special=SpecialBonds(tuple(zip(s.ids[:-1],s.ids[1:])),lj=(0.,)*3 if weights=='excluded' else (.2,.4,.6),coul=(0.,)*3) if weights!='all' else None;write_data(root/'system.data',s,special,dimension)
    lines=['units lj',f'dimension {dimension}','atom_style full','boundary '+' '.join('p' if value or dimension==2 and axis==2 else 'f' for axis,value in enumerate(s.cell.periodic)),'read_data system.data',f'pair_style zero {cutoff}','pair_coeff * *',f'neighbor {cutoff*.1:.17g} nsq']
    if special:
        lines+=['special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))]
        if special.bonds:lines+=['bond_style harmonic','bond_coeff * 0 1']
    else:lines+=['special_bonds lj/coul 1 1 1']
    lines+=['group centers id '+' '.join(str(s.ids.index(pid)+1) for pid in ids)] if restricted else ['group centers union all']
    lines += [f'compute hh centers hexorder/atom cutoff {cutoff} degree {degree} nnn '+('NULL' if neighbors is None else str(neighbors)),'dump output all custom 1 dump id c_hh[1] c_hh[2]','dump_modify output sort id format float %.17g','thermo_style custom step','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[index+1:index+1+len(s.ids)]]))
    if audit:
        if np.all(np.isfinite(frames[0][:,1:])):raise AssertionError('expected undefined source projected direction')
        try:hexatic_order(s,cutoff,degree=degree,neighbors=neighbors)
        except ValueError as exc:error=str(exc)
        else:raise AssertionError('undefined native projected direction must fail clearly')
        return dict(case=label,source_nonfinite=True,native_error=error)
    native=hexatic_order(s,cutoff,degree=degree,neighbors=neighbors,ids=ids,special_bonds=special,images=images);error=max(float(np.max(abs(frame[:,1:]-np.array(native.rows)))) for frame in frames)
    if not isfinite(error) or error>3e-13:raise AssertionError((label,error))
    (root/'native.json').write_text(json.dumps(dict(ids=native.ids,rows=native.rows,neighbor_counts=native.neighbor_counts),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),degree=degree,dimension=dimension,complete_images=images,max_component_error=error);print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for dimension,degree,neighbors in product((2,3),(0,1,2,4,6,12,31),(None,3)):
        s=cluster()
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),cell=Cell((8.,9.,1.),(.3,0.,0.),(True,True,False)))
        stars=brute_neighbors(s,2.8);actual=hexatic_order(s,2.8,degree=degree,neighbors=neighbors)
        for index,(value,star) in enumerate(zip(actual.values,stars)):
            error=abs(value-oracle(star,degree,neighbors))
            if error>8e-15:raise AssertionError(('independent angle sum',dimension,degree,neighbors,index,error))
            records.append(dict(dimension=dimension,degree=degree,neighbors=neighbors,atom=index,max_complex_error=error))
    s=triangular();a=hexatic_order(s,1.1)
    if max(abs(z-1) for z in a.values)>2e-15:raise AssertionError('analytic triangular order')
    records.append(dict(case='triangular-crystal',magnitude=1.,max_complex_error=max(abs(z-1) for z in a.values)))
    positions=tuple((float(i),float(j),0.) for i,j in product(range(4),repeat=2));s=State(range(16),(1.,)*16,positions,((0.,)*3,)*16,Cell((4.,4.,1.),periodic=(True,True,False)));a=hexatic_order(s,1.1,degree=4,neighbors=4)
    if a.values!=(1.+0.j,)*16:raise AssertionError('analytic square order')
    records.append(dict(case='square-crystal',magnitude=1.,max_complex_error=0.))
    s=replace(cluster(),cell=None);a=hexatic_order(s,2.8,neighbors=None)
    for scale in (1e-200,1e-160,1e200):
        t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));b=hexatic_order(t,2.8*scale,neighbors=None);error=max(abs(x-y) for x,y in zip(a.values,b.values))
        if error>2e-15:raise AssertionError('hexatic length-unit covariance')
        records.append(dict(scale=scale,max_complex_error=error))
    angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);b=hexatic_order(replace(s,positions=tuple(rotate(row) for row in s.positions)),2.8,neighbors=None);phase=complex(cos(6*angle),sin(6*angle));error=max(abs(y-x*phase) for x,y in zip(a.values,b.values))
    if error>2e-15:raise AssertionError('hexatic rotation phase covariance')
    records.append(dict(case='rotation-phase',angle=angle,max_complex_error=error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(cluster(),cell=Cell((8.,9.,10.)),velocities=((.01,.02,.03),)*5);p=NMPair(epsilon=.03);records=[]
    def analyze(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return hexatic_order(current,2.4,neighbors=None).rows
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[analyze(f) for f in frames];actual=[analyze(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('hexatic order after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for dimension,tilted,restricted,weights,degree,neighbors in product((2,3),(False,True),(False,True),('all','excluded','fractional'),(0,1,4,6,12),(None,3)):
        s=cluster()
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),cell=Cell((8.,9.,1.),(.3,0.,0.) if tilted else (0.,)*3,(True,True,False)))
        elif not tilted:s=replace(s,cell=Cell(s.cell.lengths))
        label=f'cluster-{dimension}-{tilted}-{restricted}-{weights}-n-{degree}-nearest-{neighbors}';records.append(compare(args,label,s,2.8,degree,neighbors,dimension,restricted,weights))
    for cells,degree in product((1,3),(0,6)):
        s=triangular(cells);records.append(compare(args,f'triangular-{cells}-{degree}',s,1.1,degree,6,dimension=2,images=cells==1))
    for tilt,degree in product((False,True),(4,6)):
        s=State((0,),(1.,),((.2,.3,0.),),((0.,)*3,),Cell((1.,1.,1.),(.2,0.,0.) if tilt else (0.,)*3,(True,True,False)));records.append(compare(args,f'square-primitive-{tilt}-{degree}',s,1.1,degree,4,dimension=2,images=True))
    s=State((0,1),(1.,)*2,((1.,1.,1.),(1.,1.,2.)),((0.,)*3,)*2,Cell((8.,)*3));audits=[compare(args,'audit-zero-projection',s,1.5,6,audit=True)];records.append(compare(args,'zero-projection-degree-zero',s,1.5,0))
    records.append(compare(args,'zero-neighbor-count-alias',cluster(),2.8,6,neighbors=0))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records))),flush=True)


if __name__=='__main__':main()
