"""Particle, region and local reductions against source and exact binary fractions."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import hypot,ulp
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import (Cell,BlockRegion,SphereRegion,MovingRegion,OpenRegion,
    particle_reduce,reduce_values)
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_correlations import source_rows
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.native_physics import write_data as write_full
from benchmarks.velocity_initialization import binary_system
from tests.test_reductions import MODES,literal


DATA=((.1,-3.,4.),(-.2,4.,2.),(.3,-5.,1.),(-.4,6.,3.))
MATCHED=tuple(mode for mode in MODES if mode!='minabs')
REGIONS=(None,BlockRegion((2.,4.,2.,3.,1.,4.)),SphereRegion((3.,3.,2.),1.5))


def run(args,root,commands,width):
    (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((root.name,(completed.stdout+completed.stderr)[-2500:]))
    return source_rows(completed.stdout,width)


def empty_source(mode,width):return (1e20 if mode=='min' else -1e20 if mode=='max' else 0.,)*width


def compare(args,name,s,data,mode,*,ids=None,region=None,replacements=(),dimension=3,moving=False,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);chosen=s.ids if ids is None else ids;scalar=isinstance(data[0],(int,float,bool));matrix=tuple((float(v),) if scalar else v for v in data);width=len(matrix[0])
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if region is not None:commands += source_regions(region,dual=False)
    for k in range(width):commands += [f'variable field{k} atom '+'+'.join(f'({row[k]:.17g})*(id=={i})' for i,row in enumerate(matrix,1))]
    columns=' '.join(f'v_field{k}' for k in range(width));style='reduce' if region is None else 'reduce/region container';fields=['c_measure'] if width==1 else [f'c_measure[{k}]' for k in range(1,width+1)];commands += ['compute measure selected '+style+' '+mode+' '+columns+''.join(f' replace {a} {b}' for a,b in replacements),'thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run '+('4' if moving else '1')];rows=run(args,root,commands,width+1)
    if len(rows)!=(5 if moving else 2):raise AssertionError('source reduction frame count')
    records=[];error=0.
    for row in rows:
        result=particle_reduce(s,data,mode=mode,ids=ids,region=region,step=int(row[0]),replace=replacements);records.append(asdict(result));expected=result.row if result.count else empty_source(mode,width);observed=np.array(row[1:])
        if audit=='minabs':
            source_constant=1e20 if region is None else 0.
            if not result.count or not all(v==source_constant for v in observed) or result.row[0]==source_constant:raise AssertionError('source missing minabs accumulation branch')
        elif audit=='open':
            prediction=particle_reduce(s,data,mode=mode,ids=ids)
            if not np.array_equal(observed,prediction.row) or prediction.ids==result.ids:raise AssertionError('source open-region reduction selects all owners')
        elif audit:
            if audit in ('min-cap','max-cap'):
                if not all(v==(1e20 if audit=='min-cap' else -1e20) for v in observed):raise AssertionError('source fixed extrema cap')
            elif audit=='square-underflow':
                if observed[0]!=0. or result.row[0]!=2.**-1074:raise AssertionError('source square contributions underflow before accumulation')
            elif np.all(np.isfinite(observed)):raise AssertionError('expected source overflow before a finite reduction')
            if not all(np.isfinite(v) for v in result.row):raise AssertionError('native audited reduction must remain finite')
        else:
            error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(np.array(expected))))))
    if not np.isfinite(error) or error>2e-13:raise AssertionError((name,error,rows,records))
    (root/'native.json').write_text(json.dumps(records,indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');record=dict(case=name,frames=len(rows))
    if audit:record.update(reason=audit,source_values=[v if np.isfinite(v) else str(v) for v in rows[0][1:]],native_values=records[0]['row'])
    else:record['max_scaled_error']=error
    print(json.dumps(record),flush=True);return record


def local_compare(args,mode,replacements=()):
    name='local-'+mode+('-replace' if replacements else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=binary_system();bonds=((0,1),(0,2),(1,3));s=replace(s,types=tuple(range(1,len(s.ids)+1)));write_full(root/'system.data',s,dict(bonds=tuple((*edge,1) for edge in bonds)));commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1','neighbor .1 nsq','compute owners all property/local batom1 batom2','compute lengths all bond/local dist','compute measure all reduce '+mode+' c_owners[1] c_owners[2] c_lengths inputs local'+''.join(f' replace {a} {b}' for a,b in replacements),'thermo_style custom step c_measure[1] c_measure[2] c_measure[3]','thermo_modify norm no format float %.17g','thermo 1','run 1'];rows=run(args,root,commands,4);data=tuple((a+1,b+1,hypot(*s.displacement(a,b))) for a,b in bonds);result=reduce_values(data,mode=mode,replace=replacements);error=float(np.max(abs(np.array(rows)[:,1:]-result.row)/np.maximum(1.,abs(np.array(result.row)))))
    if len(rows)!=2 or not np.isfinite(error) or error>3e-15:raise AssertionError((name,error,rows,result))
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=error);print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(294)
    for case in range(12):
        values=tuple(rng.uniform(-3.,3.) for i in range(7))
        for mode in MODES:
            result=reduce_values(values,mode=mode);expected=literal(values,mode);error=abs(result.values-expected)
            if error>2*ulp(expected):raise AssertionError('exact binary-fraction reduction')
            records.append(dict(case=case,mode=mode,max_absolute_error=error,error_ulps=error/ulp(expected)))
    for mode in ('min','max'):
        rows=((10.,20.,.5),(11.,21.,.9),(12.,22.,.7));result=reduce_values(rows,mode=mode,replace=((1,3),(2,3)));expected=rows[0 if mode=='min' else 1]
        if result.values!=expected:raise AssertionError('closed replacement at extremum owner')
        records.append(dict(case='closed-extremum-owner',mode=mode,exact=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[];region=MovingRegion(BlockRegion((2.,3.1,0.,8.,0.,8.)),displacement=('.125*s',0.,0.))
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);return [asdict(particle_reduce(current,current.velocities,mode=mode,region=reg,replace=((1,3),(2,3)) if mode in ('min','max') else ())) for mode,reg in product(MODES,(None,region))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('particle reductions after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,number,mode in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),range(len(REGIONS)),MATCHED):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-region{number}-{mode}',s,DATA,mode,ids=None if group=='all' else s.ids[::2] if group=='half' else (),region=REGIONS[number]))
    for kind,group,number,mode in product(('scalar','boolean'),('all','half','empty'),range(len(REGIONS)),MATCHED):records.append(compare(args,f'{kind}-{group}-region{number}-{mode}',base,tuple(row[0] for row in DATA) if kind=='scalar' else (True,False,True,False),mode,ids=None if group=='all' else base.ids[::2] if group=='half' else (),region=REGIONS[number]))
    for shape,geometry,number,mode in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),range(len(REGIONS)),('min','max')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'replace-{shape}-{geometry}-region{number}-{mode}',shaped(s,shape),DATA,mode,region=REGIONS[number],replacements=((1,3),(2,3))))
    for mode in MATCHED:records.append(local_compare(args,mode))
    for mode in ('min','max'):records.append(local_compare(args,mode,((1,3),(2,3))))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for group,number,mode in product(('all','half','empty'),range(2),MATCHED):records.append(compare(args,f'planar-{group}-region{number}-{mode}',planar,DATA,mode,ids=None if group=='all' else planar.ids[::2] if group=='half' else (),region=REGIONS[number],dimension=2))
    moving=MovingRegion(REGIONS[1],displacement=('.125*s',0.,0.))
    for mode in ('ave','max'):records.append(compare(args,'moving-'+mode,base,DATA,mode,region=moving,moving=True))
    for region in (None,REGIONS[1]):audits.append(compare(args,'audit-minabs-'+str(region is not None),base,(.2,-.3,.4,-.5),'minabs',region=region,audit='minabs'))
    for name,values,mode in (('min-cap',(1e200,)*4,'min'),('max-cap',(-1e200,)*4,'max'),('sum-overflow',(1e308,1e308,-1e308,0.),'sum'),('mean-overflow',(1e308,)*4,'ave'),('square-overflow',(2e154,0.,0.,0.),'avesq'),('square-underflow',(2.**-538,)*4,'sumsq')):audits.append(compare(args,'audit-'+name,base,values,mode,audit=name))
    audits.append(compare(args,'audit-open-region',base,DATA,'sum',region=OpenRegion(REGIONS[1],(1,2)),audit='open'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
