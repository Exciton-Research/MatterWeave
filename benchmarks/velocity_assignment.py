"""Source constant/variable velocity assignment and clamped ramp controls."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,set_velocities,assign_velocities,ramp_velocities
from matterweave.velocity_initialization import _position
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from tests.test_velocity_assignment import closed_ramp


def compare(args,label,s,operation,*,ids=None,lattice=None,add=False,dimension=3,mask=(1,1,1),a='x',b='y',audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if lattice is not None:commands += ['lattice '+('sq' if dimension==2 else 'sc')+' 1 spacing '+' '.join(map(str,lattice))]
    options=dict(ids=ids,add=add,dimension=dimension);units='lattice' if lattice is not None else 'box'
    if operation=='constant':
        row=tuple(v if enabled else None for v,enabled in zip((.125,-.25,.375 if dimension==3 else 0.),mask));action='set '+' '.join('NULL' if v is None else str(v) for v in row);native=set_velocities(s,row,lattice=lattice,**options)
    elif operation=='field':
        commands += ['variable ax atom vy+.125*id','variable ay atom vx-.0625*y','variable az atom vz+.03125*x'];action='set '+' '.join('v_a'+axis if enabled else 'NULL' for axis,enabled in zip('xyz',mask));rows=[]
        for i,(vx,vy,vz) in enumerate(s.velocities):
            x,y,z=_position(s,i,True);rows.append(tuple(v if enabled else None for v,enabled in zip((vy+.125*(i+1),vx-.0625*y,vz+.03125*x),mask)))
        native=assign_velocities(s,rows,**options)
    else:
        bounds=(-1e308,1e308) if audit else (-.25,.5);coordinate_bounds=(1.,3.) if audit else (1.,4.);action=f'ramp v{a} {bounds[0]} {bounds[1]} {b} {coordinate_bounds[0]} {coordinate_bounds[1]}';native=ramp_velocities(s,a,bounds,b,coordinate_bounds,lattice=lattice,**options)
    spin=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';columns=' id xu yu zu vx vy vz'+spin+' modify sort id format float %.17g';commands += ['thermo_style custom step','run 0','write_dump all custom before.dump'+columns,'velocity selected '+action+' units '+units+' sum '+('yes' if add else 'no'),'run 0','write_dump all custom after.dump'+columns];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    frames=[]
    for name in ('before.dump','after.dump'):
        lines=(root/name).read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS'));frames.append(np.array([list(map(float,row.split())) for row in lines[start+1:start+1+len(s.ids)]]))
    if not np.array_equal(frames[0][:,1:4],frames[1][:,1:4]) or not np.array_equal(frames[0][:,7:],frames[1][:,7:]):raise AssertionError('velocity assignment changed coordinates or spin')
    record=dict(case=label,frames=1)
    if audit:
        if np.all(np.isfinite(frames[1][:,4:7])):raise AssertionError('expected source ramp endpoint subtraction overflow')
        if not all(np.isfinite(native.velocities).flat):raise AssertionError('finite native ramp')
        record.update(reason='source subtracts opposite large ramp endpoints before interpolation',native_finite=True)
    else:
        error=float(np.max(abs(frames[1][:,4:7]-native.velocities)))
        if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,frames,native))
        record['max_velocity_error']=error
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[[v if np.isfinite(v) else str(v) for v in row] for row in frame] for frame in frames],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=State(range(5),(1.,)*5,tuple((0.,v,0.) for v in (-1.,0.,1.,2.,3.)),((1.,2.,3.),)*5)
    for bounds,coordinates,add in product(((-2.,4.),(4.,-2.),(-1e308,1e308)),((0.,2.),(2.,0.)),(False,True)):
        actual=ramp_velocities(s,'x',bounds,'y',coordinates,add=add);expected=tuple(closed_ramp(row[1],*bounds,*coordinates) for row in s.positions);expected=tuple(v+1 if add else v for v in expected);error=max(abs(a[0]-b)/max(1.,abs(b)) for a,b in zip(actual.velocities,expected))
        if error>3e-16:raise AssertionError('100-digit ramp assignment')
        records.append(dict(case='100-digit-ramp',bounds=bounds,coordinates=coordinates,add=add,max_scaled_error=error))
    for add in (False,True):
        out=set_velocities(s,(.5,None,-.25),ids=(0,3),add=add,lattice=(2.,3.,4.));expected=tuple((row[0]+1 if add else 1.,row[1],row[2]-1 if add else -1.) if i in (0,3) else row for i,row in enumerate(s.velocities))
        if out.velocities!=expected:raise AssertionError('closed NULL/lattice assignment')
        records.append(dict(case='closed-constant-assignment',add=add,exact=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,group,lattice,add,operation in product(('point','sphere','body','mixed'),('all','half','empty'),(None,(2.,3.,4.)),(False,True),('constant','field','ramp')):
        s=shaped(base,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{group}-{lattice}-{add}-{operation}',s,operation,ids=ids,lattice=lattice,add=add))
    for mask,lattice,add,operation in product(product((0,1),repeat=3),(None,(2.,3.,4.)),(False,True),('constant','field')):records.append(compare(args,f'masks-{mask}-{lattice}-{add}-{operation}',base,operation,mask=mask,lattice=lattice,add=add))
    for a,b,lattice,add in product('xyz','xyz',(None,(2.,3.,4.)),(False,True)):records.append(compare(args,f'axes-{a}-{b}-{lattice}-{add}',base,'ramp',a=a,b=b,lattice=lattice,add=add))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,lattice,add,operation in product(('point','sphere','body','mixed'),('all','half','empty'),(None,(2.,3.,4.)),(False,True),('constant','field','ramp')):
        s=shaped(planar,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'planar-{shape}-{group}-{lattice}-{add}-{operation}',s,operation,ids=ids,lattice=lattice,add=add,dimension=2,mask=(1,1,0)))
    unwrapped=replace(base,positions=tuple(tuple(a+b for a,b in zip(row,base.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(base.positions)))
    for operation,add in product(('field','ramp'),(False,True)):records.append(compare(args,f'unwrapped-{operation}-{add}',unwrapped,operation,add=add))
    audits=[compare(args,'audit-opposite-endpoint-overflow',base,'ramp',audit=True)];result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']))),flush=True)


if __name__=='__main__':main()
