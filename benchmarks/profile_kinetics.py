"""Spatially binned flow temperatures against source and literal moments."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import fsum,ulp
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,profile_kinetics,deformation_velocity_bias
from benchmarks.mass_rotation import write_data
from benchmarks.native_physics import write_data as write_full
from tests.test_profile_kinetics import system,oracle


GRIDS=((1,1,1),(2,1,1),(1,2,1),(1,1,2),(2,2,1),(1,2,2),(2,1,2),(2,2,2))


def compare(args,label,s,bins,flags,*,ids=None,extra=None,constraints=False,deform=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)))
    if constraints:
        topology=dict(bonds=tuple((i,i+1,1) for i in range(0,len(s.ids),2)));write_full(root/'system.data',s,topology);style='full'
    else:style=write_data(root/'system.data',s)
    selected=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in selected) if selected else 'group selected empty';active=tuple(k for k,n in enumerate(bins) if n>1) or (0,);bin_style=''.join('xyz'[k] for k in active);settings=' '.join(map(str,flags))+' '+bin_style+' '+' '.join(str(bins[k]) for k in active);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group];options=dict(ids=ids,streaming_axes=flags,extra_dof=extra,constraint_dof=len(s.ids)//2 if constraints else 0)
    if constraints:commands += ['bond_style harmonic','bond_coeff 1 0 1','fix locks all shake 1e-8 100 0 b 1']
    commands += ['compute tensor selected temp/profile '+settings+' out tensor']
    if extra is not None:commands += [f'compute_modify tensor extra/dof {extra}']
    if deform:
        if not any(s.cell.tilts):commands += ['change_box all triclinic']
        commands += ['fix shape all deform 1 x trate .01 y trate -.02 z trate .005 xy erate .003 xz erate -.001 yz erate .002 remap v units box','compute flow selected temp/deform temp tensor'];name='flow';lx,ly,lz=s.cell.lengths;rates=(.01*lx,-.02*ly,.005*lz,.003*ly,-.001*lz,.002*lz);options['bias']=deformation_velocity_bias(s,rates,origin_velocity=tuple(-.5*v for v in rates[:3]))
    else:
        commands += ['compute bins selected temp/profile '+settings+' out bin'];name='tensor'
        if extra is not None:commands += [f'compute_modify bins extra/dof {extra}']
    size=bins[0]*bins[1]*bins[2];fields=['c_'+name]+[f'c_{name}[{k}]' for k in range(1,7)]
    if not deform:fields += ['c_bins']+[f'c_bins[{k}][{col}]' for k in range(1,size+1) for col in (1,2)]
    commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run '+('0' if deform else '1')];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        values=line.split()
        if values and values[0]=='Step':reading=True
        elif values and values[0]=='Loop':reading=False
        elif reading and len(values)==len(fields)+1 and values[0] in ('0','1'):rows.append(tuple(map(float,values)))
    if len(rows)!=(1 if deform else 2):raise AssertionError('source profile frame count')
    result=profile_kinetics(s,bins,**options);expected=(result.temperature,*result.tensor)
    if not deform:expected += (result.temperature,)+tuple(value for row in result.array for value in row)
    error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(np.array(expected)))))
    if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,rows,result))
    if not deform and any(tuple(row[9::2])!=result.counts for row in rows):raise AssertionError('exact source profile bin counts')
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');record=dict(case=label,frames=len(rows),degrees_of_freedom=result.degrees_of_freedom,max_scaled_error=error);print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=system();bias=deformation_velocity_bias(s,(.1,-.04,.02,.03,-.01,.02))
    for bins,flags,ids,prefix in product(((2,1,1),(2,2,2)),((1,1,1),(1,0,1),(0,1,0),(0,0,0)),(None,s.ids[::2]),(None,bias)):
        expected=oracle(s,bins,flags,ids,prefix);r=profile_kinetics(s,bins,streaming_axes=flags,ids=ids,bias=prefix);error=max(abs(a-b) for a,b in zip(r.tensor+(r.temperature,)+r.bin_temperatures,expected[2]+(expected[3],)+expected[4]))
        if r.counts!=expected[0] or error>2e-17:raise AssertionError('100-digit profile moments')
        records.append(dict(case='100-digit',bins=bins,flags=flags,ids=ids,prefix=prefix is not None,max_absolute_error=error))
    for flags in ((1,1,1),(1,0,1),(0,1,0)):
        r=profile_kinetics(s,(2,2,2),streaming_axes=flags,extra_dof=.5,constraint_dof=2.);error=abs(fsum(d*t for d,t in zip(r.bin_degrees_of_freedom,r.bin_temperatures))-r.degrees_of_freedom*r.temperature)
        energy_error=abs(fsum(r.bin_energies)-r.energy)
        # Each bin energy and the global trace round independently. A one-ulp
        # discrepancy in their sum is allowed; tensor values are independently
        # checked against the 100-digit equations above.
        if error>2e-17 or energy_error>2*ulp(r.energy):raise AssertionError('occupied-bin thermal normalization')
        records.append(dict(case='occupied-bin-energy-identity',flags=flags,max_absolute_error=error,energy_identity_error=energy_error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system as four_sites
    s=replace(four_sites(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return [asdict(profile_kinetics(current,(2,1,1),streaming_axes=flags,bias=deformation_velocity_bias(current,(.1,-.04,.02,.03,-.01,.02)))) for flags in ((1,1,1),(1,0,0))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('profile fields after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];base=system()
    for geometry,group,bins,flags,extra in product(('orthogonal','skew','unwrapped'),('all','half','empty'),GRIDS,tuple(product((0,1),repeat=3)),(None,0.)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{geometry}-{group}-{bins}-{flags}-extra{extra}',s,bins,flags,ids=ids,extra=extra))
    for bins,flags in product(((2,1,1),(2,2,1)),((1,1,1),(1,0,0))):records.append(compare(args,f'shake-{bins}-{flags}',base,bins,flags,constraints=True))
    for bins,flags in product(((2,1,1),(2,2,1)),((1,1,1),(1,0,0))):records.append(compare(args,f'deform-{bins}-{flags}',base,bins,flags,deform=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
