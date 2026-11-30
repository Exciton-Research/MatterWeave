"""Group dipoles against source, charge-site geometry and independent moments."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,DipoleCut,dipole_moment
from benchmarks.native_physics import write_data as write_full
from tests.test_mofff import system
from tests.test_charge_sites import system as water_system,model as water_model,BONDS,WATERS
from tests.test_dipole_analysis import oracle


BODY=((1,.1,.2,.3),(2,.2,-.1,.3))


def write_dipoles(path,s,moments):
    lines=['Dipole analysis','',f'{len(s.ids)} atoms',f'{max(s.types)} atom types','']
    lines += [f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines+=[' '.join(format(v,'.17g') for v in s.cell.tilts)+' xy xz yz']
    lines+=['','Atoms # hybrid','']
    for i,(label,position,charge,mu) in enumerate(zip(s.types,s.positions,s.charges,moments),1):lines.append(' '.join(map(str,(i,label,*position,.4,1.,charge,*mu))))
    lines+=['','Velocities','']
    for i,velocity in enumerate(s.velocities,1):lines.append(' '.join(map(str,(i,*velocity,0.,0.,0.))))
    path.write_text('\n'.join(lines)+'\n')


def compare(args,label,s,*,center='mass',ids=None,moments=None,body=None,tip4p=None,audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);options=dict(center=center,ids=ids,dipoles=moments,body_dipoles=body,charge_sites=tip4p)
    if tip4p is not None:
        topology=dict(bonds=tuple((*row,1) for row in BONDS),angles=tuple((a,o,b,1) for o,a,b in WATERS));write_full(root/'system.data',s,topology);style='full';commands=['pair_style tip4p/cut 1 2 1 1 .15 4.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1','angle_style harmonic','angle_coeff 1 0 105','special_bonds lj/coul 0 0 0'];compute='dipole/tip4p'
    else:
        lab=DipoleCut(3.,body).space_dipoles(s) if body is not None else moments if moments is not None else ((0.,)*3,)*len(s.ids);write_dipoles(root/'system.data',s,lab);style='hybrid sphere dipole';commands=['pair_style zero 1','pair_coeff * *'];compute='dipole'
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';deck=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data']
    if tip4p is None:deck += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    deck += [*commands,'neighbor .1 nsq',group,f'compute moment selected {compute} {center}','thermo_style custom step c_moment c_moment[1] c_moment[2] c_moment[3]','thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(deck)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        fields=line.split()
        if fields and fields[0]=='Step':reading=True
        elif fields and fields[0]=='Loop':reading=False
        elif reading and len(fields)==5 and fields[0] in ('0','1'):rows.append(tuple(map(float,fields)))
    if len(rows)!=2:raise AssertionError('expected two source dipole frames')
    result=dipole_moment(s,**options);expected=np.array((result.magnitude,*result.vector));error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))));record=dict(case=label,frames=len(rows))
    if audit:
        record.update(reason=audit,source_values=[str(v) if not np.isfinite(v) else v for v in rows[0][1:]],native_values=expected.tolist())
        if audit=='translated charged cancellation':
            reference=oracle(s,ids,center,moments);native_error=max(abs(a-b) for a,b in zip(result.vector,reference));source_error=max(abs(a-b) for a,b in zip(rows[0][2:],reference))
            if native_error>3e-16 or source_error<1e-3:raise AssertionError('charged cancellation audit')
            record.update(native_error=native_error,source_error=source_error)
        elif rows[0][1]==result.magnitude:raise AssertionError('expected source squared-norm range loss')
    else:
        if not np.isfinite(error) or error>3e-13:raise AssertionError((label,error,rows,result))
        record['max_scaled_error']=error
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[str(v) if not np.isfinite(v) else v for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(913);records=[]
    for case in range(20):
        s=State(range(7),tuple(rng.uniform(.5,3) for i in range(7)),tuple(tuple(rng.uniform(-3,3) for k in range(3)) for i in range(7)),((0.,)*3,)*7,charges=tuple(rng.uniform(-1,1) for i in range(7)));moments=tuple(tuple(rng.uniform(-.3,.3) for k in range(3)) for i in range(7))
        for center,ids in product(('mass','geometry'),(None,(0,2,5))):
            result=dipole_moment(s,ids=ids,center=center,dipoles=moments);expected=oracle(s,ids,center,moments);error=max(abs(a-b) for a,b in zip(result.vector,expected))
            if error>2e-15:raise AssertionError('100-digit dipole moment')
            records.append(dict(case=case,center=center,ids=ids,max_absolute_error=error))
    for length,charge in ((1e-200,1e200),(1e200,1e-200),(1e-200,1.),(1e200,1.)):
        s=State((0,1),(1.,1.),((0.,)*3,(length,length,length)),((0.,)*3,)*2,charges=(charge,-charge));result=dipole_moment(s);expected=-length*charge;error=max(abs(value/expected-1) for value in result.vector)
        if error>3e-16:raise AssertionError('closed charge separation with unit changes')
        records.append(dict(case='closed-charge-pair',length_scale=length,charge_scale=charge,relative_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(dipole_moment(current,ids=ids,center=center,body_dipoles=BODY if current.semiaxes is not None else None)) for center,ids in product(('mass','geometry'),(None,(0,2)))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('dipole analysis after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];base=replace(system(),masses=(1.,2.,3.,4.),charges=(.3,-.2,.1,.4));moments=((.1,.2,.3),(-.2,.3,.1),(.3,-.1,.2),(.2,.1,-.3))
    for geometry,charge_mode,intrinsic,center,group in product(('orthogonal','skew','unwrapped'),('neutral','charged','none'),('none','laboratory','body'),('mass','geometry'),('all','half','single','empty')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        if charge_mode=='neutral':s=replace(s,charges=(.3,-.2,.1,-.2))
        elif charge_mode=='none':s=replace(s,charges=(0.,)*4)
        if intrinsic=='body':s=replace(s,semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),(.5,.5,.5,.5),(0.,0.,0.,1.),(.5,-.5,.5,-.5)))
        ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,'-'.join((geometry,charge_mode,intrinsic,center,group)),s,center=center,ids=ids,moments=moments if intrinsic=='laboratory' else None,body=BODY if intrinsic=='body' else None))
    for geometry,center,group in product(('orthogonal','skew','unwrapped'),('mass','geometry'),('all','oxygen','charged','empty')):
        s=water_system()
        if geometry!='orthogonal':s=replace(s,cell=Cell((12.,)*3,(1.,-.5,.8)))
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        ids=None if group=='all' else (0,) if group=='oxygen' else (0,3,6) if group=='charged' else ();records.append(compare(args,'tip4p-'+geometry+'-'+center+'-'+group,s,center=center,ids=ids,tip4p=water_model()))
    for scale in (1e-200,1e200):audits.append(compare(args,'audit-norm-'+str(scale),replace(base,charges=(0.,)*4),moments=((scale,scale,scale),)+((0.,)*3,)*3,audit='squared norm range loss'))
    translated=State(range(3),(1.,2.,1.),tuple(tuple(v+2.**45 for v in row) for row in ((0.,1.,2.),(2.,3.,4.),(4.,1.,0.))),((0.,)*3,)*3,Cell((2.**48,)*3),charges=(.5,.25,-.125))
    audits.append(compare(args,'audit-charged-translation',translated,center='geometry',audit='translated charged cancellation'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
