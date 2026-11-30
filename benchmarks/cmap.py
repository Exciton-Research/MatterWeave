"""Unchanged CHARMM CMAP files: source dynamics, seams, analytic maps and restart."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import pi,sin,cos
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import CMAP,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference,write_data
from benchmarks.charge_dynamics import continuation
from tests.test_cmap import system,model,grid,write_map,function


TIME=48.88821291
PRESSURE=68568.415
KB=.0019872067


def compare(args,name,state,coefficient,label,*,bath='nve',steps=20,reverse=False,double=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(coefficient,root/'coeff.cmap')
    state=replace(state,types=(1,2,3,4,5))
    source=replace(state,velocities=tuple(tuple(v/TIME for v in row) for row in state.velocities))
    data=root/'five.data';write_data(data,source,{})
    ids=(4,3,2,1,0) if reverse else (0,1,2,3,4)
    groups=((*ids,label),)+(((4,3,2,1,0,5),) if double else ())
    text=data.read_text().replace('5 atoms\n',f'5 atoms\n{len(groups)} crossterms\n',1)
    data.write_text(text+'\nCMAP\n\n'+'\n'.join(str(k+1)+' '+str(row[-1])+' '+
        ' '.join(str(v+1) for v in row[:5]) for k,row in enumerate(groups))+'\n')
    fixes=[];options={}
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate',f'fix bath all nvt temp {.1/KB:.17g} {.1/KB:.17g} {.3*TIME:.17g} tchain 3',
            'fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate',f'fix bath all npt temp {.1/KB:.17g} {.1/KB:.17g} {.3*TIME:.17g} '+
            f'iso {.001*PRESSURE:.17g} {.001*PRESSURE:.17g} {TIME:.17g} mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt=.0005
    rows,atoms,cells=reference(root,args.lmp,source,{},['pair_style zero 4','pair_coeff * *'],dt*TIME,steps,
        units='real',data_file=data,pre_commands=('fix correction all cmap coeff.cmap',),
        read_data_options=('fix','correction','crossterms','CMAP'),fixes=fixes,record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    m=CMAP.from_file(coefficient,crossterms=groups)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
        types=state.types,potentials=(m,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for frame,t,a,cell in zip(frames,rows,atoms,cells):
        current=frame.settings.cell or Cell(frame.settings.box)
        errors=np.maximum(errors,[np.max(abs(frame.positions-a[:,1:4])),np.max(abs(frame.velocities-a[:,4:7]*TIME)),
            np.max(abs(frame.forces-a[:,7:10])),abs(frame.potential_energy-t[1]),abs(frame.kinetic_energy-t[2]),
            np.max(abs(np.asarray(frame.pressure_tensor)-t[5:11]/PRESSURE)),
            np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>5e-10:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,map_type=label,bath=bath,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def analytic(args):
    m=model();nodes=0.;slopes=0.;interpolation=0.
    for i,j in product(range(24),repeat=2):
        phi,psi=i*pi/12-pi,j*pi/12-pi
        value,dx,dy=m.surface(1,phi,psi)
        nodes=max(nodes,abs(value-function(phi,psi)))
        slopes=max(slopes,abs(dx-(-sin(phi)+.2*cos(phi)*cos(psi))),abs(dy-(.3*cos(psi)-.2*sin(phi)*sin(psi))))
    for i,j in product(range(24),repeat=2):
        phi,psi=(i+.37)*pi/12-pi,(j+.61)*pi/12-pi
        interpolation=max(interpolation,abs(m.surface(1,phi,psi)[0]-function(phi,psi)))
    if nodes>4e-15 or slopes>4e-5 or interpolation>3e-5:raise AssertionError(('CMAP analytic surface',nodes,slopes,interpolation))
    return dict(nodes=576,interior_samples=576,max_node_energy_error=nodes,max_analytic_nodal_derivative_error=slopes,
        max_interpolated_energy_error=interpolation)


def refinements(args):
    s=system();rows=[]
    for name,m in (('synthetic',model()),('charmm36',CMAP.from_file(args.potentials/'charmm36.cmap',crossterms=((0,1,2,3,4,1),)))):
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(m,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(v-energies[0]) for v in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('CMAP refinement',name,drifts,ratios))
        rows.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return rows


def ensembles(args):
    s=system();results=[]
    for name,m in (('synthetic',model()),('charmm36',CMAP.from_file(args.potentials/'charmm36.cmap',crossterms=((0,1,2,3,4,1),)))):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*5)),
                ('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(m,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{name}-{kind}-{bath}.npz',frames)
                results.append(dict(model=name,kind=kind,bath=bath,exact_restart=True))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[];hashes={}
    for name in ('charmm22','charmm36'):
        path=args.potentials/(name+'.cmap');hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for label,bath in product(range(1,7),('nve','nvt','npt')):
            rows.append(compare(args,f'{name}-{label}-{bath}',system(),path,label,bath=bath))
        for label,(phi,psi) in product(range(1,7),((-pi+.001,pi-.002),(0.,0.),(1.4,-2.3),(2.8,2.9))):
            rows.append(compare(args,f'{name}-{label}-angles-{phi:.5f}-{psi:.5f}',system(phi,psi),path,label,steps=0))
    synthetic=args.out/'synthetic.cmap';write_map(synthetic)
    for bath in ('nve','nvt','npt'):
        rows.append(compare(args,'synthetic-'+bath,system(),synthetic,1,bath=bath))
    rows.append(compare(args,'reversed-chain',system(),synthetic,1,reverse=True))
    s=system();wrapped=replace(s,positions=tuple(tuple(x+(16 if i%2 else -16) for x in row) for i,row in enumerate(s.positions)))
    rows.append(compare(args,'periodic-chain',wrapped,synthetic,1))
    rows.append(compare(args,'overlapping-corrections',system(),args.potentials/'charmm36.cmap',1,double=True))
    rows.append(compare(args,'disabled-correction',system(),args.potentials/'charmm36.cmap',0))
    native=ensembles(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_file_sha256=hashes,source_controls=rows,analytic=analytic(args),refinement=refinements(args),
        native_ensembles=native,exact_continuations=len(native)+sum(r['exact_restart'] for r in rows))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
