"""Matched MM3 bonds, physical length units, independent quartics and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,MM3Bonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_mm3_bonds import model,system,write_data,decimal_radial


UNITS=(('lj',1.,1.),('real',1.,68568.415),('metal',1.,1602176.5),('si',1e-10,1.),('cgs',1e-8,1.),('electron',1.88972612,2.94210108e13))


def compare(args,label,p,bath='static',r=1.1,wound=False,units='lj',pressure_factor=1.):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=system();a=p.angstrom
    if units!='lj':
        s=replace(s,positions=tuple(tuple(v*a for v in row) for row in s.positions),cell=Cell(tuple(v*a for v in s.cell.lengths)),velocities=((0.,)*3,)*3)
    x=list(s.positions);x[0]=((2.+r+(10. if wound else 0.))*a,2*a,2*a);s=replace(s,positions=x);data=root/'molecule.data';write_data(data,p,s);options={};fixes=[f'neighbor {.3*a} bin']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes+=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes+=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},[f'pair_style zero {3.5*a}','pair_coeff * *'],.0001,steps,data_file=data,units=units,
        pre_commands=('bond_style mm3',),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,t,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-t[:,1:4]))/a,np.max(abs(f.velocities-t[:,4:7]))/a,np.max(abs(f.forces-t[:,7:10]))*a,
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11]/pressure_factor))*geometry.volume,np.max(abs(np.array(geometry.vectors)-cell.vectors))/a])
    if max(errors)>3e-10:raise AssertionError((root.name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    record=dict(case=root.name,units=units,angstrom=a,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position_in_angstrom','velocity_in_angstrom_per_time','force_times_angstrom','energy','kinetic','pressure_times_volume','cell_in_angstrom'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for length,k,ref,r in product((1.,1e-10,1.88972612,1e-150,1e150),(-.4,0.,.4),(-1.2,0.,1.2),(0.,.2,.8,1.1,1.2,1.7,2.6)):
        p=MM3Bonds(((0,1,1),),((1,k/(length*length),ref*length),),length);actual=p._terms[0].radial(r*length);expected=decimal_radial(p,r*length)
        error=max(abs(actual[0]-expected[0])/max(1.,abs(expected[0])),abs((actual[1]-expected[1])*length)/max(1.,abs(expected[1]*length)))
        if error>5e-14:raise AssertionError(('decimal quartic',length,k,ref,r,error))
        records.append(dict(angstrom=length,strength_scaled=k,reference_scaled=ref,distance_scaled=r,scaled_error=error))
    return records


def ensembles(args):
    records=[];refinement=[];s=system()
    for length in (.7,1.):
        p=model(length)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+str(length)+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',length,drifts,ratios))
        refinement.append(dict(angstrom=length,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def overlap_audit(args):
    root=args.out/'audit-overlap';root.mkdir(parents=True,exist_ok=True);p=model();s=system();x=list(s.positions);x[0]=x[1];s=replace(s,positions=x,velocities=((0.,)*3,)*3);data=root/'molecule.data';write_data(data,p,s)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,data_file=data,pre_commands=('bond_style mm3',))
    energy,force=decimal_radial(p,0.)
    try:evaluate(s,(p,))
    except ValueError:pass
    else:raise AssertionError('native must reject the overlapping nonstationary radial cusp')
    if abs(rows[0,1]-energy)>1e-13 or np.max(abs(atoms[0][:,7:10])):raise AssertionError('source overlap convention')
    return dict(source_energy=float(rows[0,1]),source_force=0.,one_sided_radial_force=force,native_rejects_cusp=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,k,ref in (('ordinary',.4,1.2),('negative-strength',-.4,1.2),('negative-reference',.4,-1.2),('zero-strength',0.,1.2),('zero-reference',.4,0.)):
        p=MM3Bonds(((0,1,1),),((1,k,ref),))
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for r in (.1,.8,1.1,1.2,1.3,1.7,2.6):rows.append(compare(args,label+'-scan-'+str(r),p,r=r))
        rows.append(compare(args,label+'-wound',p,wound=True))
    for units,length,factor in UNITS:
        p=MM3Bonds(((0,1,1),),((1,.4/(length*length),1.2*length),),length)
        for r in (.8,1.4):rows.append(compare(args,units+'-unit-'+str(r),p,r=r,units=units,pressure_factor=factor))
    native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),native_ensembles=native,refinement=refinement,overlap_audit=overlap_audit(args),exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
