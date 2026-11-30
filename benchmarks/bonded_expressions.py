"""Source Lepton bonded expressions, coordinate conventions and continuation."""

import argparse
from dataclasses import replace
import json
from math import cos,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import ExpressionBonds,ExpressionAngles,ExpressionDihedrals,NoseHoover,IsotropicNPT,Langevin,Cell,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_bonded_expressions import models,SCHEMAS,write_data
from tests.test_dihedral_models import system


def compare(args,m,label='full',bath='nve',state=None,steps=16):
    name=type(m).__name__+'-'+label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system() if state is None else state;kind,token,native=SCHEMAS[type(m)];data=root/'molecule.data';write_data(data,m,s,compact=True)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    mode=' no_offset' if kind!='Dihedrals' and not m.auto_offset else ''
    dt=.0005
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],dt,steps,
        data_file=data,pre_commands=(token+'_style lepton'+mode,),fixes=fixes,record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    rows=[];bond,angle,torsion=models()
    for phi in (-2.4,-.7,.4,1.2,2.6):
        s=system(phi);positive=phi+2*pi if phi<0 else phi
        energies=(3*(.4*.1**2+.2*.1**3),2*(.4*(pi/2-1.1)**2+.2*(1-cos(2*(pi/2-1.1)))),
            .3*(1+cos(2*positive-.4))+.1*sin(positive)+.2*positive)
        errors=[abs(evaluate(s,(m,)).energy-energy) for m,energy in zip((bond,angle,torsion),energies)]
        derivative=-.6*sin(2*positive-.4)+.1*cos(positive)+.2;actual=evaluate(s,(torsion,))
        work=-actual.forces[3][1]*sin(phi)+actual.forces[3][2]*cos(phi)
        error=max(*errors,abs(work+derivative))
        if error>2e-15:raise AssertionError(('independent expression coordinates',phi,error))
        rows.append(dict(signed_phi=phi,source_phi=positive,energies=energies,torsion_derivative=derivative,max_error=error))
    return rows


def native_runs(args):
    records=[];refinement=[];s=system()
    for m in models():
        name=type(m).__name__
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('bonded expression refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for original in models():
        for offset in ((True,False) if type(original) is not ExpressionDihedrals else (False,)):
            m=replace(original,auto_offset=offset) if type(original) is not ExpressionDihedrals else original
            label='offset-'+str(offset)
            for bath in ('nve','nvt','npt'):rows.append(compare(args,m,label,bath))
            if type(m) is ExpressionDihedrals:
                for phi in (-2.4,-.7,.4,1.2,2.6):rows.append(compare(args,m,label+'-phi-'+str(phi),state=system(phi),steps=0))
            else:
                for coordinate in ((.6,1.1,1.8) if type(m) is ExpressionBonds else (.3,1.2,2.7)):
                    s=system();x=list(s.positions);origin=x[1]
                    x[0]=tuple(origin[a]+((coordinate if a==0 else 0.) if type(m) is ExpressionBonds else
                        (cos(coordinate) if a==0 else sin(coordinate) if a==1 else 0.)) for a in range(3))
                    rows.append(compare(args,m,label+'-coordinate-'+str(coordinate),state=replace(s,positions=x),steps=0))
    p=replace(models()[0],coefficients=((1,.9,'k*r^2+.2*r^3+4'),),parameters=(('k',.4),))
    for bath in ('nve','nvt','npt'):rows.append(compare(args,p,'named-parameter',bath))
    for p in (replace(models()[0],coefficients=((1,-1.,'log(r)'),),auto_offset=False),
            replace(models()[1],coefficients=((1,-.5,'theta^2+.2'),),auto_offset=False)):
        for bath in ('nve','nvt','npt'):rows.append(compare(args,p,'negative-coordinate-origin',bath))
    ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(v['exact_restart'] for v in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
