"""Atom-plane polynomial impropers against source and independent geometry."""

import argparse
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import DistanceImpropers,SquaredDistanceImpropers,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_distance_impropers import models,plane_state
from tests.test_improper_models import system


def independent(s,p,central_last=False):
    lookup={pid:i for i,pid in enumerate(s.ids)};coefficients={r[0]:r[1:] for r in p.coefficients};energy=0.
    for *ids,label in p.impropers:
        if central_last:ids=ids[-1:]+ids[:-1]
        i,j,k,l=(lookup[pid] for pid in ids)
        a,b,c=[np.asarray(s.displacement(n,i)) for n in (j,k,l)]
        normal=np.cross(b-a,c-a);d=float(a@normal)/np.linalg.norm(normal)
        first,second=coefficients[label]
        energy+=first*(d*d-second)**2 if type(p) is SquaredDistanceImpropers else first*d*d+second*d**4
    return energy


def compare(args,name,s,p,bath='nve'):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    style='distance' if type(p) is DistanceImpropers else 'sqdistharm'
    lines=['pair_style zero 3.5','pair_coeff * *','improper_style '+style]
    active={row[-1] for row in p.impropers}
    lines+=['improper_coeff '+' '.join(format(v,'.17g') for v in row) for row in p.coefficients if row[0] in active]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 '+
            'fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt=.0005;steps=20
    rows,atoms,cells=reference(root,args.lmp,s,dict(impropers=p.impropers),lines,dt,steps,fixes=fixes,
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);analytic=0.
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
        analytic=max(analytic,abs(f.potential_energy-independent(replace(s,positions=f.positions,cell=current),p)))
    if max(errors)>3e-10 or analytic>3e-13:raise AssertionError(('distance improper source',name,errors,analytic))
    continuation(root/'restart.npz',frames)
    row=dict(case=name,source_style=style,bath=bath,frames=len(frames),exact_restart=True,analytic_energy_error=analytic,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(row),flush=True);return row


def analytic_stars():
    records=[]
    for h in (-1.2,-.4,0.,.4,1.2):
        s=plane_state(h)
        for cls,first,second in ((DistanceImpropers,.7,.2),(DistanceImpropers,-.3,.4),(SquaredDistanceImpropers,.7,.2)):
            p=cls(((0,1,2,3,1),),((1,first,second),));actual=evaluate(s,[p],virial=True)
            energy=first*(h*h-second)**2 if cls is SquaredDistanceImpropers else first*h*h+second*h**4
            slope=4*first*h*(h*h-second) if cls is SquaredDistanceImpropers else 2*first*h+4*second*h**3
            error=max(abs(actual.energy-energy),abs(actual.forces[0][2]+slope),abs(actual.virial[2]+h*slope))
            if error>8e-15:raise AssertionError('analytic atom-plane polynomial')
            records.append(dict(model=cls.__name__,height=h,energy=actual.energy,reference_energy=energy,
                center_force=actual.forces[0],reference_center_z=-slope,zz_virial=actual.virial[2],max_error=error))
    return records


def refinement_and_ensembles(args):
    s=replace(system(),types=(1,2,1,2,3),cell=Cell(system().cell.lengths));refinements=[];ensembles=[]
    for index,p in enumerate(models()):
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if any(not 3.5<v<4.5 for v in ratios):raise AssertionError(('distance refinement',index,drifts,ratios))
        refinements.append(dict(model=index,max_energy_drifts=drifts,refinement_ratios=ratios))
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*5)),
                ('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=[p],dt=.0005,steps=8,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{index}-{kind}-{bath}.npz',frames)
                ensembles.append(dict(model=index,kind=kind,bath=bath,exact_restart=True))
    return refinements,ensembles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);comparisons=[];group=((0,1,2,3,1),)
    definitions=[('distance-'+str(a),DistanceImpropers(group,((1,a,b),))) for a,b in ((.7,0.),(0.,.2),(-.3,.4))]
    definitions+=[('squared-'+str(t),SquaredDistanceImpropers(group,((1,.7,t),))) for t in (0.,.2,.8)]
    for name,cell in (('orthogonal',Cell((8.,9.,10.))),('triclinic',system().cell),
            ('partial',Cell((8.,9.,10.),(.4,0.,0.),(True,False,True))),('open',Cell((8.,9.,10.),periodic=(False,)*3))):
        s=replace(system(),cell=cell,types=(1,2,1,2,3))
        for label,p in definitions:comparisons.append(compare(args,name+'-'+label,s,p))
    s=replace(system(),cell=Cell(system().cell.lengths),types=(1,2,1,2,3))
    for index,p in enumerate(models()):
        for order in permutations((1,2,3)):
            q=replace(p,impropers=((0,*order,1),))
            comparisons.append(compare(args,f'permuted-{index}-'+''.join(map(str,order)),s,q))
        for bath in ('nvt','npt'):comparisons.append(compare(args,f'typed-{index}-{bath}',s,p,bath))
    # Pinned source sqdistharm uses the first atom, although the manual says
    # the fourth. Preserve both independent geometries in the audit record.
    audit_s=replace(plane_state(.4),positions=tuple(tuple(v+3 for v in row) for row in plane_state(.4).positions),cell=Cell((8.,)*3))
    p=SquaredDistanceImpropers(group,((1,.7,.2),))
    comparisons.append(compare(args,'sqdistharm-center-audit',audit_s,p))
    raw=json.loads((args.out/'sqdistharm-center-audit/thermo.json').read_text())[0][1]
    first,last=independent(audit_s,p),independent(audit_s,p,central_last=True)
    if abs(raw-first)>2e-15 or abs(raw-last)<1e-4:raise AssertionError('source center audit')
    refinements,ensembles=refinement_and_ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic_heights=analytic_stars(),energy_refinements=refinements,ensemble_continuations=ensembles,
        source_center_audit=dict(raw_source_energy=raw,first_center_energy=first,manual_fourth_center_energy=last),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial EXTRA-MOLECULE/YAFF',
        conventions='Both native styles preserve the pinned source first-atom center and literal '
        'distance-squared target parameter for sqdistharm. The sqdistharm manual instead claims a fourth-atom '
        'center and MOLECULE package; the implementation is in YAFF and its first-center geometry is '
        'audited independently. Distance uses K2*d^2+K4*d^4, including negative quadratic coefficients. '
        'Native planes use a coherent central image star, analytic normalized-plane derivatives and '
        'complete affine work. Undefined active planes are rejected; disabled terms skip geometry. '
        'Source trajectories use molecules whose minimum-image vectors are mutually consistent. '
        'All coefficient values and distance-squared targets retain source units without angle conversion.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
