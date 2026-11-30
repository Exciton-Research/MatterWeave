"""Unchanged DRUDE Thole overlays, explicit core fractions and inherited bonds."""

import argparse
from dataclasses import replace
import json
from math import exp,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (AxisNPT,Cell,Coulomb,DrudeSpecialBonds,NoseHoover,SpecialBonds,
    TholeCorrection,TypedBonds,evaluate)
from matterweave.array_md import periodic_md
from matterweave.native import split_potentials
from benchmarks.native_physics import reference
from benchmarks.neural_network import continuation
from tests.test_drude import system,model


def compare(args,name,s,p,*,bare=True,bath='nve',steps=0):
    if bath == 'npt':
        s = replace(s,cell=Cell(s.cell.lengths))
    bonds = TypedBonds(tuple((*row,1) for row in p.pairs)+tuple((*row,2) for row in p.special_bonds.bonds),
        ((1,4.,0.),(2,0.,0.)))
    terms = [p,bonds]
    special = p.special_bonds
    commands = ['fix roles all drude C D N','bond_style harmonic','bond_coeff 1 2. 0.']
    if special.bonds:
        commands.append('bond_coeff 2 0. 0.')
    if bare:
        terms.append(Coulomb(p.cutoff,dielectric=p.dielectric,special_bonds=special))
        commands += [f'pair_style hybrid/overlay coul/cut {p.cutoff} thole {p.damping} {p.cutoff}',
                     'pair_coeff * * coul/cut','pair_coeff * * thole 1.']
        prefix = ' thole'
    else:
        commands += [f'pair_style thole {p.damping} {p.cutoff}','pair_coeff * * 1.']
        prefix = ''
    commands.append(f'dielectric {p.dielectric}')
    for index,(a,b,alpha,damping,cutoff,scale) in enumerate(p.coefficients):
        commands.append(f'pair_coeff {a} {b}{prefix} {alpha:.17g} {damping:.17g} {cutoff:.17g}')
        if scale != 1.:
            commands += [f'variable scale{index} equal {scale:.17g}',
                         f'fix scale{index} all adapt 0 pair thole scale {a} {b} v_scale{index}']
    fixes,kwargs = [],{}
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(.1,.3,tchain=3)
        fixes = ['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate','fix bath all npt temp .1 .1 .3 x .001 .001 1 y .001 .001 1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt = .0001
    topology = {'bonds':bonds.bonds}
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,topology,commands,dt,steps,fixes=fixes,
            special='special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul)),
            record_cells=True,independent_thermo=True,read_data_options=('extra/special/per/atom','32'))
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        dt=dt,steps=steps,pressure=True,**split_potentials(terms),**kwargs))
    errors,same = np.zeros(7),np.zeros(3)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        native_cell = f.settings.cell or Cell(f.settings.box)
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),np.max(abs(np.asarray(native_cell.vectors)-cell.vectors))])
        snapshot = replace(s,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
        actual = evaluate(snapshot,terms,virial=True)
        kinetic = np.asarray([sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
        same = np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/cell.volume-row[5:11]))])
    if max(same) > 2e-12 or max(errors) > 2e-9:
        raise AssertionError((name,bath,errors,same))
    record = dict(case=name+'-'+bath,frames=len(frames),bare_coulomb=bare,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))),
        **dict(zip(('same_state_energy','same_state_force','same_state_pressure'),map(float,same))))
    if steps:
        continuation(args.out/(name+'-'+bath+'.npz'),frames)
        record['exact_restart'] = True
    print(json.dumps(record),flush=True)
    return record


def analytic():
    s,p = system(),model()
    result = evaluate(s,[p],virial=True)
    total = 0.
    forces = np.zeros((5,3))
    work = np.zeros((3,3))
    for i in (0,1):
        for j in (2,3):
            cutoff,scale,a = p._parameters[s.types[i],s.types[j]]
            delta = np.asarray(s.displacement(i,j))
            r = sqrt(delta@delta)
            qi,qj = (.4 if i == 0 else -.4),(.5 if j == 2 else -.5)
            u = a*r
            total += qi*qj*scale/p.dielectric*(.8-(1+u/2)*exp(-u))/r
            force = qi*qj*scale/p.dielectric*(.8-(1+u+u*u/2)*exp(-u))*delta/r**3
            forces[i] += force
            forces[j] -= force
            work += np.outer(delta,force)
    errors = [abs(total-result.energy),float(np.max(abs(forces-result.forces))),
        float(np.max(abs(work[np.triu_indices(3)]-np.asarray(result.virial)[[0,3,4,1,5,2]])))]
    if max(errors) > 2e-16:
        raise AssertionError(('independent analytic',errors))
    return dict(energy_error=errors[0],force_error=errors[1],work_error=errors[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    s = replace(system(),masses=(2.,.1,2.,.1,1.))
    p = model()
    weighted = replace(p,special_bonds=DrudeSpecialBonds(p.special_bonds.bonds,(0.,.5,.8),(0.,.4,.7),p.pairs))
    cases = [('typed',s,p),('weighted-zero',s,weighted),
        ('unweighted',s,replace(p,special_bonds=None)),
        ('altered-core-charges',replace(s,charges=(.8,-.4,-.1,-.5,.3)),p),
        ('zero-drude-charge',replace(s,charges=(.6,0.,.2,-.5,.1)),p),
        ('short-typed-cutoff',s,replace(p,coefficients=((1,1,.8,2.6,1.2),(1,2,.9,2.1,1.3,.8),(2,2,1.1,2.8,1.4))))]
    records = [compare(args,name,state,potential,bare=bare) for name,state,potential in cases for bare in (False,True)]
    for name,state,potential in cases[:4]:
        for bath in ('nve','nvt','npt'):
            records.append(compare(args,name+'-dynamic',state,potential,bath=bath,steps=20))
    refinements = []
    for name,state,potential in cases[:3]:
        bonds = TypedBonds(tuple((*row,1) for row in potential.pairs),((1,4.,0.),))
        coulomb = Coulomb(potential.cutoff,dielectric=potential.dielectric,special_bonds=potential.special_bonds)
        drift = []
        for dt in (.0004,.0002,.0001):
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                charges=state.charges,potentials=[potential,bonds,coulomb],dt=dt,steps=round(.01/dt),pressure=True))
            energy = [f.potential_energy+f.kinetic_energy for f in frames]
            drift.append(max(abs(e-energy[0]) for e in energy))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('Drude energy refinement',name,drift))
        continuation(args.out/('refinement-'+name+'.npz'),frames)
        refinements.append(dict(case=name,dt=[.0004,.0002,.0001],duration=.01,energy_drift=drift,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, DRUDE, serial',
        comparisons=records,analytic=analytic(),energy_refinement=refinements,
        conventions='Thole screening is an overlay on explicit induced charges -q_D and q_D, '
          'with inherited core molecular exclusions. Core net charges and nonpolar centers are not screened. '
          'Typed cutoffs/scales are explicit; source scale is set through fix adapt. '
          'Native explicit particles use ordinary kinetic DOF and the ordinary baths; '
          'these controls do not use a separate cold internal Drude thermostat.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
