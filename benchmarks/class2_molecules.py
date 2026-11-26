"""Matched native/LAMMPS Class II bonded dynamics and imported coefficients."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (Cell,Class2Angles,Class2Bonds,Class2Dihedrals,Class2Impropers,
                         Class2LennardJones,Coulomb,Ewald,SpecialBonds,State,evaluate)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.runfile import read_run
from matterweave.native import potential_spec
from benchmarks.native_physics import reference,write_data


SCHEMAS = {
    Class2Bonds:('Bonds','Bond',()),
    Class2Angles:('Angles','Angle',(('bond_bond','bb','BondBond',3,()),('bond_angle','ba','BondAngle',4,()))),
    Class2Dihedrals:('Dihedrals','Dihedral',(
        ('middle_bond_torsion','mbt','MiddleBondTorsion',4,()),('end_bond_torsion','ebt','EndBondTorsion',8,()),
        ('angle_torsion','at','AngleTorsion',8,(6,7)),('angle_angle_torsion','aat','AngleAngleTorsion',3,(1,2)),
        ('bond_bond13','bb13','BondBond13',3,()))),
    Class2Impropers:('Impropers','Improper',(('angle_angle','aa','AngleAngle',6,(3,4,5)),))}


def molecules():
    rng = np.random.default_rng(7411)
    basis = np.array([[0.,.8,.1],[.1,0.,0.],[1.2,.1,0.],[1.4,.9,.7]])
    centers = np.array([(i,j,k) for i in (2.,5.) for j in (2.,5.) for k in (2.,5.)])
    x = np.concatenate([basis+c+rng.uniform(-.01,.01,basis.shape) for c in centers])
    v = rng.normal(0.,.1,x.shape)
    types = np.tile([1,2,1,2],8)
    state = State(range(len(x)),np.where(types == 1,1.,2.),x,v,Cell([12.]*3,[.3,-.2,.1]),types=types)
    topology = {kind:[] for kind in ('bonds','angles','dihedrals','impropers')}
    for molecule in range(8):
        offset,label = 4*molecule,1+molecule%2
        topology['bonds'] += [(offset+i,offset+j,1+(i+molecule)%2) for i,j in ((0,1),(1,2),(2,3))]
        topology['angles'] += [(offset,offset+1,offset+2,1),(offset+3,offset+2,offset+1,2)]
        for kind in ('dihedrals','impropers'):
            topology[kind].append((offset,offset+1,offset+2,offset+3,label))
    def both(values):
        return [(1,*values),(2,*(1.03*v for v in values))]
    terms = [Class2Bonds(topology['bonds'],[(1,1.,3.,-.4,.2),(2,1.1,2.,.3,.1)]),
        Class2Angles(topology['angles'],[(1,1.8,2.,-.3,.15),(2,1.6,1.,.2,.12)],
            bond_bond=[(1,.3,1.,1.1),(2,-.2,.9,1.2)],bond_angle=[(1,.2,-.1,1.,1.1),(2,.15,.3,.9,1.2)]),
        Class2Dihedrals(topology['dihedrals'],both((.2,.3,.15,-.4,.05,.2)),
            middle_bond_torsion=both((.2,-.1,.15,1.1)),end_bond_torsion=both((.1,-.2,.3,-.1,.15,.05,1.,1.2)),
            angle_torsion=both((.1,.2,-.1,.15,-.2,.25,1.8,1.6)),angle_angle_torsion=both((.3,1.9,1.7)),
            bond_bond13=both((-.2,1.,1.2))),
        Class2Impropers(topology['impropers'],both((.8,.15)),angle_angle=both((.2,-.1,.3,1.8,1.6,1.4)))]
    return state,terms


def configurations(terms):
    topology,commands,sections = {},['pair_style zero 3.5','pair_coeff * *'],[]
    pair = next((t for t in terms if isinstance(t,Class2LennardJones)),None)
    coul = next((t for t in terms if isinstance(t,(Coulomb,Ewald))),None)
    if pair is not None:
        suffix = (f'/coul/'+('long' if isinstance(coul,Ewald) else 'cut')+f' {pair.cutoff} {coul.cutoff}'
                  if coul else f' {pair.cutoff}')
        commands = ['pair_style lj/class2'+suffix,
            f'pair_modify mix {pair.mix} shift '+('yes' if pair.cutoff_mode == 'energy_shift' else 'no')]
        commands.extend('pair_coeff '+' '.join(f'{v:.17g}' for v in row)+(f' {coul.cutoff}' if isinstance(coul,Coulomb) else '')
                        for row in pair.coefficients)
        if isinstance(coul,Ewald):
            commands += ['kspace_style ewald 1e-10',
                f'kspace_modify gewald {coul.alpha} kmax/ewald {coul.kmax} {coul.kmax} {coul.kmax}']
        if all(a == b for a,b,*_ in pair.coefficients):
            sections.append(('Pair Coeffs',[(a,*row) for a,b,*row in pair.coefficients]))
        else:
            sections.append(('PairIJ Coeffs',pair.coefficients))
    for term in terms:
        if isinstance(term,(Class2LennardJones,Coulomb,Ewald)):
            continue
        kind,prefix,cross = SCHEMAS[type(term)]
        name = prefix.lower()
        topology[kind.lower()] = getattr(term,kind.lower())
        commands.append(f'{name}_style class2')
        main_angles = {'Bonds':(),'Angles':(0,),'Dihedrals':(1,3,5),'Impropers':(1,)}[kind]
        def convert(row,angles):
            return (row[0],*(v*180/np.pi if i in angles else v for i,v in enumerate(row[1:])))
        rows = [convert(row,main_angles) for row in term.coefficients]
        commands.extend(f'{name}_coeff '+' '.join(f'{v:.17g}' for v in row) for row in rows)
        sections.append((prefix+' Coeffs',rows))
        for field,keyword,section,size,angles in cross:
            values = dict((row[0],row[1:]) for row in getattr(term,field))
            defaults = (0.,)*(size-len(angles))+tuple(np.pi/2 for _ in angles)
            # Zero cross amplitudes need finite positive reference distances too.
            if not angles:
                length_count = 1 if field == 'middle_bond_torsion' else 2
                defaults = (0.,)*(size-length_count)+(1.,)*length_count
            rows = [convert((label,*values.get(label,defaults)),angles) for label,*_ in term.coefficients]
            commands.extend(f'{name}_coeff {int(row[0])} {keyword} '+' '.join(f'{v:.17g}' for v in row[1:]) for row in rows)
            sections.append((section+' Coeffs',rows))
    return topology,commands,sections


def import_system(directory,state,terms):
    topology,_,sections = configurations(terms)
    path = directory/'molecules.data'
    write_data(path,state,topology)
    with path.open('a') as stream:
        for name,rows in sections:
            stream.write('\n'+name+'\n\n')
            for label,*row in rows:
                stream.write(f'{label} '+' '.join(f'{v:.17g}' for v in row)+'\n')
    styles = {Class2Bonds:'class2_bonds',Class2Angles:'class2_angles',
              Class2Dihedrals:'class2_dihedrals',Class2Impropers:'class2_impropers'}
    source = directory/'run.json'
    specs = []
    for term in terms:
        if isinstance(term,Class2LennardJones):
            spec = potential_spec(term)
            spec.pop('coefficients')
            spec.update(lammps_coefficients='lj/class2')
        elif isinstance(term,(Coulomb,Ewald)):
            spec = potential_spec(term)
        else:
            spec = dict(style=styles[type(term)],topology='system',lammps_coefficients='class2')
        specs.append(spec)
    source.write_text(json.dumps(dict(version=1,system=dict(file='molecules.data'),potentials=specs,dt=.0005,steps=20)))
    run = read_run(source)
    expected,actual = evaluate(state,terms,virial=True),evaluate(run.state,run.potentials,virial=True)
    np.testing.assert_allclose(actual.forces,expected.forces,rtol=0,atol=2e-14)
    np.testing.assert_allclose(actual.virial,expected.virial,rtol=0,atol=2e-14)
    assert abs(actual.energy-expected.energy) < 2e-14
    return source,path


def compare(args,name,state,terms,steps=40,tolerance=1e-10):
    topology,commands,_ = configurations(terms)
    pair = next((t for t in terms if isinstance(t,Class2LennardJones)),None)
    special = pair.special_bonds if pair else None
    weights = ('special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))
               if special else 'special_bonds lj/coul 1 1 1')
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),args.lmp,state,topology,commands,.0005,steps,special=weights)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                             charges=state.charges,potentials=terms,dt=.0005,steps=steps,pressure=True))
    errors = np.zeros(6)
    for frame,row,atoms in zip(frames,thermo,snapshots):
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms[:,1:4])),np.max(abs(frame.velocities-atoms[:,4:7])),
            np.max(abs(frame.forces-atoms[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
    if np.max(errors) > tolerance:
        raise AssertionError(f'{name}: {errors}')
    checkpoint = args.out/f'{name}.npz'
    midpoint = steps//2
    save_checkpoint(checkpoint,frames[midpoint])
    actual = list(restart(checkpoint,steps=steps-midpoint,pressure=True))
    assert len(actual) == len(frames[midpoint:])
    for a,b in zip(actual,frames[midpoint:]):
        np.testing.assert_array_equal(a.positions,b.positions)
        np.testing.assert_array_equal(a.velocities,b.velocities)
        np.testing.assert_array_equal(a.forces,b.forces)
        assert a.pressure_tensor == b.pressure_tensor
    result = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_force=float(errors[2]),max_potential_energy=float(errors[3]),
        max_kinetic_energy=float(errors[4]),max_pressure_tensor=float(errors[5]),exact_restart=True,
        initial_potential_energy=frames[0].potential_energy,tolerance=tolerance)
    print(json.dumps(result),flush=True)
    return result


def analytic_checks():
    original = State([0,1],[1.,1.],[[1.2,0.,0.],[0.,0.,0.]],[[0.,0.,0.]]*2)
    bond = evaluate(original,[Class2Bonds([(0,1,1)],[(1,1.,2.,-1.,.5)])])
    pair = evaluate(original,[Class2LennardJones([(1,1,.4,1.2,3.)])])
    errors = dict(quartic_bond_energy=abs(bond.energy-.0728),quartic_bond_force=abs(bond.forces[0][0]+.696),
                  pair_minimum_energy=abs(pair.energy+.4),pair_minimum_force=abs(pair.forces[0][0]))
    if max(errors.values()) > 1e-14:
        raise AssertionError(f'analytic Class II checks: {errors}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,terms = molecules()
    results = [compare(args,type(term).__name__,state,[term]) for term in terms]
    results.append(compare(args,'combined',state,terms))
    graph = SpecialBonds([row[:-1] for row in terms[0].bonds],lj=(0.,0.,.5),coul=(0.,0.,.7))
    pair = Class2LennardJones([(1,1,.2,.9,3.2),(2,2,.3,1.1,3.5)],special_bonds=graph)
    for mix in ('geometric','arithmetic','sixthpower'):
        results.append(compare(args,'lj96-'+mix,state,terms+[replace(pair,mix=mix)]))
    # Two deliberately chosen separations exercise the narrow intervals
    # between geometric, arithmetic and sixth-power mixed cutoff radii.
    boundary = State(range(4),[1.,2.,1.,2.],[[1.,1.,1.],[4.348,1.,1.],[1.,6.,1.],[4.358,6.,1.]],
                     [[0.,0.,0.]]*4,Cell([12.]*3),types=[1,2,1,2])
    for mix in ('geometric','arithmetic','sixthpower'):
        results.append(compare(args,'cutoff-crossing-'+mix,boundary,[replace(pair,mix=mix,special_bonds=None)]))
    assert len({round(row['initial_potential_energy'],10) for row in results[-3:]}) == 3
    shifted = replace(pair,cutoff_mode='energy_shift',coefficients=[*pair.coefficients,(1,2,.18,1.02,3.3)])
    results.append(compare(args,'lj96-explicit-shifted',state,terms+[shifted]))
    charged = replace(state,charges=list(np.tile([.1,-.1,.05,-.05],8)))
    coul = Coulomb(cutoff=3.5,special_bonds=graph)
    results.append(compare(args,'lj96-coulomb',charged,terms+[shifted,coul]))
    ewald = Ewald(cutoff=3.5,alpha=.4,kmax=8,special_bonds=graph)
    # Native math.erfc differs from the reference polynomial/table real-space
    # evaluation, as in the existing Ewald validation. Preserve this difference.
    results.append(compare(args,'lj96-ewald',charged,terms+[shifted,ewald],steps=4,tolerance=1e-8))
    with TemporaryDirectory() as tmp:
        import_system(Path(tmp),state,terms+[pair])
        import_system(Path(tmp),charged,terms+[shifted,coul])
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_errors=analytic_checks(),all_coefficient_sections_imported=True,
        conventions='LAMMPS class2: no one-half factor; radians in native API; all cross terms enabled; fixed triclinic cell.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
