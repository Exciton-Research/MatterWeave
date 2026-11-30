"""Primitive image topology against explicitly bonded source supercells."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,Coulomb,Ewald,ImageSpecialBonds,LennardJones,Morse,PeriodicImages,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.native_physics import reference
from benchmarks.periodic_images import source
from benchmarks.longrange_images import correction


def expanded(state,graph,repeats=(7,3,3)):
    images = list(product(*(range(n) for n in repeats)))
    index = {(image,i):k*len(state.ids)+i for k,image in enumerate(images) for i in range(len(state.ids))}
    x,v,m,t,q = [],[],[],[],[]
    for image in images:
        shift = state.cell.cartesian(image)
        x.extend(tuple(a+b for a,b in zip(row,shift)) for row in state.positions)
        v.extend(state.velocities)
        m.extend(state.masses)
        t.extend(state.types)
        q.extend(state.charges)
    bonds = set()
    for image in images:
        for a,b,*shift in graph.bonds:
            target = tuple((a+b)%n for a,b,n in zip(image,shift,repeats))
            pair = tuple(sorted((index[image,a],index[target,b])))
            bonds.add((*pair,1))
    # Restricted lattice vectors scale by their own replication counts.
    cell = Cell(tuple(a*b for a,b in zip(state.cell.lengths,repeats)),
                (state.cell.tilts[0]*repeats[1],state.cell.tilts[1]*repeats[2],state.cell.tilts[2]*repeats[2]))
    return State(range(len(x)),m,x,v,cell,types=t,charges=q),dict(bonds=sorted(bonds)),len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    for tilted in (False,True):
        cell = Cell((1.3,1.5,1.7),(.2,.1,.15) if tilted else (0.,)*3)
        s = State((0,1),(1.,2.),((.1,.2,.3),(.7,.45,.5)),((.01,.02,0.),(-.02,.01,.01)),
                  cell,types=(1,2),charges=(.4,-.4))
        for winding in (False,True):
            bonds = ((0,1,0,0,0),(0,1,-1,0,0)) if winding else ((0,1,-1,0,0),)
            pairs = [('lj',LennardJones(.1,.2,2.1)),('morse',Morse(.1,2.,.5,2.1)),
                     ('coulomb',Coulomb(2.1)),('debye',Coulomb(2.1,method='debye',kappa=.4)),
                     ('ewald',Ewald(2.1,alpha=1.3,kmax=6))]
            for label,pair in pairs:
                # Source only corrects exclusions present in its real neighbor
                # list. Keep Ewald's excluded shells inside the real cutoff.
                graph = ImageSpecialBonds(bonds,(.2,.4,.6),(.3,1.,1.) if label == 'ewald' else (.3,.5,.7))
                large,topology,copies = expanded(s,graph)
                commands = source(pair,(1,2))+['bond_style harmonic','bond_coeff 1 0 1']
                if label == 'ewald':
                    commands += ['pair_modify table 0','kspace_modify kmax/ewald 42 18 18']
                special = 'special_bonds lj '+ ' '.join(map(str,graph.lj))+' coul '+' '.join(map(str,graph.coul))
                with TemporaryDirectory() as tmp:
                    thermo,atoms = reference(Path(tmp),args.lmp,large,topology,commands,.0005,4,special=special)
                wrapped = PeriodicImages(pair,image_special_bonds=graph)
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,potentials=[wrapped],dt=.0005,steps=4,pressure=True))
                maximum = np.zeros(4)
                for f,row,a in zip(frames,thermo,atoms):
                    maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:2,1:4])),
                        np.max(abs(f.forces-a[:2,7:10])),abs(f.potential_energy-row[1]/copies),
                        np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
                corrected = np.zeros(3)
                if label == 'ewald':
                    for row,a in zip(thermo,atoms):
                        snapshot = replace(s,positions=a[:2,1:4],velocities=a[:2,4:7])
                        native = evaluate(snapshot,[wrapped],virial=True)
                        de,df,_,dv = correction(snapshot,pair)
                        kinetic = np.array([(np.array(s.masses)*a[:2,4+i]*a[:2,4+j]).sum()
                                            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
                        corrected = np.maximum(corrected,[abs(native.energy-row[1]/copies-de),
                            np.max(abs(np.asarray(native.forces)-a[:2,7:10]-df)),
                            np.max(abs((np.asarray(native.virial)+kinetic-dv)/s.cell.volume-row[5:11]))])
                    if np.max(corrected) > 4e-11:
                        raise AssertionError(('same-state source erfc correction',tilted,winding,corrected))
                if np.max(maximum) > (2e-7 if label == 'ewald' else 4e-11):
                    raise AssertionError((tilted,winding,label,maximum))
                name = f'{label}-tilted-{tilted}-winding-{winding}'
                path = args.out/(name+'.npz')
                save_checkpoint(path,frames[2])
                actual = list(restart(path,steps=2,pressure=True))
                if len(actual) != 3:
                    raise AssertionError('continuation count')
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    if a.pressure_tensor != b.pressure_tensor:
                        raise AssertionError('restart pressure')
                row = dict(case=name,source_particles=len(large.ids),copies=copies,frames=5,exact_restart=True,
                    **dict(zip(('max_position','max_force','max_energy_per_cell','max_pressure'),map(float,maximum))))
                if label == 'ewald':
                    row['same_state_source_erfc_corrected_energy_force_pressure'] = corrected.tolist()
                print(json.dumps(row),flush=True)
                records.append(row)
    # An independent one-site chain has precisely one physical pair per shell.
    chain = State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.,4.,4.)))
    graph = ImageSpecialBonds(((0,0,1,0,0),),(0.,.2,.5))
    pair = LennardJones(.1,.2,3.5)
    actual = evaluate(chain,[PeriodicImages(pair,image_special_bonds=graph)],virial=True)
    edge = (.2/3.5)**6
    expected_energy = sum(w*.4*((.2/n)**6*((.2/n)**6-1.)-edge*(edge-1.)) for n,w in enumerate((0.,.2,.5),1))
    expected_work = sum(w*2.4*(.2/n)**6*(2*(.2/n)**6-1.) for n,w in enumerate((0.,.2,.5),1))
    analytic = dict(energy_error=abs(actual.energy-expected_energy),work_error=abs(actual.virial[0]-expected_work))
    if max(analytic.values()) > 2e-19 or actual.forces != ((0.,)*3,):
        raise AssertionError(('analytic image chain',analytic))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,analytic_chain=analytic,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='Primitive two-site image graphs versus explicitly bonded 7x3x3 source supercells. '
          'Shortest lifted paths determine independent LJ/Coulomb factors; source cell widths exceed twice rc. '
          'Open molecular edges and periodic winding graphs, orthogonal and tilted cells. '
          'Source harmonic bonds have zero stiffness, so topology contributes exclusions only. '
          'Ewald retains raw source erfc polynomial/rounded Gaussian differences and separately checks '
          'same-state analytic corrections, with matching source reciprocal wavevectors. '
          'Long-range outside-cutoff image corrections and dipolar torque derivatives are separate native tests.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
