"""Explicit lattice sums, self-image work, central kernels and small-cell restart."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (PeriodicImages,LennardJones,LennardJonesMixture,TabulatedPair,Morse,
    Buckingham,Yukawa,SoftPair,Coulomb,Class2LennardJones,State,Cell,evaluate,SpecialBonds)
from matterweave.neighbors import image_pairs
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def system(cell=None):
    cell = Cell((1.3,1.5,1.7),(.2,.1,.15)) if cell is None else cell
    x = tuple(cell.cartesian(f) for f in ((.1,.2,.3),(.6,.55,.45),(.7,.1,.8)))
    return State((0,1,2),(1.,2.,1.),x,((.01,.02,.03),(-.02,.01,0.),(.01,-.02,-.03)),cell,
                 types=(1,2,1),charges=(.4,-.3,-.1))


def models():
    return [LennardJones(.1,.2,2.1,skin=.2),
        LennardJonesMixture(((1,1,.1,.2,2.1),(2,2,.2,.3,1.9)),cutoff_mode='quadratic_shift'),
        Morse(depth=.1,alpha=2.,length=.5,cutoff=2.1,cutoff_mode='force_shift'),
        Buckingham(amplitude=.2,rho=.3,dispersion=.001,cutoff=2.1,cutoff_mode='force_shift'),
        Yukawa(amplitude=.2,kappa=.8,cutoff=2.1,cutoff_mode='force_shift'),SoftPair(amplitude=.1,cutoff=2.1),
        Class2LennardJones(((1,1,.1,.2,2.1),(2,2,.2,.3,1.9)),cutoff_mode='force_shift'),
        Coulomb(cutoff=2.1,method='dsf',alpha=.3),
        TabulatedPair((.05,.8,1.6,2.4),tuple((r-.7)**2 for r in (.05,.8,1.6,2.4)),
                      tuple(-2*(r-.7) for r in (.05,.8,1.6,2.4)),interpolation='hermite')]


class PeriodicSums(TestCase):
    def test_skewed_and_partial_cells_against_independent_integer_cubes(self):
        for periodic in ((True,True,True),(True,False,True),(False,True,False)):
            cell = Cell((1.3,1.5,1.7),(1.9,-.7,1.1),periodic)
            s = system(cell)
            actual = list(image_pairs(s,2.3))
            expected = []
            axes = [range(-8,9) if p else (0,) for p in periodic]
            for i in range(3):
                for j in range(i,3):
                    for image in product(*axes):
                        if i == j and next((v for v in image if v),0) <= 0:
                            continue
                        shift = cell.cartesian(image)
                        delta = tuple(a-b+c for a,b,c in zip(s.positions[i],s.positions[j],shift))
                        if sum(v*v for v in delta) < 2.3**2:
                            expected.append((i,j,delta))
            key = lambda row:(row[0],row[1])+tuple(round(v,10) for v in row[2])
            self.assertEqual({key(row) for row in actual},{key(row) for row in expected})
            self.assertEqual(len(actual),len(expected))
            shift = cell.cartesian(tuple(k if p else 0 for k,p in zip((3,-2,1),periodic)))
            moved = replace(s,positions=(tuple(a+b for a,b in zip(s.positions[0],shift)),)+s.positions[1:])
            self.assertEqual({key(row) for row in image_pairs(moved,2.3)},{key(row) for row in actual})

    def test_one_particle_self_energy_and_cell_work(self):
        length,cutoff = 1.2,1.5
        pair = LennardJones(sigma=1.,cutoff=cutoff)
        s = State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((length,)*3))
        r = evaluate(s,[PeriodicImages(pair)],virial=True)
        sr6 = (1./length)**6
        edge = (1./cutoff)**6
        energy = 4.*sr6*(sr6-1.)-4.*edge*(edge-1.)
        virial = 24.*sr6*(2.*sr6-1.)
        self.assertEqual(r.forces,((0.,)*3,))
        self.assertAlmostEqual(r.energy,3.*energy,places=13)
        for v in r.virial[:3]:
            self.assertAlmostEqual(v,virial,places=13)
        self.assertEqual(r.virial[3:],(0.,)*3)

    def test_pair_gradients_and_all_cell_derivatives(self):
        s = system()
        for pair in models():
            p = PeriodicImages(pair)
            result = evaluate(s,[p],virial=True)
            for i,axis in product(range(2),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(result.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=3e-8)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.positions]
                    vectors = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),
                                (vectors[1][0],vectors[2][0],vectors[2][1]))
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(result.virial[k],-(energies[1]-energies[0])/2e-6,delta=5e-8)

    def test_cache_isolation_spec_and_rejected_models(self):
        pair = LennardJones(.1,.2,2.1,skin=.2)
        large = replace(system(),cell=Cell((8.,)*3))
        evaluate(large,[pair])
        cache = pair._neighbors._build
        p = PeriodicImages(pair)
        evaluate(system(),[p])
        self.assertIs(pair._neighbors._build,cache)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        self.assertTrue(PeriodicImages(Coulomb()).uses_charges)
        self.assertFalse(p.uses_charges)
        with self.assertRaisesRegex(ValueError,'max_images'):
            evaluate(system(),[replace(p,max_images=1)])
        with self.assertRaisesRegex(ValueError,'exclusions'):
            PeriodicImages(replace(pair,special_bonds=SpecialBonds(((0,1),),(0.,1.,1.))))
        with self.assertRaises(ValueError):
            PeriodicImages(p)
        from matterweave import ChargeEquilibration
        with self.assertRaisesRegex(ValueError,'charge-dependent'):
            evaluate(system(),[ChargeEquilibration(((1,1.,10.),(2,2.,12.))),PeriodicImages(Coulomb())])


@skipUnless(np is not None,'requires arrays extra')
class PeriodicImageRuns(TestCase):
    def test_replication_identity_and_exact_body_ensembles(self):
        from matterweave import NoseHoover,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        pair = LennardJones(.1,.2,2.1)
        s = system(Cell((1.3,1.5,1.7)))
        small = evaluate(s,[PeriodicImages(pair)])
        x = [tuple(a+b for a,b in zip(point,s.cell.cartesian(image))) for image in product(range(4),repeat=3) for point in s.positions]
        expanded = State(range(len(x)),s.masses*64,x,((0.,)*3,)*len(x),Cell(tuple(4*v for v in s.cell.lengths)),types=s.types*64)
        large = evaluate(expanded,[pair])
        self.assertAlmostEqual(large.energy/64.,small.energy,places=12)
        np.testing.assert_allclose(np.asarray(large.forces).reshape(64,3,3),np.broadcast_to(small.forces,(64,3,3)),atol=2e-13,rtol=0.)
        baths = ({},dict(nvt=NoseHoover(.02,.2)),dict(thermostat=Langevin(.02,.2,91)),
            dict(npt=IsotropicNPT(.02,.001,.2,1.)),dict(npt=AnisotropicNPT(.02,.001,.2,1.)),
            dict(npt=TriclinicNPT(.02,.001,.2,1.)),dict(npt=StressNPT(.02,.001,.2,1.)),
            dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy')))
        for finite in ({},dict(radii=[.02]*3),dict(semiaxes=[(.02,.03,.04)]*3)):
            for bath in baths:
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=[PeriodicImages(pair)],dt=.0001,steps=4,pressure=True,**finite,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'images.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                        for key in ('positions','velocities','forces','npt_rates'):
                            if getattr(a,key) is not None:
                                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_runfile_protocol_self_images_and_embedded_pair(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        p = PeriodicImages(Coulomb(cutoff=2.1,method='dsf'))
        s = system(Cell((1.3,1.5,1.7)))
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
            types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(p)],dt=.0001,
            stages=[dict(name='nve',steps=3),dict(name='nvt',steps=4,nvt=dict(temperature=.02,tdamp=.2))])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'images.npz'
            bad = dict(data,special_bonds=dict(bonds=[[0,1]],lj=[0.,1.,1.]),
                       potentials=data['potentials']+[potential_spec(Morse())])
            source.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'top-level molecular exclusions'):
                read_run(source)
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[2])
            source.unlink()
            for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
