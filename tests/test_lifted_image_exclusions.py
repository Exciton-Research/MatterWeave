"""Lifted bond graphs, specific copies, electrostatic corrections and restart."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Coulomb,DipoleCut,DipoleEwald,DipoleShiftedForce,Ewald,
    ImageSpecialBonds,LennardJones,LongRangeQEq,PeriodicImages,SpecialBonds,State,evaluate)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((7,9),(1.,2.),((.1,.2,.3),(.7,.45,.5)),((.01,.02,0.),(-.02,.01,.01)),
                 Cell((1.3,1.5,1.7),(.2,.1,.15)),types=(1,2),charges=(.4,-.4),
                 semiaxes=((.1,.1,.1),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((0.,)*3,)*2)


class LiftedGraph(TestCase):
    def test_shortest_paths_winding_self_and_translation(self):
        graph = ImageSpecialBonds(((7,9,0,0,0),(7,9,1,0,0)),(.1,.2,.3),(.4,.5,.6))
        self.assertEqual(graph._weights[7,9,0,0,0],.1)
        self.assertEqual(graph._weights[7,7,1,0,0],.2)
        self.assertEqual(graph._weights[7,9,-1,0,0],.3)
        self.assertNotIn((7,7,0,0,0),graph._weights)
        for (a,b,*shift),w in graph._weights.items():
            self.assertEqual(graph._weights[(b,a,*(-n for n in shift))],w)
        for rows in (((1,1,0,0,0),),((1,2,0,0,0),(2,1,0,0,0)),((1,2,0.,0,0),)):
            with self.assertRaises(ValueError):
                ImageSpecialBonds(rows)
        s = system()
        model = LennardJones(.1,.2,2.1)
        p = PeriodicImages(model,image_special_bonds=graph)
        initial = evaluate(s,[p],virial=True)
        translated = replace(s,positions=(tuple(a+b for a,b in zip(s.positions[0],s.cell.cartesian((2,-1,0)))),s.positions[1]))
        shifted = replace(p,image_special_bonds=graph.translated({7:(2,-1,0)}))
        moved = evaluate(translated,[shifted],virial=True)
        self.assertAlmostEqual(initial.energy,moved.energy,delta=2e-15)
        for a,b in zip(initial.virial,moved.virial):
            self.assertAlmostEqual(a,b,delta=2e-14)
        with self.assertRaisesRegex(ValueError,'periodic lattice'):
            evaluate(replace(s,cell=replace(s.cell,periodic=(False,True,True))),[p])
        with self.assertRaises(ValueError):
            PeriodicImages(replace(model,special_bonds=SpecialBonds(((7,9),),(0.,)*3)),image_special_bonds=graph)

    def test_one_particle_chain_analytic_energy_and_work(self):
        s = State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.,4.,4.)))
        pair = LennardJones(.1,.2,3.5)
        graph = ImageSpecialBonds(((0,0,1,0,0),),(0.,.2,.5))
        result = evaluate(s,[PeriodicImages(pair,image_special_bonds=graph)],virial=True)
        energy,work = 0.,0.
        for n,w in enumerate((0.,.2,.5),1):
            a = (.2/n)**6
            edge = (.2/3.5)**6
            energy += w*.4*(a*(a-1.)-edge*(edge-1.))
            work += w*2.4*a*(2*a-1.)
        self.assertAlmostEqual(result.energy,energy,delta=2e-20)
        self.assertAlmostEqual(result.virial[0],work,delta=2e-19)
        self.assertEqual(result.virial[1:],(0.,)*5)
        self.assertEqual(result.forces,((0.,)*3,))

    def test_all_finite_pair_kernels_and_longrange_bare_corrections(self):
        from tests.test_periodic_images import models
        s = system()
        graph = ImageSpecialBonds(((7,9,-1,0,0),),(.3,1.,1.),(.2,1.,1.))
        delta = tuple(a-b+c for a,b,c in zip(s.positions[0],s.positions[1],s.cell.cartesian((1,0,0))))
        open_pair = replace(s,cell=None,positions=(delta,(0.,0.,0.)))
        finite = [p for p in models() if not isinstance(p,Coulomb)]
        finite += [Coulomb(2.1,method='cut'),Coulomb(2.1,method='debye',kappa=.4),
                   DipoleCut(2.1,((1,.2,.1,.3),(2,.1,-.2,.1))),
                   DipoleShiftedForce(2.1,((1,.2,.1,.3),(2,.1,-.2,.1)))]
        for pair in finite:
            plain = evaluate(s,[PeriodicImages(pair)],virial=True)
            result = evaluate(s,[PeriodicImages(pair,image_special_bonds=graph)],virial=True)
            correction = evaluate(open_pair,[pair],virial=True)
            weight = .2 if getattr(pair,'uses_charges',False) else .3
            self.assertAlmostEqual(result.energy,plain.energy+(weight-1)*correction.energy,delta=3e-15)
            for a,b,c in zip(result.virial,plain.virial,correction.virial):
                self.assertAlmostEqual(a,b+(weight-1)*c,delta=3e-14)
        for pair in (Ewald(2.1,alpha=1.3,kmax=5),DipoleEwald(2.1,((1,.2,.1,.3),(2,.1,-.2,.1)),alpha=1.3,kmax=5)):
            # Bare exclusions survive even when the specified copy is outside rc.
            for shift in (-1,3):
                g = ImageSpecialBonds(((7,9,shift,0,0),),coul=(.2,1.,1.))
                delta = tuple(a-b-c for a,b,c in zip(s.positions[0],s.positions[1],s.cell.cartesian((shift,0,0))))
                bare = (DipoleCut(10.,pair.dipoles) if isinstance(pair,DipoleEwald) else Coulomb(10.))
                correction = evaluate(replace(open_pair,positions=(delta,(0.,)*3)),[bare],virial=True)
                result = evaluate(s,[PeriodicImages(pair,image_special_bonds=g)],virial=True)
                plain = evaluate(s,[PeriodicImages(pair)],virial=True)
                self.assertAlmostEqual(result.energy,plain.energy-.8*correction.energy,delta=4e-15)
                for a,b,c in zip(result.virial,plain.virial,correction.virial):
                    self.assertAlmostEqual(a,b-.8*c,delta=4e-15)

    def test_force_cell_gradients_and_charge_hessian(self):
        from matterweave.charge_response import ChargeResponse
        s = system()
        graph = ImageSpecialBonds(((7,9,0,0,0),(7,9,1,0,0)),(.2,.3,.4),(.3,.4,.5))
        for pair in (LennardJones(.1,.2,2.1),Ewald(2.1,alpha=1.3,kmax=5)):
            p = PeriodicImages(pair,image_special_bonds=graph)
            r = evaluate(s,[p],virial=True)
            for i,a in product(range(2),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(r.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-8)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[b] if c == a else v for c,v in enumerate(row)) for row in s.positions]
                    v = [tuple(z+h*row[b] if c == a else z for c,z in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((v[0][0],v[1][1],v[2][2]),(v[1][0],v[2][0],v[2][1]))
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(r.virial[k],-(energies[1]-energies[0])/2e-6,delta=3e-8)
        response = ChargeResponse(s,p)
        phi = response(s.charges)
        for i in range(2):
            energies = []
            for sign in (-1,1):
                q = list(s.charges)
                q[i] += sign*1e-6
                energies.append(evaluate(replace(s,charges=q),[replace(p,pair=replace(pair,neutralizing_background=True))]).energy)
            self.assertAlmostEqual(phi[i],(energies[1]-energies[0])/2e-6,delta=2e-9)
        qeq = LongRangeQEq(((1,-1.,10.),(2,1.,10.)),electrostatics=p)
        self.assertLess(qeq.solve(s).residual,1e-9)

    def test_self_image_dipole_torque_and_dsf_bare_convention(self):
        from math import cos,sin
        s = replace(system(),ids=(7,),masses=(1.,),types=(1,),charges=(.4,),positions=((.1,.2,.3),),
                    velocities=((0.,)*3,),semiaxes=((.1,.1,.1),),quaternions=((1.,0.,0.,0.),),angular_momenta=((0.,)*3,))
        graph = ImageSpecialBonds(((7,7,1,0,0),),coul=(.3,.5,.7))
        for pair in (DipoleCut(2.1,((1,.2,.1,.3),)),DipoleEwald(2.1,((1,.2,.1,.3),),
                    alpha=1.3,kmax=5,neutralizing_background=True)):
            wrapped = PeriodicImages(pair,image_special_bonds=graph)
            result = evaluate(s,[wrapped],virial=True)
            self.assertEqual(result.forces,((0.,)*3,))
            for axis in range(3):
                energies = []
                for sign in (-1,1):
                    angle = sign*1e-6
                    q = (cos(angle/2),*(sin(angle/2) if i == axis else 0. for i in range(3)))
                    energies.append(evaluate(replace(s,quaternions=(q,)),[wrapped]).energy)
                self.assertAlmostEqual(result.torques[0][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
        # DSF subtracts the excluded bare Coulomb pair, leaving its smooth shift.
        state = system()
        graph = ImageSpecialBonds(((7,9,-1,0,0),),coul=(.2,1.,1.))
        pair = Coulomb(2.1,method='dsf',alpha=.3)
        plain = evaluate(state,[PeriodicImages(pair)])
        actual = evaluate(state,[PeriodicImages(pair,image_special_bonds=graph)])
        d = tuple(a-b+c for a,b,c in zip(state.positions[0],state.positions[1],state.cell.cartesian((1,0,0))))
        self.assertAlmostEqual(actual.energy-plain.energy,-.8*state.charges[0]*state.charges[1]/sqrt(sum(v*v for v in d)),delta=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class Persistence(TestCase):
    def test_mesh_image_corrections_converge_and_roundtrip(self):
        from matterweave import PPPM,DipolePPPM
        from matterweave.charge_response import ChargeResponse
        s = system()
        graph = ImageSpecialBonds(((7,9,0,0,0),(7,9,-1,0,0)),coul=(.3,.5,.7))
        for pair in (Ewald(2.1,alpha=1.3,kmax=6),DipoleEwald(2.1,((1,.2,.1,.3),(2,.1,-.2,.1)),alpha=1.3,kmax=6)):
            direct = evaluate(s,[PeriodicImages(pair,image_special_bonds=graph)],virial=True)
            mesh = (DipolePPPM(2.1,pair.dipoles,alpha=1.3,mesh=(24,)*3,order=6) if isinstance(pair,DipoleEwald) else
                    PPPM(2.1,alpha=1.3,mesh=(24,)*3,order=6))
            p = PeriodicImages(mesh,image_special_bonds=graph)
            self.assertEqual(potential_from_spec(potential_spec(p)),p)
            result = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(result.energy,direct.energy,delta=2e-6)
            np.testing.assert_allclose(result.forces,direct.forces,rtol=0,atol=3e-6)
            np.testing.assert_allclose(result.virial,direct.virial,rtol=0,atol=3e-6)
            if isinstance(mesh,PPPM):
                q = LongRangeQEq(((1,-1.,10.),(2,1.,10.)),electrostatics=p)
                self.assertLess(q.solve(s).residual,1e-9)

    def test_specs_and_file_independent_protocol_continuation(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        pair = PeriodicImages(LennardJones(.1,.2,2.1),image_special_bonds=ImageSpecialBonds(((0,1,1,0,0),)))
        self.assertEqual(potential_from_spec(potential_spec(pair)),pair)
        s = system()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'saved.npz'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,
                box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(pair)],dt=.0005,
                stages=[dict(name='nve',steps=5),dict(name='pressure',steps=6,
                    npt=dict(mode='tri',temperature=.2,pressure=.001,tdamp=.3,pdamp=1.,shear_axes=['xy']))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            source.unlink()
            for split in (0,3,7):
                save_checkpoint(path,frames[split])
                actual = list(restart(path,steps=11-frames[split].step,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.settings.cell,b.settings.cell)


if __name__ == '__main__':
    import unittest
    unittest.main()
