"""Explicit Drude screening, inherited exclusions and complete energy work."""

from dataclasses import replace
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Coulomb,DrudeSpecialBonds,HarmonicBonds,LennardJones,SpecialBonds,
    State,TholeCorrection,evaluate,velocity_verlet)
from matterweave.native import potential_from_spec,potential_spec,split_potentials

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State(range(5),(2.,.1,3.,.12,1.),
        ((1.,1.,1.),(1.05,.97,1.02),(2.3,1.2,1.4),(2.26,1.23,1.42),(3.4,2.1,1.3)),
        ((.01,.02,-.01),(-.02,.01,.03),(.02,-.01,-.02),(.01,.01,-.03),(-.01,-.02,.02)),
        Cell((10.,11.,12.),(.2,.3,-.1)),types=(1,2,1,2,3),charges=(.6,-.4,.2,-.5,.1))


def model():
    return TholeCorrection(3.5,((0,1),(2,3)),((1,1,.8),(1,2,.9,2.1,3.3,.8),(2,2,1.1,2.8)),
        dielectric=1.7,special_bonds=SpecialBonds(((0,2),(2,4)),(0.,.5,.8),(.2,.4,.7)))


class DrudeScreening(TestCase):
    def test_zero_rest_length_springs_and_coincident_limit(self):
        s = State((0,1),(1.,.1),((0.,0.,0.),(.1,-.2,.3)),((0.,)*3,)*2)
        p = HarmonicBonds(((0,1),),4.,0.)
        actual = evaluate(s,[p],virial=True)
        self.assertAlmostEqual(actual.energy,.28)
        for a,b in zip(actual.forces[0],(.4,-.8,1.2)):self.assertAlmostEqual(a,b)
        overlap = replace(s,positions=((0.,)*3,)*2)
        self.assertEqual(evaluate(overlap,[p]).forces,((0.,)*3,)*2)
        self.assertEqual(evaluate(overlap,[replace(p,stiffness=0.,length=1.)]).energy,0.)
        if np is not None:
            from matterweave.array_md import periodic_md
            for state in (s,overlap):
                frames = list(periodic_md(state.positions,state.velocities,(8.,)*3,masses=state.masses,bonds=p,steps=2,dt=.001))
                serial = list(velocity_verlet(replace(state,cell=Cell((8.,)*3)),[p],.001,2))
                for frame,(_,expected) in zip(frames,serial):
                    np.testing.assert_allclose(frame.forces,expected.forces,atol=1e-15,rtol=0.)
                    self.assertAlmostEqual(frame.potential_energy,expected.energy,delta=1e-16)

    def test_analytic_induced_fractions_and_core_charge_independence(self):
        s,p = system(),model()
        expected = 0.
        for i,j in product((0,1),(2,3)):
            c,scale,a = p._parameters[s.types[i],s.types[j]]
            r = sqrt(sum(v*v for v in s.displacement(i,j)))
            qi = .4 if i == 0 else -.4
            qj = .5 if j == 2 else -.5
            expected += qi*qj*scale/p.dielectric*(.8-(1+a*r/2)*exp(-a*r))/r
        actual = evaluate(s,[p],virial=True)
        self.assertAlmostEqual(actual.energy,expected,delta=3e-17)
        altered = replace(s,charges=(8.,-.4,-7.,-.5,2.))
        self.assertEqual(actual,evaluate(altered,[p],virial=True))
        # An isolated oscillator has no intra-pair screening correction,
        # including exactly coincident core and Drude coordinates.
        single = State((10,20),(1.,.1),((0.,)*3,)*2,((0.,)*3,)*2,types=(1,2),charges=(.5,-.5))
        self.assertEqual(evaluate(single,[TholeCorrection(3.,((10,20),),((1,2,1.),))]).energy,0.)

    def test_inherited_core_graph_and_nonpolar_neighbors(self):
        pairs = ((10,11),(20,21),(30,31),(40,41))
        graph = DrudeSpecialBonds(((10,11),(10,20),(20,30),(30,40),(40,50)),(.1,.3,.7),(.2,.4,.8),pairs)
        self.assertNotIn((10,11),graph.bonds)
        for weights,own,levels in ((graph._weights,.1,(.1,.3,.7)),(graph._coul_weights,.2,(.2,.4,.8))):
            self.assertEqual(weights[10,11],own)
            for target,weight in zip((20,30,40),levels):
                for a,b in product((10,11),(target,target+1)):
                    self.assertEqual(weights[a,b],weight)
                    self.assertEqual(weights[b,a],weight)
            self.assertEqual(weights[41,50],levels[0])
            self.assertNotIn((11,50),weights)
        p = Coulomb(3.,special_bonds=graph)
        self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        graph._validate_ids((10,11,20,21,30,31,40,41,50))

    def test_forces_and_all_cell_work_derivatives(self):
        s,p = system(),model()
        for terms in ((p,),(p,Coulomb(p.cutoff,dielectric=p.dielectric,special_bonds=p.special_bonds))):
            result = evaluate(s,terms,virial=True)
            for i,a in product(range(5),range(3)):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(v) for v in s.positions]
                    x[i][a] += sign*1e-5
                    energies.append(evaluate(replace(s,positions=x),terms).energy)
                derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/12e-5
                self.assertAlmostEqual(result.forces[i][a],-derivative,delta=8e-10)
            for value,(a,b) in zip(result.virial,((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    x = [tuple(v+sign*1e-6*row[a] if c == b else v for c,v in enumerate(row)) for row in s.positions]
                    energies.append(evaluate(replace(s,positions=x),terms).energy)
                self.assertAlmostEqual(value,-(energies[1]-energies[0])/2e-6,delta=8e-10)
        order = (4,2,0,3,1)
        reordered = replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),
            types=tuple(s.types[i] for i in order),positions=tuple(s.positions[i] for i in order),
            velocities=tuple(s.velocities[i] for i in order),charges=tuple(s.charges[i] for i in order))
        self.assertAlmostEqual(evaluate(s,[p]).energy,evaluate(reordered,[p]).energy,delta=2e-17)

    def test_invalid_parameters_roles_topology_and_overlap(self):
        s,p = system(),model()
        for pairs in ((),((0,0),),((0,1),(1,2)),((True,1),)):
            with self.assertRaises(ValueError):replace(p,pairs=pairs)
        for rows in ((),((1,1,0.),),((1,1,.8,0.),),((1,1,.8,2.,0.),),((1,1,.8),(1,1,.8)),((1,1,.8,2.,3.,float('nan')),)):
            with self.assertRaises(ValueError):replace(p,coefficients=rows)
        with self.assertRaisesRegex(ValueError,'unknown particle'):
            evaluate(replace(s,ids=(0,1,2,8,4)),[p])
        with self.assertRaisesRegex(ValueError,'one core,Drude'):
            evaluate(replace(s,types=(1,1,1,2,3)),[p])
        with self.assertRaisesRegex(ValueError,'missing a polarizable'):
            evaluate(s,[replace(p,coefficients=((1,1,.8),))])
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(replace(s,positions=(s.positions[0],s.positions[1],s.positions[0],*s.positions[3:])),[p])
        with self.assertRaisesRegex(ValueError,'only to their own core'):
            DrudeSpecialBonds(((1,2),),(0.,)*3,pairs=((0,1),))

    @skipUnless(np is not None,'requires arrays extra')
    def test_serial_array_protocol_and_optimized_topology_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = system(),model()
        lj = LennardJones(.001,.3,3.5,special_bonds=p.special_bonds)
        terms = (p,Coulomb(p.cutoff,dielectric=p.dielectric,special_bonds=p.special_bonds),lj)
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
            dt=.0001,steps=4,pressure=True,**split_potentials(terms)))
        serial = list(velocity_verlet(s,terms,.0001,4))
        for frame,(state,result) in zip(frames,serial):
            np.testing.assert_allclose(frame.positions,state.positions,atol=1e-14,rtol=0.)
            np.testing.assert_allclose(frame.forces,result.forces,atol=1e-13,rtol=0.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'drude.npz'
            save_checkpoint(path,frames[2])
            for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.settings.model.special_bonds,lj.special_bonds)
            source = Path(tmp)/'input.json'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,charges=s.charges,box=s.cell.lengths,tilts=s.cell.tilts,dt=.0001,
                potentials=[potential_spec(t) for t in terms],
                stages=[dict(name='first',steps=2),dict(name='pressure',steps=2,npt=dict(mode='tri',temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            run = read_run(source)
            all_frames = list(run_protocol(run))
            save_checkpoint(path,all_frames[1])
            source.unlink()
            resumed = list(restart(path,steps=3,pressure=True))
            for a,b in zip(resumed,all_frames[1:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)


if __name__ == '__main__':
    import unittest
    unittest.main()
