"""Hard-wall drift operators, exact billiards, integration order and restart."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ReflectingWalls,State,Cell,evaluate,velocity_verlet,minimize,Rattle
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


class Reflections(TestCase):
    def test_six_faces_selection_and_kinetic_energy(self):
        for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
            axis = 'xyz'.index(face[0])
            low = face.endswith('lo')
            x = [[2.,2.,2.],[2.,2.,2.]]
            x[0][axis] = -.2 if low else 4.2
            x[1][axis] = x[0][axis]
            s = State((7,19),(1.,2.),x,((.1,.2,.3),(-.2,.3,.1)))
            p = ReflectingWalls(((face,0. if low else 4.),),particles=(7,))
            reflected = p.reflect(s)
            self.assertAlmostEqual(reflected.positions[0][axis],.2 if low else 3.8)
            self.assertEqual(reflected.positions[1],s.positions[1])
            self.assertEqual(reflected.velocities[0][axis],-s.velocities[0][axis])
            self.assertEqual(reflected.kinetic_energy,s.kinetic_energy)
            result = evaluate(s,[p],virial=True)
            self.assertEqual((result.energy,result.virial),(0.,(0.,)*6))
            self.assertEqual(result.forces,((0.,)*3,)*2)
            boundary = replace(s,positions=[tuple(0. if i == axis and low else 4. if i == axis else a for i,a in enumerate(row)) for row in x])
            self.assertIs(p.reflect(boundary),boundary)

    def test_single_face_order_and_multiple_crossing_fold(self):
        s = State((0,),(1.,),((2.3,0.,0.),),((1.,0.,0.),))
        p = ReflectingWalls((('xlo',0.),('xhi',1.)))
        a,b = p.reflect(s),replace(p,walls=tuple(reversed(p.walls))).reflect(s)
        self.assertAlmostEqual(a.positions[0][0],-.3)
        self.assertAlmostEqual(b.positions[0][0],.3)
        self.assertEqual((a.velocities[0][0],b.velocities[0][0]),(-1.,1.))
        folded = replace(p,mode='fold').reflect(s)
        self.assertAlmostEqual(folded.positions[0][0],.3)
        self.assertEqual(folded.velocities[0][0],1.)
        for value,velocity,position,expected_velocity in ((-1.,-1.,1.,-1.),(2.,1.,0.,1.),(3.,1.,1.,-1.)):
            state = replace(s,positions=((value,0.,0.),),velocities=((velocity,0.,0.),))
            result = replace(p,mode='fold').reflect(state)
            self.assertEqual((result.positions[0][0],result.velocities[0][0]),(position,expected_velocity))

    def test_free_billiard_oracle_and_no_force_step_zero(self):
        p = ReflectingWalls((('xlo',0.),('xhi',1.)),mode='fold')
        s = State((0,),(2.,),((.1234,0.,0.),),((7.3,0.,0.),))
        for n,(state,result) in enumerate(velocity_verlet(s,[p],.37,17)):
            phase = (.1234+7.3*n*.37)%2.
            expected_x,expected_v = 1.-abs(phase-1.),7.3 if phase < 1. else -7.3
            self.assertAlmostEqual(state.positions[0][0],expected_x,delta=4e-14)
            self.assertEqual(state.velocities[0][0],expected_v)
            self.assertEqual(state.kinetic_energy,s.kinetic_energy)
        # Evaluation/run 0 is pure; reflection starts after the first drift.
        outside = replace(s,positions=((-1.,0.,0.),),velocities=((0.,0.,0.),))
        self.assertEqual(next(velocity_verlet(outside,[p],.01,0))[0].positions,outside.positions)
        self.assertEqual(list(velocity_verlet(outside,[p],.01,1))[-1][0].positions,((1.,0.,0.),))

    def test_domain_edges_specs_and_rejected_constraint_relaxation(self):
        cell = Cell((4.,5.,6.),periodic=(False,True,False))
        p = ReflectingWalls.at_edges(cell,(f for f in ('xlo','xhi','zlo','zhi')))
        self.assertEqual(p.walls,(('xlo',0.),('xhi',4.),('zlo',0.),('zhi',6.)))
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        s = State((0,1),(1.,1.),((1.,1.,1.),(2.,1.,1.)),((0.,)*3,)*2,cell)
        for bad in (Cell((4.,)*3),Cell((4.,)*3,(.1,0.,0.),periodic=(False,True,False))):
            with self.assertRaisesRegex(ValueError,'nonperiodic'):
                p.reflect(replace(s,cell=bad))
        with self.assertRaisesRegex(ValueError,'RATTLE'):
            list(velocity_verlet(s,[p],.01,1,constraints=Rattle(((0,1,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):
            minimize(s,[p])
        for options in (dict(walls=()),dict(walls=(('xlo',1.),('xhi',0.))),dict(walls=(('bad',0.),)),
                        dict(particles=()),dict(mode='bad')):
            with self.assertRaises(ValueError):
                ReflectingWalls(**options)


@skipUnless(np is not None,'requires arrays extra')
class ReflectionRuns(TestCase):
    def test_scalar_array_composition_and_both_modes(self):
        from matterweave import UniformField
        from matterweave.array_md import periodic_md
        cell = Cell((8.,)*3,periodic=(True,True,False))
        for mode in ('single','fold'):
            p = ReflectingWalls((('zlo',1.),('zhi',7.)),mode=mode)
            terms = [p,UniformField(acceleration=(0.,0.,-.2))]
            s = State(range(2),(1.,2.),((2.,2.,1.01),(3.,3.,6.99)),((.1,.2,-.4),(-.1,.2,.4)),cell)
            array = list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,potentials=terms,dt=.01,steps=10,pressure=True))
            for (state,result),frame in zip(velocity_verlet(s,terms,.01,10,virial=True),array):
                np.testing.assert_allclose(state.positions,frame.positions,rtol=0.,atol=2e-15)
                np.testing.assert_allclose(state.velocities,frame.velocities,rtol=0.,atol=2e-15)
                self.assertAlmostEqual(result.energy,frame.potential_energy,places=14)
        s = State((0,),(1.,),((.1234,2.,2.),),((7.3,0.,0.),),Cell((8.,)*3,periodic=(False,True,True)))
        p = ReflectingWalls((('xlo',0.),('xhi',1.)),mode='fold')
        frames = list(periodic_md(s.positions,s.velocities,s.cell,potentials=[p],dt=.37,steps=17))
        for n,f in enumerate(frames):
            phase = (.1234+7.3*n*.37)%2.
            self.assertAlmostEqual(f.positions[0,0],1.-abs(phase-1.),delta=4e-14)
        with self.assertRaisesRegex(ValueError,'hard reflections'):
            list(periodic_md([(1.,2.,2.),(2.,2.,2.)],[(0.,0.,0.)]*2,s.cell,potentials=[p],
                dt=.001,steps=1,constraints=Rattle(((0,1,1.),))))

    def test_all_bodies_nvt_axis_pressure_and_exact_restart(self):
        from matterweave import NoseHoover,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        cell = Cell((8.,)*3,periodic=(True,True,False))
        x,v = [(2.,2.,1.00001),(3.,3.,6.99999)],[(.1,.2,-.4),(-.1,.2,.4)]
        p = ReflectingWalls((('zlo',1.),('zhi',7.)))
        for finite,bath in product(({},dict(radii=[.2,.3],angular_velocities=np.ones((2,3))*.1),
                                    dict(semiaxes=[(.2,.3,.4)]*2,angular_momenta=np.ones((2,3))*.01)),
                                   ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy')))):
            frames = list(periodic_md(x,v,cell,potentials=[p],dt=.0001,steps=6,pressure=True,**finite,**bath))
            self.assertGreater(frames[1].velocities[0,2],0.)
            self.assertLess(frames[1].velocities[1,2],0.)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','angular_velocities','angular_momenta','npt_rates'):
                        if getattr(a,name) is not None:
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_run_file_protocol_and_deleted_input_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        p = ReflectingWalls((('zlo',1.),('zhi',7.)))
        data = dict(version=1,positions=[(2.,2.,1.00001)],velocities=[(.1,.2,-.4)],
            box=[8.]*3,periodic=[True,True,False],potentials=[potential_spec(p)],dt=.0001,
            stages=[dict(name='reflect',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.2,tdamp=.2))])
        with TemporaryDirectory() as tmp:
            source,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.velocities,b.velocities)
            bad = dict(data,constraints=dict(bonds=[(0,0,1.)]))
            source.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                read_run(source)
