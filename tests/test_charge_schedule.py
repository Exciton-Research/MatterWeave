"""Periodic charge solves, held-charge forces and global-step continuation."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ScheduledCharges,ChargeEquilibration,Coulomb,State,Cell,evaluate,velocity_verlet,minimize)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np=None


def model(every=3):
    return ScheduledCharges(ChargeEquilibration(((1,2.,60.),(2,4.,75.)),cutoff=3.2,tolerance=1e-13),every)


def system():
    return State((0,1),(1.,2.),((2.,2.,2.),(4.,2.1,2.)),((.1,.02,.03),(-.2,.01,.01)),
        Cell((8.,9.,10.)),types=(1,2),charges=(.1,-.1))


class ChargeUpdateIntervals(TestCase):
    def test_independent_dimer_updates_and_off_cycle_initial_state(self):
        p=model();s=system();previous=None
        for state,result in velocity_verlet(s,[p],.002,9,virial=True):
            r=sqrt(sum(x*x for x in state.displacement(0,1)))
            if state.step%3==0:
                q=2/(135-2/r)
                self.assertAlmostEqual(state.charges[0],q,delta=2e-17)
                if previous is not None:self.assertNotEqual(state.charges,previous.charges)
            else:self.assertEqual(state.charges,previous.charges)
            q=state.charges[0]
            self.assertAlmostEqual(result.energy,-2*q+.5*135*q*q-q*q/r,delta=3e-17)
            expected=tuple(-q*q*x/r**3 for x in state.displacement(0,1))
            for a,b in zip(result.forces[0],expected):self.assertAlmostEqual(a,b,delta=1e-19)
            previous=state
        off=replace(s,step=2)
        frames=list(velocity_verlet(off,[p],.002,2))
        self.assertEqual(frames[0][0].charges,off.charges)
        self.assertNotEqual(frames[1][0].charges,off.charges)
        self.assertEqual(frames[2][0].charges,frames[1][0].charges)
        phase=replace(p,step_offset=2)
        self.assertEqual(phase.equilibrate(s),s.charges)
        self.assertNotEqual(phase.equilibrate(replace(s,step=1)),s.charges)

    def test_every_one_matches_parent_and_selected_charge_group(self):
        p=model(1);s=system()
        self.assertEqual(list(velocity_verlet(s,[p],.002,6)),list(velocity_verlet(s,[p.model],.002,6)))
        s=State((7,19,41),(1.,)*3,((1.,1.,1.),(2.8,1.2,1.1),(5.,3.,2.)),((.1,.02,.03),)*3,
            Cell((12.,)*3),types=(1,2,1),charges=(.1,-.1,.2))
        p=ScheduledCharges(replace(p.model,particles=(7,19)),every=2)
        for state,result in velocity_verlet(s,[p],.0001,4,virial=True):
            self.assertEqual(state.charges[2],.2)
            expected=p.model.evaluate_equilibrated(state,virial=True)
            self.assertEqual(result.energy,expected.energy)
            self.assertEqual(result.forces,expected.forces)
            if state.step%2==0:self.assertLessEqual(p.model.solve(state).residual,p.model.tolerance)

    def test_validation_embedding_companions_and_minimization(self):
        p=model()
        for every in (0,-1,True,2.5):
            with self.assertRaises(ValueError):replace(p,every=every)
        with self.assertRaises(ValueError):ScheduledCharges(Coulomb(),2)
        for value in (-1,True,.5):
            with self.assertRaises(ValueError):replace(p,step_offset=value)
        with self.assertRaisesRegex(ValueError,'complete electric energy'):evaluate(system(),[p,Coulomb()])
        with self.assertRaisesRegex(ValueError,'dynamics rather'):minimize(system(),[p])
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)


@skipUnless(np is not None,'requires arrays extra')
class ChargeUpdateArrays(TestCase):
    def test_exact_point_finite_and_ensemble_restarts_before_and_at_updates(self):
        from matterweave import NoseHoover,IsotropicNPT,TriclinicNPT,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=model()
        expected=list(velocity_verlet(s,[p],.0001,6,virial=True))
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.3,.4),angular_velocities=((.1,.2,.3),)*2)),
                ('body',dict(semiaxes=((.3,.4,.5),)*2,angular_momenta=((.01,.02,.03),)*2))):
            for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),
                    dict(npt=TriclinicNPT(.1,.001,.3,1.)),dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy')),
                    dict(thermostat=Langevin(.1,.3,81))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=[p],dt=.0001,steps=6,pressure=True,**geometry,**bath))
                for a,b in zip(frames[1:],frames):
                    if a.step%p.every:np.testing.assert_array_equal(a.charges,b.charges)
                if kind=='point' and not bath:
                    for a,(state,result) in zip(frames,expected):
                        np.testing.assert_array_equal(a.charges,state.charges)
                        np.testing.assert_allclose(a.positions,state.positions,rtol=0.,atol=1e-15)
                for mid in (2,3,4):
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'schedule.npz';save_checkpoint(path,frames[mid]);actual=list(restart(path,steps=6-mid,pressure=True))
                    for a,b in zip(actual,frames[mid:]):
                        for name in ('positions','velocities','forces','charges','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_protocol_global_clock_and_deleted_nested_overlap_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);params=root/'params';gauss=root/'gauss';source=root/'run.json'
            params.write_text('1 3 25 1\n2 7 28 1.2\n');gauss.write_text('1 .224\n2 .5434\n')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,charges=s.charges,box=(26.,)*3,dt=.001,potentials=[dict(style='scheduled_charges',every=4,
                    model=dict(style='qtpie',file=params.name,gaussian_file=gauss.name,cutoff=8.,field=(.1,-.03,.02)))],
                stages=[dict(name='free',steps=5),dict(name='warm',steps=4,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source);self.assertIn(params,run.source_paths);self.assertIn(gauss,run.source_paths)
            params.unlink();gauss.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
            for a,b in zip(frames[1:],frames):
                if a.step%4:np.testing.assert_array_equal(a.charges,b.charges)
            self.assertTrue(any(f.step==8 for f in frames))
            for mid in (3,5):
                path=root/'saved.npz';save_checkpoint(path,frames[mid]);actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-mid)
                for a,b in zip(actual,frames[mid:]):
                    for name in ('positions','velocities','forces','charges'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()
