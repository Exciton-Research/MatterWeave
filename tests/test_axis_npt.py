"""Selected/coupled pressure axes, conservative work and exact continuation."""

from dataclasses import replace
from itertools import combinations
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import AxisNPT,AnisotropicNPT,Cell,LennardJones,Morse,GayBerne
from matterweave.npt import npt_from_spec

try:
    import numpy as np
except ImportError:
    np = None


class Settings(TestCase):
    def test_axis_coupling_and_cell_validation(self):
        p = AxisNPT(.5,.01,.2,1.,axes=('z','x'),couple='xz')
        self.assertEqual(p.axes,('x','z'))
        self.assertEqual(p._groups,((0,2),))
        self.assertEqual(npt_from_spec(dict(mode='axes',temperature=.5,pressure=.01,tdamp=.2,pdamp=1.,axes=['z','x'],couple='xz')),p)
        p.validate_cell(Cell((8.,2.,8.),periodic=(True,False,True)))
        for change in (dict(axes=()),dict(axes=('x','x')),dict(axes=('w',)),dict(axes=None),
                       dict(couple='yx'),dict(couple='xy'),dict(axes=('y',),couple='xyz')):
            with self.assertRaises(ValueError):
                replace(p,**change)
        for cell in (Cell((8.,8.,8.),periodic=(True,True,False)),Cell((8.,8.,8.),(.1,0.,0.))):
            with self.assertRaises(ValueError):
                p.validate_cell(cell)


@skipUnless(np is not None,'requires arrays extra')
class AxisRuns(TestCase):
    def system(self):
        x = np.array([(3.+1.4*i,3.+1.4*j,3.+1.4*k) for i in range(2) for j in range(2) for k in range(2)])
        v = np.random.default_rng(741).normal(0.,.15,x.shape)
        return x,v,Cell((8.,9.,10.))

    def controls(self):
        for count in (1,2,3):
            for axes in combinations('xyz',count):
                couples = ['none']+[c for c in ('xy','xz','yz','xyz') if set(c).issubset(axes)]
                for couple in couples:
                    yield axes,couple

    def test_analytic_piston_kick_scaling_and_restart_validation(self):
        from matterweave.npt import _AxisIntegrator
        p = AxisNPT(.5,.1,.2,2.,axes=('x','z'),couple='xz')
        mechanism = _AxisIntegrator(p,2,.01,None)
        rates = mechanism._piston_kick((0.,0.,0.),(8.,2.,1.),(4.,-3.,2.,0.,0.,0.),(2.,2.,2.))
        expected = .005*(7.5+11./6.-.8)/6.
        self.assertEqual(rates,(expected,0.,expected))
        scale = mechanism._velocity_scale(rates)
        self.assertAlmostEqual(scale[0],exp(-.005*(expected+2*expected/6.)),places=15)
        self.assertAlmostEqual(scale[1],exp(-.005*(2*expected/6.)),places=15)
        for invalid in ((0.,.1,.2,.1,0.),(0.,.1,0.,.2,0.)):
            with self.assertRaises(ValueError):
                _AxisIntegrator(p,2,.01,invalid)

    def test_all_fourteen_axis_coupling_combinations_and_chains(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x,v,cell = self.system()
        for axes,couple in self.controls():
            for chains in ({},dict(tchain=3,pchain=2,tloop=2,ploop=2)):
                p = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple,**chains)
                frames = list(periodic_md(x,v,cell,model=LennardJones(cutoff=2.5),npt=p,dt=.0002,steps=6,pressure=True))
                last = frames[-1]
                for i,a in enumerate('xyz'):
                    if a not in axes:
                        self.assertEqual(last.settings.box[i],cell.lengths[i])
                        self.assertEqual(last.npt_rates[i+1],0.)
                for group in p._groups:
                    for i in group:
                        self.assertEqual(last.npt_rates[i+1],last.npt_rates[group[0]+1])
                        self.assertAlmostEqual(last.settings.box[i]/cell.lengths[i],last.settings.box[group[0]]/cell.lengths[group[0]],places=14)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','npt_rates'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        np.testing.assert_array_equal(a.settings.box,b.settings.box)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.settings.npt,p)

    def test_full_axis_limit_reproduces_anisotropic_mode_exactly(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.system()
        options = dict(model=LennardJones(cutoff=2.5),dt=.0002,steps=20,pressure=True)
        first = list(periodic_md(x,v,cell,npt=AnisotropicNPT(.5,.01,.2,1.),**options))
        second = list(periodic_md(x,v,cell,npt=AxisNPT(.5,.01,.2,1.),**options))
        for a,b in zip(first,second):
            for name in ('positions','velocities','forces','npt_rates'):
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            self.assertEqual(a.extended_energy,b.extended_energy)

    def test_partial_periodicity_open_width_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x = np.array([(3.+i,3.+j,.2+.6*k) for i in range(2) for j in range(2) for k in range(2)])
        v = np.ones_like(x)*.1
        cell = Cell(np.array([8.,8.,1.]),periodic=(True,True,False))
        p = AxisNPT(.5,.01,.2,1.,axes=('x','y'),couple='xy')
        kwargs = dict(model=LennardJones(epsilon=.001,sigma=.2,cutoff=2.5),npt=p,dt=.0001,steps=6,pressure=True)
        frames = list(periodic_md(x,v,cell,**kwargs))
        for frame in frames:
            self.assertEqual(frame.settings.cell.periodic,(True,True,False))
            self.assertEqual(frame.settings.box[2],1.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'restart.npz'
            for index in (0,2):
                save_checkpoint(path,frames[index])
                for a,b in zip(restart(path,steps=6-index,pressure=True),frames[index:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.settings.cell,b.settings.cell)
                    self.assertEqual(a.extended_energy,b.extended_energy)
        with self.assertRaisesRegex(ValueError,'periodic'):
            list(periodic_md(x,v,cell,npt=replace(p,axes=('z',),couple='none'),steps=1))
        for rotation in (dict(radii=np.full(8,.05),angular_velocities=np.tile((.1,.2,.3),(8,1))),
                         dict(semiaxes=np.tile((.1,.12,.15),(8,1)),angular_momenta=np.tile((.001,.002,.003),(8,1)))):
            frames = list(periodic_md(x,v,cell,npt=p,potentials=[Morse(depth=.1,alpha=1.,length=1.,cutoff=2.5)],
                                      dt=.0001,steps=4,pressure=True,**rotation))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'body.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                    self.assertEqual(a.settings.cell.periodic,(True,True,False))
                    self.assertEqual(a.settings.box[2],1.)
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.velocities,b.velocities)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_partial_axis_mtk_extended_energy_converges_with_timestep(self):
        from matterweave.array_md import periodic_md
        x = np.array([(3.+i,3.+j,3.+k) for i in range(2) for j in range(2) for k in range(2)])
        v = np.random.default_rng(918).normal(0.,1.,x.shape)*np.array([.2,.5,1.])
        for axes,couple in ((('x',),'none'),(('x','y'),'xy'),(('x','y','z'),'xy')):
            errors = []
            p = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple)
            for dt in (.004,.002,.001):
                frames = list(periodic_md(x,v,(8.,9.,10.),npt=p,dt=dt,steps=round(.1/dt)))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertGreater(errors[0]/errors[1],3.8)
            self.assertGreater(errors[1]/errors[2],3.8)

    def test_sphere_and_ellipsoid_pressure_modes_and_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x,v,cell = self.system()
        for axes,couple in ((('x',),'none'),(('x','y'),'xy'),(('x','y','z'),'xz')):
            p = AxisNPT(.5,.01,.2,1.,axes=axes,couple=couple,tchain=2,pchain=2)
            for kind in ('sphere','ellipsoid'):
                if kind == 'sphere':
                    rotation = dict(radii=np.full(8,.3),angular_velocities=np.tile((.1,.2,.3),(8,1)))
                    terms = [Morse(depth=.1,alpha=1.,length=1.3,cutoff=2.5)]
                else:
                    rotation = dict(semiaxes=np.tile((.3,.4,.5),(8,1)),quaternions=np.tile((1.,0.,0.,0.),(8,1)),
                                    angular_momenta=np.tile((.01,.02,.03),(8,1)))
                    terms = [GayBerne(((1,1,.1,.7,2.5),),((1,1.,.8,.5),))]
                frames = list(periodic_md(x,v,cell,potentials=terms,npt=p,dt=.0001,steps=6,pressure=True,**rotation))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','npt_rates','angular_momenta','angular_velocities','quaternions','torques'):
                            if getattr(a,name) is not None:
                                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_protocol_changes_controlled_axes_and_preserves_ramp(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        x,v,cell = self.system()
        data = dict(version=1,positions=x.tolist(),velocities=v.tolist(),box=cell.lengths,dt=.0001,
            potentials=[dict(style='morse',depth=.1,alpha=1.,length=1.3,cutoff=2.5)],
            stages=[dict(name='first',steps=3,npt=dict(mode='axes',temperature=.5,pressure=.01,tdamp=.2,pdamp=1.,axes=['x'])),
                    dict(name='second',steps=4,npt=dict(mode='axes',temperature=.5,pressure=.01,tdamp=.2,pdamp=1.,
                        axes=['x','y'],couple='xy',final_temperature=.7,final_pressure=.02,ramp_steps=4))])
        with TemporaryDirectory() as tmp:
            path,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            path.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(path),pressure=True))
            save_checkpoint(checkpoint,frames[2])
            path.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.settings.box,b.settings.box)
                self.assertEqual(a.extended_energy,b.extended_energy)
                self.assertEqual(a.settings.npt,b.settings.npt)
