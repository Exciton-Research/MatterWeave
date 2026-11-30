"""Piecewise linear targets, absolute-step clocks and complete changing-cell state."""

from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellSchedule,Morse,Cell,State
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class CellScheduleLaw(TestCase):
    def test_knots_affine_volume_and_held_geometry(self):
        from dataclasses import replace
        s=system();p=CellSchedule.from_state(s,(0.,.012,.028,.04),axial=(('x',(0.,.2,-.1,.05)),),tilt=(('xy',(0.,.1,-.05,.025)),),volume_axes=('y','z'))
        for time,displacement in ((0.,0.),(.006,.1),(.012,.2),(.028,-.1),(.04,.05),(.1,.05)):
            current=p.response(replace(s,step=1),time if time else .001).state if time else s;x=8.+displacement;scale=(8./x)**.5
            for a,b in zip(current.cell.lengths,(x,9.*scale,10.*scale)):self.assertAlmostEqual(a,b,delta=3e-15)
            self.assertAlmostEqual(current.cell.volume,720.,delta=3e-12)
            for before,after in zip(s.positions,current.positions):
                for a,b in zip(current.cell.fractional(after),s.cell.fractional(before)):self.assertAlmostEqual(a,b,delta=3e-16)
        current=p.response(replace(s,step=100),.001).state;initial=current
        for step in range(101,201):current=p.response(replace(current,step=step),.001).state
        self.assertEqual(current.cell,initial.cell);self.assertEqual(current.positions,initial.positions);self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_small_phase_large_clock_and_bounded_schedule(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)),step=1);p=CellSchedule.from_state(s,(0.,1e300),axial=(('x',(0.,1e300)),),remap='none',start_step=0);r=p.response(s,1e-300);self.assertAlmostEqual(r.state.positions[0][0]/5e-301,1.,delta=3e-15)
        p=CellSchedule((8.,9.,10.),(0.,1.),axial=(('x',(0.,.2)),));self.assertEqual(p.target(2**2000,1.).lengths,(8.2,9.,10.))
        for times,axial in (((0.,),(('x',(0.,)),)),((0.,0.),(('x',(0.,.1)),)),((0.,-1.),(('x',(0.,.1)),)),((0.,1.),(('x',(.1,.2)),)),((0.,1.),(('x',(0.,)),)),((0.,float('inf')),(('x',(0.,.1)),)),(tuple(range(4097)),(('x',(0.,)*4097),))):
            with self.assertRaises(ValueError):CellSchedule((8.,9.,10.),times,axial=axial)
        from dataclasses import replace
        p=CellSchedule.from_state(system(),(0.,.25,.5,1.),axial=(('x',(0.,-9.,0.,.1)),));self.assertEqual(p.response(replace(system(),step=2),.25).state.cell,system().cell)
        collapse=CellSchedule((8.,9.,10.),(0.,1.),axial=(('x',(0.,-9.)),))
        with self.assertRaises(ValueError):collapse.target(1,1.)

    def test_run_file_embeds_reference_and_schedule(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=(.3,-.2,.1),potentials=[dict(style='zero_pair',cutoff=3.5),dict(style='cell_schedule',times=[0.,1.],axial=[['x',[0.,.2]]],tilt=[['xy',[0.,.1]]],volume_axes=['y','z'])],dt=.001,steps=2);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();p=run.potentials[1];self.assertEqual(p.reference_lengths,s.cell.lengths);self.assertEqual(p.reference_tilts,(.3,-.2,.1));self.assertEqual(p.times,(0.,1.));self.assertEqual(p.target(1,.5).lengths[0],8.1)


@skipUnless(np is not None,'NumPy is optional')
class CellScheduleDynamics(TestCase):
    def test_point_sphere_body_baths_and_pressure_free_checkpoints(self):
        from matterweave import NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellSchedule.from_state(s,(0.,.012,.028,.04),axial=(('x',(0.,.2,-.1,.05)),),tilt=(('xy',(0.,.1,-.05,.025)),),volume_axes=('y','z'),particles=(0,1))
        for geometry,bath,observed in product(('point','sphere','body'),('nve','nvt','langevin'),(False,True)):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),p],dt=.001,steps=5,pressure=observed,**extra,**options))
            for f in frames:self.assertAlmostEqual(f.settings.cell.volume,s.cell.volume,delta=3e-12)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=observed))
                for a,b in zip(tail,frames[2:]):
                    for name in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_variable_dt_protocol_preserves_reference_volume(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellSchedule.from_state(s,(0.,.012,.028,.04),axial=(('x',(0.,.2,-.1,.05)),),tilt=(('xy',(0.,.1,-.05,.025)),),volume_axes=('y','z'))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for f in frames:self.assertAlmostEqual(f.settings.cell.volume,s.cell.volume,delta=3e-12)
            for f in frames:
                if f.step>3:self.assertEqual(f.settings.cell,p.target(f.step,f.settings.dt))
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)
