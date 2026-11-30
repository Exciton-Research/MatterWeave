"""Polynomial targets, absolute-step clocks and complete changing-cell state."""

from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellPolynomial,Morse,Cell,State
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class CellPolynomialLaw(TestCase):
    def test_quadratic_affine_targets_and_volume(self):
        from dataclasses import replace
        s=system();p=CellPolynomial.from_state(s,axial=(('x',(.2,-.1,.03)),),tilt=(('xy',(-.3,.1)),),volume_axes=('y','z'))
        for step in (0,1,2,5):
            t=step*.25;current=p.response(replace(s,step=step),.25).state;x=8.+.2*t-.1*t*t+.03*t*t*t;scale=(8./x)**.5
            for a,b in zip(current.cell.lengths,(x,9.*scale,10.*scale)):self.assertAlmostEqual(a,b,delta=3e-15)
            self.assertAlmostEqual(current.cell.tilts[0],-.3*t+.1*t*t,delta=3e-16);self.assertAlmostEqual(current.cell.volume,720.,delta=3e-12)
            for before,after in zip(s.positions,current.positions):
                for a,b in zip(current.cell.fractional(after),s.cell.fractional(before)):self.assertAlmostEqual(a,b,delta=3e-16)
        self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_dimensional_underflow_exact_cancellation_and_bounded_coefficients(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)),step=1);p=CellPolynomial.from_state(s,axial=(('x',(0.,1e300)),),remap='none',start_step=0);r=p.response(s,1e-300);self.assertAlmostEqual(r.state.positions[0][0]/5e-301,1.,delta=3e-15)
        p=CellPolynomial((8.,9.,10.),axial=(('x',(float(2**800),-float(2**300))),));self.assertEqual(p.target(2**500,1.).lengths,(8.,9.,10.))
        p=CellPolynomial((8.,9.,10.),axial=(('x',(0.,)*15+(1.,)),));self.assertEqual(p.target(1,.5).lengths[0],8.+2.**-16)
        for options in ({'axial':(('x',()),)},{'axial':(('x',(0.,)*17),)},{'axial':(('x',(float('inf'),)),)},{'volume_axes':(1,)},{'volume_axes':('x',)},{'start_step':True},{'particles':(True,)}):
            with self.assertRaises(ValueError):CellPolynomial((8.,9.,10.),**dict(dict(axial=(('x',(.2,)),)),**options))
        p=CellPolynomial((8.,9.,10.),axial=(('x',(-9.,)),))
        with self.assertRaises(ValueError):p.target(1,1.)

    def test_run_file_embeds_reference_and_step_based_time(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=(.3,-.2,.1),potentials=[dict(style='zero_pair',cutoff=3.5),dict(style='cell_polynomial',axial=[['x',[.2,-.1]]],tilt=[['xy',[.1]]],volume_axes=['y','z'])],dt=.001,steps=2);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();p=run.potentials[1];self.assertEqual(p.reference_lengths,s.cell.lengths);self.assertEqual(p.reference_tilts,(.3,-.2,.1));self.assertAlmostEqual(p.target(2,.25).lengths[0],8.075,delta=3e-15)


@skipUnless(np is not None,'NumPy is optional')
class CellPolynomialDynamics(TestCase):
    def test_point_sphere_body_baths_and_pressure_free_checkpoints(self):
        from matterweave import NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellPolynomial.from_state(s,axial=(('x',(.2,-.1,.03)),),tilt=(('xy',(.1,-.02)),),volume_axes=('y','z'),particles=(0,1))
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
        s=system();p=CellPolynomial.from_state(s,axial=(('x',(.2,-.1,.03)),),tilt=(('xy',(.1,-.02)),),volume_axes=('y','z'))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for f in frames:self.assertAlmostEqual(f.settings.cell.volume,s.cell.volume,delta=3e-12)
            for f in frames:
                if f.step>3:self.assertEqual(f.settings.cell,p.target(f.step,f.settings.dt))
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)
