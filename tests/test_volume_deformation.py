"""Volume-preserving strain, frozen aspect ratios and complete changing-cell state."""

from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellDeformation,Morse
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class VolumeDeformationLaw(TestCase):
    def test_one_and_two_free_axes_against_independent_decimal_cell(self):
        s=system()
        for free in (('z',),('y','z')):
            axial=(('x','erate',.02),('y','vel',-.1)) if len(free)==1 else (('x','trate',.02),);p=CellDeformation.from_state(s,axial_rates=axial,volume_axes=free);actual=p.response(s,.004).state
            with localcontext() as context:
                context.prec=100;D=Decimal;volume=D(8)*D(9)*D(10);x=D(8)+D(.02)*D(8)*D(.004) if len(free)==1 else D(8)*(D(.02)*D(.004)).exp();y=D(9)+D(-.1)*D(.004) if len(free)==1 else D(9)*(D(8)/x).sqrt();z=volume/(x*y);expected=(x,y,z)
                for a,b in zip(actual.cell.lengths,expected):self.assertAlmostEqual(a,float(b),delta=3e-15)
            self.assertAlmostEqual(actual.cell.volume/s.cell.volume,1.,delta=3e-15)
            if len(free)==2:self.assertAlmostEqual(actual.cell.lengths[1]/actual.cell.lengths[2],9./10,delta=3e-15)
            self.assertEqual(potential_from_spec(potential_spec(p)),p)
        for options in ({'volume_axes':('x',)},{'volume_axes':('y','y')},{'volume_axes':('x','y','z')},{'volume_axes':('y','z'),'reference_lengths':None}):
            with self.assertRaises(ValueError):CellDeformation((('x','vel',.1),),**options)

    def test_run_file_freezes_initial_volume_and_resolves_reference(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),dict(style='cell_deformation',axial_rates=[['x','trate',.02]],volume_axes=['y','z'])],dt=.001,steps=2);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();p=run.potentials[1];self.assertEqual(p.reference_lengths,s.cell.lengths);first=p.response(s,.001).state;second=p.response(first,.002).state;self.assertAlmostEqual(second.cell.volume,s.cell.volume,delta=3e-12)


@skipUnless(np is not None,'NumPy is optional')
class VolumeDeformationDynamics(TestCase):
    def test_point_sphere_body_baths_and_pressure_free_checkpoints(self):
        from matterweave import NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellDeformation.from_state(s,axial_rates=(('x','trate',.02),),tilt_rates=(('xy','erate',.015),),volume_axes=('y','z'),particles=(0,1))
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
        s=system();p=CellDeformation.from_state(s,axial_rates=(('x','erate',.02),),volume_axes=('y','z'))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for f in frames:self.assertAlmostEqual(f.settings.cell.volume,s.cell.volume,delta=3e-12)
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)
