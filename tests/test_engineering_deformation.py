"""Frozen engineering strain reference and explicit endpoint cell helpers."""

from dataclasses import replace
from decimal import Decimal,localcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellDeformation,Cell,ZeroPair
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class EngineeringRateLaw(TestCase):
    def test_independent_initial_engineering_matrix_and_reference_retention(self):
        s=system();p=CellDeformation.from_state(s,axial_rates=(('x','erate',.02),('y','erate',-.01)),tilt_rates=(('xy','erate',.015),('xz','erate',-.005)));dt=.004;actual=p.response(s,dt).state
        with localcontext() as context:
            context.prec=100;D=Decimal
            for row,expected in zip(actual.positions,s.positions):
                x,y,z=map(D,expected);target=(x+D(.02)*D(dt)*x+D(.015)*D(dt)*y-D(.005)*D(dt)*z,y-D(.01)*D(dt)*y,z)
                for a,b in zip(row,target):self.assertAlmostEqual(a,float(b),delta=3e-15)
        second=p.response(actual,dt).state;self.assertAlmostEqual(second.cell.lengths[0],8.+2*.02*8.*dt,delta=3e-15);self.assertAlmostEqual(second.cell.tilts[0],2*.015*9.*dt,delta=3e-15);self.assertEqual(p.reference_lengths,s.cell.lengths);self.assertEqual(potential_from_spec(potential_spec(p)),p)
        with self.assertRaises(ValueError):CellDeformation((('x','erate',.02),))
        for reference in ((1.,2.),(1.,2.,0.),(1.,2.,float('nan'))):
            with self.assertRaises(ValueError):CellDeformation((('x','erate',.02),),reference_lengths=reference)

    def test_target_cell_rates_endpoints_selection_and_unchanged_cell(self):
        s=system();target=Cell((8.1,8.9,10.2),(.3,-.2,.1));p=CellDeformation.to_cell(s,target,.25);actual=p.response(s,.25).state
        for a,b in zip(actual.cell.lengths+actual.cell.tilts,target.lengths+target.tilts):self.assertAlmostEqual(a,b,delta=3e-15)
        for x,row in zip(s.positions,actual.positions):
            expected=target.cartesian(s.cell.fractional(x))
            for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=3e-15)
        self.assertEqual(CellDeformation.to_cell(s,s.cell,1.).response(s,.1).state,s)
        with self.assertRaises(ValueError):CellDeformation.to_cell(s,target,0.)
        with self.assertRaises(ValueError):CellDeformation.to_cell(s,replace(target,periodic=(False,True,True)),.25)

    def test_run_file_captures_reference_before_inputs_are_removed(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),dict(style='cell_deformation',axial_rates=[['x','erate',.02]],tilt_rates=[['xy','erate',.015]])],dt=.001,steps=4);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();p=run.potentials[1];self.assertEqual(p.reference_lengths,s.cell.lengths);self.assertEqual(potential_from_spec(potential_spec(p)),p)


@skipUnless(np is not None,'NumPy is optional')
class EngineeringRateDynamics(TestCase):
    def test_variable_dt_reference_cell_and_complete_deleted_input_protocol(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellDeformation.from_state(s,axial_rates=(('x','erate',.02),),tilt_rates=(('xy','erate',.015),))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[potential_spec(ZeroPair(3.5)),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertAlmostEqual(frames[-1].settings.cell.lengths[0],8.+.02*8.*.011,delta=4e-15);self.assertAlmostEqual(frames[-1].settings.cell.tilts[0],.015*9.*.011,delta=4e-15)
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.protocol_state,b.protocol_state);self.assertEqual(a.settings.potentials,b.settings.potentials)
