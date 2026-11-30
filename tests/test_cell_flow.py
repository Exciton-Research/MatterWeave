"""Constant homogeneous flow, absolute-step clocks and complete changing-cell state."""

from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellFlow,Morse,Cell,State
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


from decimal import Decimal,localcontext


def cell_oracle(cell,axial,shear,dt):
    with localcontext() as context:
        context.prec=100;D=Decimal;t=D(dt);a=tuple(D(r)*t for r in axial);off=tuple(D(r)*t for r in shear);ex=tuple(x.exp() for x in a)
        def divided(x,y):return x.exp() if x==y else (x.exp()-y.exp())/(x-y)
        if a[0]==a[1]==a[2]:second=ex[0]/2
        elif len(set(a))==3:second=(divided(a[1],a[2])-divided(a[0],a[1]))/(a[2]-a[0])
        else:
            repeated=next(x for x in a if a.count(x)==2);other=next(x for x in a if x!=repeated);difference=other-repeated;second=(other.exp()-repeated.exp()*(1+difference))/(difference*difference)
        e10=off[0]*divided(a[0],a[1]);e21=off[2]*divided(a[1],a[2]);e20=off[1]*divided(a[0],a[2])+off[0]*off[2]*second;x,y,z=map(D,cell.lengths);xy,xz,yz=map(D,cell.tilts);return tuple(map(float,(x*ex[0],y*ex[1],z*ex[2],xy*ex[0]+y*e10,xz*ex[0]+yz*e10+z*e20,yz*ex[1]+z*e21)))


class CellFlowLaw(TestCase):
    def test_independent_constant_flow_matrix_and_gradient(self):
        from dataclasses import replace
        s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1)))
        for rates in ((.02,.02,.02),(.02,-.015,-.005),(.02,0.,0.),(0.,.02,0.),(0.,0.,.02)):
            p=CellFlow(rates,(.015,-.007,.011));actual=p.response(s,.004).state;expected=cell_oracle(s.cell,p.axial_rates,p.shear_rates,.004)
            for a,b in zip(actual.cell.lengths+actual.cell.tilts,expected):self.assertAlmostEqual(a,b,delta=3e-15)
            for before,after in zip(s.positions,actual.positions):
                for a,b in zip(s.cell.fractional(before),actual.cell.fractional(after)):self.assertAlmostEqual(a,b,delta=3e-16)
            self.assertEqual(p.velocity_gradient,((rates[0],0.,0.),(.015,rates[1],0.),(-.007,.011,rates[2])));self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_scaled_exponentials_large_shear_and_finite_small_increment(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)));r=CellFlow((1e-300,0.,0.),remap='none').response(s,1e-300);self.assertAlmostEqual(r.state.positions[0][0]/5e-301,1.,delta=3e-15)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-300,1e-300)));r=CellFlow(shear_rates=(1e300,0.,0.)).response(s,1e300);self.assertAlmostEqual(r.state.cell.tilts[0]/1e300,1.,delta=3e-15)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-300,1e-300)));r=CellFlow(shear_rates=(1.,-.5e300,1.)).response(s,1e300);self.assertEqual(r.state.cell.tilts[1],0.);self.assertAlmostEqual(r.state.cell.tilts[0],1.,delta=3e-15);self.assertAlmostEqual(r.state.cell.tilts[2],1.,delta=3e-15)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e-300,1e300,1.)));r=CellFlow((1000.,-1000.,0.),remap='none').response(s,1.)
        with localcontext() as context:
            context.prec=100;expected=(Decimal(1e-300)*Decimal(1000).exp(),Decimal(1e300)*Decimal(-1000).exp())
            for a,b in zip(r.state.cell.lengths,expected):self.assertAlmostEqual(a/float(b),1.,delta=3e-15)
        for options in ({'axial_rates':(1.,2.)},{'shear_rates':(0.,float('nan'),0.)},{'particles':(True,)},{'remap':'v'}):
            with self.assertRaises(ValueError):CellFlow(**options)
        with self.assertRaises(ValueError):CellFlow((2000.,0.,0.)).response(system(),1.)

    def test_run_file_resolves_embedded_flow(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),dict(style='cell_flow',axial_rates=[.02,-.015,-.005],shear_rates=[.015,-.007,.011])],dt=.001,steps=2);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();p=run.potentials[1];self.assertEqual(p.axial_rates,(.02,-.015,-.005));self.assertEqual(p.shear_rates,(.015,-.007,.011))


@skipUnless(np is not None,'NumPy is optional')
class CellFlowDynamics(TestCase):
    def test_point_sphere_body_baths_and_pressure_free_checkpoints(self):
        from matterweave import NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellFlow((.02,-.015,-.005),(.015,-.007,.011),particles=(0,1))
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
        s=system();p=CellFlow((.02,-.015,-.005),(.015,-.007,.011))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for f in frames:self.assertAlmostEqual(f.settings.cell.volume,s.cell.volume,delta=3e-12)
            for f in frames:
                if f.step>3:
                    expected=cell_oracle(s.cell,p.axial_rates,p.shear_rates,.003+(f.step-3)*.002)
                    for actual,reference in zip(f.settings.cell.lengths+f.settings.cell.tilts,expected):self.assertAlmostEqual(actual,reference,delta=3e-14)
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)
