"""Flow temperature, source bias composition and unchanged snapshot metadata."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,CellFlow,flow_velocity_bias,flow_kinetics,flow_temperature_rescaling,rescale_flow_temperature
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


def snapshot(frame):
    return State(tuple(range(len(frame.positions))),tuple(frame.settings.masses),frame.positions,frame.velocities,frame.settings.cell or Cell(frame.settings.box),types=frame.types,charges=frame.charges,step=frame.step)


class FlowThermalLaw(TestCase):
    def test_independent_bias_and_tensor_with_partial_com_and_images(self):
        s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1)));p=CellFlow((.02,-.015,-.005),(.015,-.007,.011));D=Decimal
        for selected in (s.ids,(0,1)):
            for axes,com in (((True,True,True),False),((True,False,True),False),((True,True,True),True)):
                with localcontext() as context:
                    context.prec=100;bias=[];thermal=[];mass=[]
                    for pid,row,velocity,m in zip(s.ids,s.positions,s.velocities,s.masses):
                        x,y,z=map(D,row);gx,gy,gz=map(D,p.axial_rates);xy,xz,yz=map(D,p.shear_rates);field=(x*gx+y*xy+z*xz-D(s.cell.lengths[0])*gx/2,y*gy+z*yz-D(s.cell.lengths[1])*gy/2,z*gz-D(s.cell.lengths[2])*gz/2);bias.append(tuple(map(float,field)) if pid in selected else (0.,)*3)
                        if pid in selected:thermal.append(tuple(D(v)-b for v,b in zip(velocity,field)));mass.append(D(m))
                    if com:
                        center=tuple(sum(m*v[k] for m,v in zip(mass,thermal))/sum(mass) for k in range(3));thermal=[tuple(a-b for a,b in zip(v,center)) for v in thermal]
                    tensor=tuple(sum(m*v[i]*v[j] for m,v in zip(mass,thermal)) if axes[i] and axes[j] else D(0) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));energy=sum(tensor[:3])/2;temperature=2*energy/(sum(axes)*(len(selected)-1))
                actual=flow_kinetics(s,p,ids=iter(selected),axes=axes,remove_com=com);field=flow_velocity_bias(s,p,ids=iter(selected))
                for a,b in zip(actual.tensor,tensor):self.assertAlmostEqual(a,float(b),delta=3e-16)
                self.assertAlmostEqual(actual.temperature,float(temperature),delta=3e-16);self.assertAlmostEqual(actual.energy,float(energy),delta=3e-16)
                for a,b in zip(field,bias):
                    for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-16)
        translated=replace(s,positions=tuple(tuple(x+a for x,a in zip(row,s.cell.vectors[0])) for row in s.positions))
        for a,b in zip(flow_velocity_bias(s,p),flow_velocity_bias(translated,p)):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-16)
        self.assertNotEqual(flow_velocity_bias(translated,p,wrapped=False),flow_velocity_bias(s,p,wrapped=False))

    def test_finite_bias_after_overflowing_origin_and_fractional_coordinates(self):
        s=State((0,),(1.,),((5e307,0.,0.),),((.1,0.,0.),),Cell((1e308,1e-154,1e-154)));p=CellFlow((1e308,0.,0.));self.assertEqual(flow_velocity_bias(s,p),((0.,0.,0.),));self.assertAlmostEqual(flow_kinetics(s,p,extra_dof=0).energy,.005,delta=3e-18)
        s=State((0,),(1.,),((1e300,3e299,.3),),((.1,0.,0.),),Cell((1e-300,1e300,1.),(1e300,0.,0.)));p=CellFlow((1e-300,0.,0.));self.assertAlmostEqual(flow_velocity_bias(s,p,origin_velocity=(0.,0.,0.))[0][0],.3,delta=3e-15)

    def test_rescaling_preserves_flow_com_inactive_axes_and_all_metadata(self):
        p=CellFlow((.02,-.015,-.005),(.015,-.007,.011))
        for geometry in ('point','sphere','body'):
            s=system()
            if geometry=='sphere':s=replace(s,radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4)
            if geometry=='body':s=replace(s,semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4)
            result=flow_temperature_rescaling(s,p,.03,ids=iter((0,1)),axes=(True,False,True),remove_com=True);self.assertAlmostEqual(result.after.temperature,.03,delta=3e-15);self.assertEqual(rescale_flow_temperature(s,p,.03,ids=(0,1),axes=(True,False,True),remove_com=True),result.state)
            for field in fields(s):
                if field.name!='velocities':self.assertEqual(getattr(s,field.name),getattr(result.state,field.name))
            for i in range(4):
                if i not in (0,1):self.assertEqual(result.state.velocities[i],s.velocities[i])
                self.assertEqual(result.state.velocities[i][1],s.velocities[i][1])
            zero=flow_temperature_rescaling(s,p,0.,ids=(0,1));self.assertLess(zero.after.temperature,1e-30)

    def test_guards_and_public_exports(self):
        s=system();p=CellFlow()
        for options in ({'wrapped':1},{'origin_velocity':(0.,0.)},{'ids':(999,)},{'max_atoms':1}):
            with self.assertRaises(ValueError):flow_velocity_bias(s,p,**options)
        with self.assertRaises(ValueError):flow_velocity_bias(replace(s,cell=None),p)
        with self.assertRaises(ValueError):flow_velocity_bias(s,object())
        with self.assertRaises(ValueError):flow_temperature_rescaling(s,p,-.1)
        scope={};exec('from matterweave import *',scope)
        for name in ('CellOscillation','CellPolynomial','CellSchedule','CellFlow','flow_velocity_bias','flow_kinetics','flow_temperature_rescaling','rescale_flow_temperature','EIM','EmbeddedIon','group_torque'):self.assertTrue(callable(scope[name]))


@skipUnless(np is not None,'NumPy is optional')
class FlowThermalDynamics(TestCase):
    def test_observation_leaves_point_sphere_body_phase_and_checkpoint_unchanged(self):
        from matterweave import Morse
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellFlow((.02,-.015,-.005),(.015,-.007,.011))
        for geometry in ('point','sphere','body'):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};frames=[]
            for f in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),p],dt=.001,steps=5,pressure=False,**extra):
                before=f.velocities.copy();actual=flow_kinetics(snapshot(f),p);self.assertGreaterEqual(actual.temperature,0.);np.testing.assert_array_equal(before,f.velocities);frames.append(f)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=False))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces','quaternions','angular_momenta','torques','angular_velocities'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(flow_kinetics(snapshot(a),p),flow_kinetics(snapshot(b),p))
