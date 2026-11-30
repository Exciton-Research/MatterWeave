"""Bounded spatial/time torque expressions and serialized spin continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,IntrinsicTorque,BlockRegion,MovingRegion,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


class TorqueFieldsPhysics(TestCase):
    def test_context_mixed_components_parameters_and_zero_based_ids(self):
        s=shaped(fixture(),'sphere');s=replace(s,step=3,types=(1,2,3,4),charges=(.1,.2,.3,.4));p=IntrinsicTorque(('drive*(1+.01*s)*x/mass','q+vx+vy+vz','id+type'),parameters=(('drive',.02),));r=evaluate(s,(p,))
        for i,row in enumerate(r.torques):
            expected=(.02*1.03*s.positions[i][0]/s.masses[i],s.charges[i]+sum(s.velocities[i]),s.ids[i]+s.types[i])
            for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=4*ulp(b))
        self.assertEqual(r.energy,0.);self.assertEqual(r.forces,((0.,)*3,)*4)

    def test_wrapped_unwrapped_coordinates_tilt_and_permutation(self):
        from matterweave.velocity_initialization import _position
        s=shaped(fixture(),'body');s=replace(s,cell=Cell((8.,)*3,(1.,-.5,.25)),positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)));p=IntrinsicTorque(('x+2*y+3*z','xu+yu+zu','mass*type'));r=evaluate(s,(p,))
        for i,row in enumerate(r.torques):
            x,y,z=_position(s,i,True);self.assertEqual(row[0],x+2*y+3*z);self.assertEqual(row[1],sum(s.positions[i]))
        order=(2,0,3,1);self.assertEqual(evaluate(permuted(s,order),(p,)).torques,tuple(r.torques[i] for i in order));s=replace(s,cell=Cell((.1,.1,.1)),positions=((1e308,)*3,)*4);self.assertTrue(all(v>=0 for row in evaluate(s,(IntrinsicTorque(('x','y','z')),)).torques for v in row))

    def test_inactive_and_region_excluded_singularities_are_not_evaluated(self):
        s=shaped(fixture(),'sphere');s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));p=IntrinsicTorque(('1/x',0.,0.),region=BlockRegion((1.,8.,-1.,8.,-1.,8.)));r=evaluate(s,(p,));self.assertEqual(r.torques[0],(0.,)*3)
        with self.assertRaises(ValueError):evaluate(s,(IntrinsicTorque(('1/x',0.,0.)),))
        p=IntrinsicTorque(('1/(s-1)',0.,0.),every=3);self.assertEqual(evaluate(replace(s,step=1),(p,)).torques,((0.,)*3,)*4);point=fixture();self.assertIsNone(evaluate(point,(IntrinsicTorque(('x-x',0.,0.)),)).torques)

    def test_100_digit_linear_step_torque_spin_integral(self):
        s=State((0,),(2.,),((1.,2.,3.),),((0.,)*3,),radii=(.5,),angular_velocities=((.1,.2,.3),));p=IntrinsicTorque(('drive*(1+.01*s)','drive*x','drive*y'),parameters=(('drive',.02),));final=list(velocity_verlet(s,(p,),.01,16))[-1][0]
        with localcontext() as context:
            context.prec=100;D=Decimal;inertia=D('.4')*D(2)*D('.5')**2;expected=(D(.1)+D(.02)*D(.01)*(16+D(.01)*16**2/2)/inertia,D(.2)+D(.02)*D(.01)*16/inertia,D(.3)+D(.02)*2*D(.01)*16/inertia)
        for a,b in zip(final.angular_velocities[0],expected):self.assertAlmostEqual(a,float(b),delta=3e-15)

    def test_math_definitions_parser_parameters_and_work_guards(self):
        s=shaped(fixture(),'sphere');p=IntrinsicTorque(('a; a=drive*sqrt(x*x)','sin(s)+cos(s)',0.),parameters=(('drive',.02),));self.assertAlmostEqual(evaluate(s,(p,)).torques[0][0],.02*s.positions[0][0],delta=3e-17)
        for expression in ('__import__("os")','x.real','unknown','rc','a; a=b; b=a','open(x)','[x]',''):
            with self.assertRaises(ValueError):IntrinsicTorque((expression,0.,0.))
        for parameters in ((('s',.1),),(('mass',.1),),(('a',True),),(('a',.1),('a',.2)),(('a',float('inf')),)):
            with self.assertRaises(ValueError):IntrinsicTorque(('x',0.,0.),parameters=parameters)
        with self.assertRaises(ValueError):evaluate(s,(IntrinsicTorque(('x+y+z',0.,0.),max_operations=1),))
        region=BlockRegion((100.,101.,100.,101.,100.,101.));self.assertEqual(evaluate(s,(IntrinsicTorque(('x+y+z',0.,0.),region=region,max_operations=1),)).torques,((0.,)*3,)*4)
        seen=[]
        def parameters():
            for i in range(1000):seen.append(i);yield ('p'+str(i),1.)
        with self.assertRaises(ValueError):IntrinsicTorque(('x',0.,0.),parameters=parameters())
        self.assertEqual(len(seen),257)

    def test_json_both_forms_parameter_region_roundtrip_and_invalid_components(self):
        from matterweave.runfile import read_run
        s=shaped(fixture(),'sphere');p=IntrinsicTorque(('drive*cos(.1*s)','drive*x/mass',0.),parameters=(('drive',.02),),region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=potential_spec(p);params.pop('style');entries=dict(intrinsic_torque=params) if dictionary else [dict(params,style='intrinsic_torque')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));self.assertEqual(read_run(path).potentials[0],p)
        with self.assertRaises(ValueError):IntrinsicTorque((True,'x',0.))


@skipUnless(np is not None,'requires arrays extra')
class TorqueFieldsContinuation(TestCase):
    def test_all_ensembles_and_finite_shapes_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));model=IntrinsicTorque(('drive*(1+.01*s)','-2*drive*x/mass','3*drive*(1+.01*id)'),parameters=(('drive',.01),),every=3,region=region,particles=(1,2,3))
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,87)))):
                current=shaped(s,shape);geometry=dict(radii=current.radii,angular_velocities=current.angular_velocities,semiaxes=current.semiaxes,quaternions=current.quaternions,angular_momenta=current.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_deleted_source_expressions_restore_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=shaped(fixture(),'sphere');model=IntrinsicTorque(('drive*s','drive*x','drive*y'),parameters=(('drive',.01),),every=3)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='drive',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.settings.potentials[0],model)
