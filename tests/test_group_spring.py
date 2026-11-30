"""Tethered/coupled mass centers: derivatives, precision and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,GroupSpring,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def literal(s,model):
    with localcontext() as context:
        context.prec=100;D=Decimal;selected=set(s.ids if model.particles is None else model.particles);first=tuple(i for i,pid in enumerate(s.ids) if pid in selected);second=None if model.second_particles is None else tuple(i for i,pid in enumerate(s.ids) if pid in model.second_particles);forces=[[D(0)]*3 for _ in s.ids]
        if not first or second==():return 0.,0.,(0.,)*3,0.,tuple(map(tuple,map(lambda row:map(float,row),forces)))
        def center(indices):
            mass=sum(D(s.masses[i]) for i in indices);return mass,tuple(sum(D(s.masses[i])*D(s.positions[i][k]) for i in indices)/mass for k in range(3))
        mass,origin=center(first)
        if second is None:delta=tuple(a-D(p) if p is not None else D(0) for a,p in zip(origin,model.point))
        else:
            mass2,other=center(second);delta=tuple(b-a-D(p) if p is not None else D(0) for a,b,p in zip(origin,other,model.point))
        radius=sum(v*v for v in delta).sqrt();extension=radius-D(model.rest_length);energy=D(model.stiffness)*extension*extension/2;force=tuple((D(-1) if second is None else D(1))*D(model.stiffness)*extension*v/radius if radius else D(0) for v in delta)
        for i in first:
            for k,value in enumerate(force):forces[i][k]+=value*D(s.masses[i])/mass
        if second is not None:
            for i in second:
                for k,value in enumerate(force):forces[i][k]-=value*D(s.masses[i])/mass2
        radial=sum(v*v for v in force).sqrt()*(-1 if extension<0 else 1);return float(energy),float(radius),tuple(map(float,force)),float(radial),tuple(tuple(map(float,row)) for row in forces)


class GroupSpringPhysics(TestCase):
    def test_100_digit_tether_couple_overlap_and_force_response(self):
        s=fixture()
        for stiffness,rest,point,first,second in product((0.,.4,-.4),(0.,.8),((.1,.2,.3),(None,.2,None),(None,None,None)),(None,s.ids[::2],()),(None,s.ids[1::2],s.ids[::2],())):
            model=GroupSpring(stiffness,point,rest,first,second);actual=evaluate(s,(model,),virial=True);response=model.response(s);energy,radius,force,radial,forces=literal(s,model);self.assertAlmostEqual(actual.energy,energy,delta=2e-15);self.assertAlmostEqual(response.energy,energy,delta=2e-15);self.assertAlmostEqual(response.distance,radius,delta=6e-16);self.assertAlmostEqual(response.radial_force,radial,delta=5e-16);self.assertEqual(actual.virial,(0.,)*6)
            for a,b in zip(response.force,force):self.assertAlmostEqual(a,b,delta=5e-16)
            for row,target in zip(actual.forces,forces):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=5e-16)

    def test_cartesian_and_all_nine_affine_derivatives_including_overlapping_groups(self):
        s=fixture();h=1e-5
        for second,point in product((None,s.ids[1::2],s.ids[1:]),((.1,.2,.3),(None,.2,None))):
            model=GroupSpring(.4,point,.8,s.ids[:3],second,'position');actual=evaluate(s,(model,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(model,)).energy)
                self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=5e-10)
            upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};lower={(1,0):0,(2,0):1,(2,1):2}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(model,)).energy)
                value=actual.virial[upper[a,b]] if (a,b) in upper else actual.virial_lower[lower[a,b]];self.assertAlmostEqual(value,-(values[1]-values[0])/(2*h),delta=8e-10)

    def test_internal_motion_order_shape_equal_accelerations_and_pair_net_force(self):
        s=fixture();model=GroupSpring(.4,(.1,.2,.3),.8,s.ids[:2],s.ids[2:]);expected=evaluate(s,(model,));order=(2,0,3,1);result=evaluate(permuted(s,order),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,tuple(expected.forces[i] for i in order));rows=[list(row) for row in s.positions];rows[0][0]+=.2;rows[1][0]-=.1;self.assertAlmostEqual(evaluate(replace(s,positions=rows),(model,)).energy,expected.energy,delta=3e-16)
        for k in range(3):self.assertAlmostEqual(fsum(row[k] for row in expected.forces),0.,delta=2e-16);self.assertAlmostEqual(expected.forces[0][k],expected.forces[1][k]/2,delta=1e-16)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            result=evaluate(replace(s,**geometry),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,expected.forces)
            if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)
        same=GroupSpring(.4,(.1,.2,.3),.8,s.ids,s.ids,virial_mode='position');result=evaluate(s,(same,),virial=True);self.assertEqual(result.forces,((0.,)*3,)*4);self.assertEqual(result.virial,(0.,)*6)

    def test_unfloored_small_radius_coincident_empty_and_source_force_sign(self):
        s=State((0,),(1.,),((1e-12,0.,0.),),((0.,)*3,));model=GroupSpring(1.,(0.,None,None),1.);self.assertAlmostEqual(evaluate(s,(model,)).forces[0][0],1.-1e-12,delta=2e-16)
        s=replace(s,positions=((0.,)*3,));self.assertEqual(evaluate(s,(model,)).energy,.5);self.assertEqual(evaluate(s,(model,)).forces,((0.,)*3,));self.assertEqual(model.response(s).radial_force,-0.)
        for first,second in (((),None),(None,()),((),())):self.assertEqual(evaluate(s,(GroupSpring(1.,rest_length=1.,particles=first,second_particles=second),)).energy,0.)
        s=replace(s,positions=((2.,0.,0.),));response=GroupSpring(-1.,rest_length=1.).response(s);self.assertEqual(response.force,(1.,0.,0.));self.assertEqual(response.radial_force,1.)

    def test_factored_energy_force_mass_range_and_local_center_differences(self):
        for length,stiffness in ((1e-200,1e200),(1e200,1e-200),(1.1,1.7e308)):
            s=State((0,1),(1.,)*2,((length,0.,0.),)*2,((0.,)*3,)*2);model=GroupSpring(stiffness,rest_length=0.);actual=evaluate(s,(model,));energy,radius,force,radial,forces=literal(s,model);self.assertAlmostEqual(actual.energy/energy,1.,delta=4e-16)
            for row,target in zip(actual.forces,forces):self.assertAlmostEqual(row[0]/target[0],1.,delta=5e-16)
        s=State((0,1),(1e308,)*2,((1.,0.,0.),)*2,((0.,)*3,)*2);self.assertEqual(evaluate(s,(GroupSpring(1.),)).forces,((-.5,0.,0.),)*2)
        origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2);p=GroupSpring(1.,(origin+.75,None,None));self.assertEqual(evaluate(s,(p,)).energy,0.)
        s=replace(s,positions=((origin+1/128,0.,0.),s.positions[1]));actual=evaluate(s,(p,));self.assertEqual(actual.energy,1/524288);self.assertEqual(actual.forces,((-1/2048,0.,0.),(-3/2048,0.,0.)))

    def test_known_rest_length_minimum_and_json_both_forms(self):
        from matterweave.minimization import minimize,MinimizationSettings
        from matterweave.runfile import read_run
        s=fixture();model=GroupSpring(.4,(0.,0.,0.),.6,virial_mode='position');result=minimize(s,(model,),MinimizationSettings(ftol=1e-11,maxiter=400));self.assertTrue(result.converged);self.assertLess(result.evaluation.energy,1e-20)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.4,point=(None,.2,None),rest_length=.8,particles=(0,2),second_particles=(1,3),virial_mode='position');entries=dict(group_spring=params) if dictionary else [dict(params,style='group_spring')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();self.assertEqual(run.potentials[0],potential_from_spec(json.loads(json.dumps(potential_spec(run.potentials[0])))))

    def test_invalid_and_bounded_parameters_and_unknown_members(self):
        for params in (dict(stiffness=float('nan')),dict(rest_length=-1.),dict(point=(0.,0.)),dict(point=(0.,0.,float('inf'))),dict(particles=(1,1)),dict(second_particles=(True,)),dict(virial_mode='bad'),dict(max_atoms=0)):
            arguments=dict(stiffness=.4);arguments.update(params)
            with self.assertRaises(ValueError):GroupSpring(**arguments)
        s=fixture()
        for params in (dict(particles=(99,)),dict(second_particles=(99,)),dict(max_atoms=3)):
            with self.assertRaises(ValueError):evaluate(s,(GroupSpring(.4,**params),))
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):GroupSpring(.4,values())
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class GroupSpringContinuation(TestCase):
    def test_tether_couple_all_ensembles_and_shapes_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        with TemporaryDirectory() as tmp:
            for second,geometry,controls in product((None,s.ids[2:]),({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                model=GroupSpring(.1,(.1,None,.2),.8,s.ids[:2],second,'position');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_coupling_json_and_deleted_source_continue_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.1,point=(.1,None,.2),rest_length=.8,particles=(0,1),second_particles=(2,3),virial_mode='position');entries=dict(group_spring=params) if dictionary else [dict(params,style='group_spring')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);model=run.potentials[0];path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
                for a,b in zip(after,frames[2:]):self.assertEqual(a.settings.potentials[0],model);np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.extended_energy,b.extended_energy)
