"""Point/line/plane attraction, periodic image work and exact continuation."""

from dataclasses import replace
from decimal import Decimal,ROUND_HALF_EVEN,localcontext
from itertools import product
import json
from math import fsum,hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,AttractionField,evaluate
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
        context.prec=100;D=Decimal;selected=set(s.ids if model.particles is None else model.particles);energy=D(0);forces=[]
        for pid,position in zip(s.ids,s.positions):
            delta=tuple(D(v)-D(p) if p is not None else D(0) for v,p in zip(position,model.point))
            if model.images=='nearest' and s.cell is not None:
                if any(s.cell.tilts):raise ValueError('independent Decimal oracle uses orthogonal images')
                delta=tuple(v-D(length)*(v/D(length)).to_integral_value(rounding=ROUND_HALF_EVEN) if active else v for v,length,active in zip(delta,s.cell.lengths,s.cell.periodic))
            radius=sum(v*v for v in delta).sqrt();active=pid in selected and radius>D(model.dead_zone)
            if active:energy+=D(model.magnitude)*(radius-D(model.dead_zone))
            forces.append(tuple(float(-D(model.magnitude)*v/radius) if active else 0. for v in delta))
        return float(energy),tuple(forces)


class AttractionPhysics(TestCase):
    def test_100_digit_energy_force_all_projections_groups_and_signed_magnitude(self):
        s=fixture()
        for mask,magnitude,dead_zone,particles in product(('xyz','xy','xz','yz','x','y','z'),(0.,.4,-.4),(0.,.8,5.),(None,s.ids[::2],(),(s.ids[1],))):
            point=tuple(v if axis in mask else None for axis,v in zip('xyz',(.1,.2,.3)));model=AttractionField(magnitude,point,dead_zone,particles);result=evaluate(s,(model,),virial=True);energy,forces=literal(s,model);self.assertAlmostEqual(result.energy,energy,delta=1e-15);self.assertEqual(result.virial,(0.,)*6)
            for row,target in zip(result.forces,forces):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=2e-16)
            self.assertEqual(model.total_force(s),tuple(fsum(row[k] for row in result.forces) for k in range(3)))

    def test_cartesian_and_nine_world_affine_derivatives_for_every_projection(self):
        s=fixture();h=1e-5
        for mask in ('xyz','xy','xz','yz','x','y','z'):
            point=tuple(v if axis in mask else None for axis,v in zip('xyz',(.1,.2,.3)));p=AttractionField(.4,point,.2,images='none',virial_mode='position');actual=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=1e-10)
            upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};lower={(1,0):0,(2,0):1,(2,1):2}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                value=actual.virial[upper[a,b]] if (a,b) in upper else actual.virial_lower[lower[a,b]];self.assertAlmostEqual(value,-(values[1]-values[0])/(2*h),delta=2e-10)

    def test_periodic_image_cell_work_and_exhaustive_skew_closest_image(self):
        s=State((0,),(1.,),((7.5,8.,9.),),((0.,)*3,),Cell((8.,9.,10.),(1.,.5,-.4)));p=AttractionField(.4,(.2,.3,.4),.1,virial_mode='position');actual=evaluate(s,(p,),virial=True);delta=tuple(v-a for v,a in zip(s.positions[0],p.point));candidates=tuple(tuple(v-sum(n*vector[k] for n,vector in zip(image,s.cell.vectors)) for k,v in enumerate(delta)) for image in product(range(-2,3),repeat=3));best=min(candidates,key=lambda row:hypot(*row));radius=hypot(*best);self.assertAlmostEqual(actual.energy,.4*(radius-.1),delta=1e-15)
        for a,b in zip(actual.forces[0],tuple(-.4*v/radius for v in best)):self.assertAlmostEqual(a,b,delta=1e-16)
        h=1e-6;slots={(0,0):0,(1,1):1,(2,2):2};lower={(1,0):0,(2,0):1,(2,1):2}
        for a,b in ((0,0),(1,1),(2,2),(1,0),(2,0),(2,1)):
            values=[]
            for sign in (-1,1):
                rows=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions);vectors=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.cell.vectors);cell=Cell((vectors[0][0],vectors[1][1],vectors[2][2]),(vectors[1][0],vectors[2][0],vectors[2][1]));values.append(evaluate(replace(s,positions=rows,cell=cell),(p,)).energy)
            value=actual.virial[slots[a,b]] if a==b else actual.virial_lower[lower[a,b]];self.assertAlmostEqual(value,-(values[1]-values[0])/(2*h),delta=2e-9)
        other=replace(s,positions=(tuple(v+d for v,d in zip(s.positions[0],s.cell.cartesian((2,-3,4)))),));self.assertAlmostEqual(evaluate(other,(p,)).energy,actual.energy,delta=3e-15)

    def test_mass_order_shape_dead_zone_boundary_zero_distance_and_zero_magnitude(self):
        s=fixture();p=AttractionField(.4,(.1,.2,.3),.2);expected=evaluate(s,(p,));order=(2,0,3,1);result=evaluate(permuted(s,order),(p,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,tuple(expected.forces[i] for i in order));self.assertEqual(evaluate(replace(s,masses=(4.,3.,2.,1.)),(p,)),expected)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            result=evaluate(replace(s,**geometry),(p,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,expected.forces)
            if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)
        one=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,));self.assertEqual(evaluate(one,(AttractionField(1.,dead_zone=1.),)).energy,0.);self.assertEqual(evaluate(one,(AttractionField(1.,dead_zone=1.),)).forces,((0.,)*3,));self.assertEqual(evaluate(replace(one,positions=((0.,)*3,)),(AttractionField(1.),)).energy,0.);self.assertEqual(evaluate(one,(AttractionField(1.,(None,)*3),)).energy,0.)
        huge=replace(one,positions=((1e308,)*3,));self.assertEqual(evaluate(huge,(AttractionField(0.,point=(-1e308,)*3),)).energy,0.)

    def test_factored_direction_tiny_and_large_distances_and_periodic_remainders(self):
        for length,magnitude in ((1e-200,1.),(1e200,1e-200),(1e-300,1e100)):
            s=State((0,),(1.,),((length,0.,0.),),((0.,)*3,));p=AttractionField(magnitude,images='none');energy,forces=literal(s,p);actual=evaluate(s,(p,));self.assertAlmostEqual(actual.energy/energy,1.,delta=3e-16);self.assertEqual(actual.forces,forces)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e308,8.,8.)));p=AttractionField(1.,(-1.7e308,0.,0.));self.assertEqual(evaluate(s,(p,)).forces,((1.,0.,0.),));self.assertAlmostEqual(evaluate(s,(p,)).energy/3e307,1.,delta=3e-16)

    def test_json_both_forms_minimum_and_validation_bounds(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=fixture();p=AttractionField(.4,(.1,.2,.3),.8,images='none');result=minimize(s,(p,),MinimizationSettings(ftol=1e-11,maxiter=400));self.assertTrue(result.converged);self.assertEqual(result.evaluation.energy,0.)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(magnitude=.4,point=(None,.2,None),dead_zone=.8,particles=(0,2),virial_mode='position');entries=dict(attraction_field=params) if dictionary else [dict(params,style='attraction_field')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();self.assertEqual(run.potentials[0],potential_from_spec(json.loads(json.dumps(potential_spec(run.potentials[0])))))
        for params in (dict(magnitude=float('nan')),dict(dead_zone=-1.),dict(point=(0.,0.)),dict(point=(True,0.,0.)),dict(particles=(1,1)),dict(images='bad'),dict(virial_mode='bad'),dict(max_atoms=0)):
            arguments=dict(magnitude=.4);arguments.update(params)
            with self.assertRaises(ValueError):AttractionField(**arguments)
        for p in (AttractionField(.4,particles=(99,)),AttractionField(.4,max_atoms=3)):
            with self.assertRaises(ValueError):evaluate(s,(p,))
        with self.assertRaises(ValueError):evaluate(replace(s,cell=Cell((8.,9.,10.),(1.,0.,0.))),(AttractionField(.4,(None,.2,None)),))
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):AttractionField(.4,particles=values(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class AttractionContinuation(TestCase):
    def test_all_ensembles_and_shapes_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=AttractionField(.1,(.1,.2,.3),.8,virial_mode='position')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_json_and_deleted_source_continue_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(magnitude=.1,point=(.1,.2,.3),dead_zone=.8,virial_mode='position');entries=dict(attraction_field=params) if dictionary else [dict(params,style='attraction_field')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);model=run.potentials[0];path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
                for a,b in zip(after,frames[2:]):self.assertEqual(a.settings.potentials[0],model);np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.extended_energy,b.extended_energy)
