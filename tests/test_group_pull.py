"""Mass-center pulling: independent forces, affine work and restarts."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,GroupPull,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_group_spring import fixture
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def literal(state,model):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;first=tuple(i for i,pid in enumerate(state.ids) if model.particles is None or pid in model.particles);second=None if model.second_particles is None else tuple(i for i,pid in enumerate(state.ids) if pid in model.second_particles);forces=[[D(0)]*3 for _ in state.ids]
        def center(ids):
            mass=sum(D(float(state.masses[i])) for i in ids);return mass,tuple(sum(D(float(state.masses[i]))*D(float(state.positions[i][k])) for i in ids)/mass for k in range(3))
        if not first or second==():return 0.,0.,(0.,)*3,tuple(tuple(map(float,row)) for row in forces)
        mass,c=center(first)
        if second is None:delta=tuple(a-D(p) if k in model.axes else D(0) for k,a,p in zip('xyz',c,model.point))
        else:
            mass2,c2=center(second);delta=tuple(b-a if k in model.axes else D(0) for k,a,b in zip('xyz',c,c2))
        radius=sum(x*x for x in delta).sqrt();direction=delta if model.direction is None else tuple(D(v) if k in model.axes else D(0) for k,v in zip('xyz',model.direction));norm=sum(x*x for x in direction).sqrt();energy=D(model.force)*(radius if model.direction is None else sum(a*b for a,b in zip(delta,direction))/norm);force=tuple((D(-1) if second is None else D(1))*D(model.force)*v/norm if norm else D(0) for v in direction)
        for i in first:
            for k,v in enumerate(force):forces[i][k]+=v*D(float(state.masses[i]))/mass
        if second is not None:
            for i in second:
                for k,v in enumerate(force):forces[i][k]-=v*D(float(state.masses[i]))/mass2
        return float(energy),float(radius),tuple(map(float,force)),tuple(tuple(map(float,row)) for row in forces)


class GroupPullPhysics(TestCase):
    def test_independent_mass_centers_directions_axes_and_overlaps(self):
        s=fixture()
        for force,axes,selection,second in product((-.4,0.,.4),('xyz','xz','y',''),(None,s.ids[:3],()),(None,s.ids[1:],())):
            for direction in ((None,(.1,.2,.3)) if second is not None and axes else (None,)):
                p=GroupPull(force,point=(.1,.2,.3) if second is None else (0.,)*3,particles=selection,second_particles=second,axes=axes,direction=direction);r=evaluate(s,(p,),virial=True);response=p.response(s);energy,distance,transfer,forces=literal(s,p);self.assertAlmostEqual(r.energy,energy,delta=9e-16);self.assertAlmostEqual(response.distance,distance,delta=9e-16);self.assertEqual(r.virial,(0.,)*6)
                for a,b in zip(response.force,transfer):self.assertAlmostEqual(a,b,delta=3e-16)
                for row,target in zip(r.forces,forces):
                    for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=3e-16)

    def test_cartesian_and_all_nine_affine_energy_derivatives(self):
        s=fixture();h=1e-5;components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
        for second,direction,axes in ((None,None,'xz'),(s.ids[1:],None,'xyz'),(s.ids[1:],(.2,-.1,.3),'xz')):
            p=GroupPull(.4,particles=s.ids[:3],second_particles=second,direction=direction,axes=axes,virial_mode='position');r=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(r.forces[i][k],-(values[1]-values[0])/(2*h),delta=8e-11)
            for n,(a,b) in enumerate(components):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual((r.virial+r.virial_lower)[n],-(values[1]-values[0])/(2*h),delta=8e-11)

    def test_order_mass_range_coincidence_and_unfloored_direction(self):
        s=fixture();p=GroupPull(.4,particles=s.ids[:3],second_particles=s.ids[1:],virial_mode='position');r=evaluate(s,(p,),virial=True);order=(2,0,3,1);other=evaluate(permuted(s,order),(p,),virial=True);self.assertEqual(r.energy,other.energy);self.assertEqual(other.forces,tuple(r.forces[i] for i in order))
        for length,force in ((1e-200,1e200),(1e200,1e-200),(1e-320,1.)):
            s=State((0,1),(1e308,)*2,((length,0.,0.),)*2,((0.,)*3,)*2);r=evaluate(s,(GroupPull(force),));self.assertEqual(r.forces,((-force/2,0.,0.),)*2);self.assertAlmostEqual(r.energy/(length*force),1.,delta=4e-16)
        s=replace(s,positions=((0.,)*3,)*2);r=evaluate(s,(GroupPull(1.),));self.assertEqual(r.energy,0.);self.assertEqual(r.forces,((0.,)*3,)*2)
        s=State((0,1),(1.,)*2,((0.,0.,0.),(1e-6,0.,0.)),((0.,)*3,)*2);r=evaluate(s,(GroupPull(.4,particles=(0,),second_particles=(1,)),));self.assertEqual(r.forces,((.4,0.,0.),(-.4,0.,0.)))
        s=State((0,1),(1.,)*2,((0.,0.,0.),(1.,-1.,1e-308)),((0.,)*3,)*2);p=GroupPull(1e308,particles=(0,),second_particles=(1,),direction=(1e308,1e308,1.));r=evaluate(s,(p,));self.assertAlmostEqual(r.energy/1e-308,2**-.5,delta=1e-15);self.assertAlmostEqual(r.forces[0][2],2**-.5,delta=3e-16)

    def test_specification_validation_missing_ids_and_equal_group_cancellation(self):
        s=fixture();p=GroupPull(.4,particles=s.ids,second_particles=s.ids,virial_mode='position');r=evaluate(s,(p,),virial=True);self.assertEqual(r.forces,((0.,)*3,)*4);self.assertEqual(r.virial,(0.,)*6)
        for params in (dict(force=float('nan')),dict(point=(1.,2.)),dict(direction=(1.,0.,0.)),dict(second_particles=(),direction=(0.,0.,0.)),dict(second_particles=(),point=(1.,0.,0.)),dict(axes='xx'),dict(axes=('x',)),dict(particles=(True,)),dict(max_atoms=0),dict(virial_mode='bad')):
            options=dict(force=.4);options.update(params)
            with self.assertRaises(ValueError):GroupPull(**options)
        with self.assertRaises(ValueError):evaluate(s,(GroupPull(.4,particles=(999,)),))
        for second,direction in ((None,None),(s.ids[2:],None),(s.ids[2:],(.1,.2,.3))):
            p=GroupPull(.4,particles=s.ids[:2],second_particles=second,direction=direction,axes='zx');self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)


@skipUnless(np is not None,'NumPy is optional')
class GroupPullDynamics(TestCase):
    def test_shapes_ensembles_and_all_phase_checkpoint_fields(self):
        from matterweave import Morse,NoseHoover,Langevin,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            geometry=dict(radii=(.2,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};control=dict(nvt=NoseHoover(.1,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.1,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.1,.3,719)) if bath=='langevin' else {};p=GroupPull(.1,particles=(0,1),second_particles=(2,3),direction=(.1,.2,.3),virial_mode='position');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(Morse(.2,1.3,1.1,3.5),p),dt=.001,steps=5,pressure=True,**geometry,**control))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    for name in ('potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','extended_energy'):self.assertEqual(getattr(a,name),getattr(b,name))

    def test_json_forms_and_deleted_protocol_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(force=.1,particles=(0,1),second_particles=(2,3),axes='xz',virial_mode='position');entries=dict(group_pull=params) if dictionary else [dict(params,style='group_pull')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'phase.npz';save_checkpoint(checkpoint,frames[2]);tail=list(restart(checkpoint,steps=None,pressure=True))
                self.assertEqual(len(tail),len(frames[2:]))
                for a,b in zip(tail,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.kinetic_energy,b.kinetic_energy);self.assertEqual(a.extended_energy,b.extended_energy)
