"""Center drag on points and finite particles, discrete motion and restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ViscousDrag,UniformField,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_heat_exchange import fixture
from tests.test_intrinsic_torque import shaped

try:
    import numpy as np
except ImportError:
    np=None


def geometry(s,shape):return s if shape=='point' else shaped(s,shape)


class ViscousDragPhysics(TestCase):
    def test_100_digit_forces_power_signed_types_groups_and_all_shapes(self):
        for shape,gamma,ids in product(('point','sphere','body','mixed'),(-.1,0.,.1),(None,(0,2),())):
            s=replace(geometry(fixture(),shape),types=(1,2,1,2));p=ViscousDrag(gamma,particles=ids,type_scales=((1,.5),(2,-2.)));r=evaluate(s,(p,),virial=True);selected=set(s.ids if ids is None else ids)
            with localcontext() as context:
                context.prec=100;D=Decimal;power=D(0)
                for i,row in enumerate(r.forces):
                    scale=D('.5') if s.types[i]==1 else D(-2);expected=tuple(float(-D(gamma)*scale*D(v)) for v in s.velocities[i]) if s.ids[i] in selected else (0.,)*3
                    for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=4*ulp(b))
                    if s.ids[i] in selected:power+=sum(D(gamma)*scale*D(v)**2 for v in s.velocities[i])
            self.assertAlmostEqual(p.dissipation_rate(s),float(power),delta=4*ulp(float(power)));self.assertEqual(r.energy,0.);self.assertEqual(r.virial,(0.,)*6)
            if r.torques is not None:self.assertEqual(r.torques,((0.,)*3,)*4)

    def test_closed_discrete_velocities_and_positions(self):
        s=State((0,),(2.,),((1.,1.,1.),),((1.,.2,.3),));p=ViscousDrag(.1);frames=list(velocity_verlet(s,(p,),.01,100))
        with localcontext() as context:
            context.prec=100;D=Decimal;c=D(.1)*D(.01)/D(2)
            for n,(current,result) in enumerate(frames):
                factor=(1-c/2)**2*(1-c)**(n-1) if n else D(1);drift=D(.01)*(1-c/2)*(1-(1-c)**n)/c
                for a,v in zip(current.velocities[0],s.velocities[0]):self.assertAlmostEqual(a,float(D(v)*factor),delta=64*ulp(1.))
                for a,x,v in zip(current.positions[0],s.positions[0],s.velocities[0]):self.assertAlmostEqual(a,float(D(x)+D(v)*drift),delta=128*ulp(2.))
        self.assertLess(frames[-1][0].kinetic_energy,s.kinetic_energy)

    def test_continuous_decay_and_driven_discrete_terminal_velocity(self):
        s=State((0,),(2.,),((1.,1.,1.),),((1.,0.,0.),));p=ViscousDrag(.1);errors=[]
        for dt,steps in ((.01,100),(.005,200),(.0025,400)):
            final=list(velocity_verlet(s,(p,),dt,steps))[-1][0];errors.append(abs(final.velocities[0][0]-exp(-.05)))
        for first,second in zip(errors,errors[1:]):self.assertGreater(first/second,1.9);self.assertLess(first/second,2.1)
        final=list(velocity_verlet(s,(UniformField(force=(.05,0.,0.)),p),.01,100))[-1][0];c=.1*.01/2;expected=.5+(1-c/2)**2*(1-c)**99*.5;self.assertAlmostEqual(final.velocities[0][0],expected,delta=64*ulp(1.))

    def test_full_position_force_moment_and_mass_independent_force(self):
        s=fixture();p=ViscousDrag(.1,particles=(0,2),virial_mode='position');r=evaluate(s,(p,),virial=True);slots=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
        with localcontext() as context:
            context.prec=100;D=Decimal;expected=tuple(float(sum(D(s.positions[i][a])*D(r.forces[i][b]) for i in (0,2))) for a,b in slots)
        for a,b in zip((*r.virial,*r.virial_lower),expected):self.assertAlmostEqual(a,b,delta=8*ulp(b))
        self.assertEqual(evaluate(replace(s,masses=(4.,3.,2.,1.)),(p,)).forces,r.forces)

    def test_zero_empty_selections_and_spin_are_unchanged(self):
        for shape in ('point','sphere','body','mixed'):
            s=geometry(fixture(),shape);self.assertEqual(ViscousDrag(0.).total_force(s),(0.,)*3);self.assertEqual(ViscousDrag(.1,particles=()).dissipation_rate(s),0.);final=list(velocity_verlet(s,(ViscousDrag(.1),),.001,8))[-1][0];self.assertEqual(final.angular_velocities,s.angular_velocities);self.assertEqual(final.angular_momenta,s.angular_momenta)
        with self.assertRaises(ValueError):evaluate(fixture(),(ViscousDrag(.1,particles=(99,)),))

    def test_dimensional_coefficient_ranges_and_bounded_validation(self):
        s=State((0,),(1.,),((1.,1.,1.),),((1e-300,0.,0.),));p=ViscousDrag(1e308,type_scales=((1,2.),));self.assertAlmostEqual(evaluate(s,(p,)).forces[0][0]/(-2e8),1.,delta=4e-16);self.assertAlmostEqual(p.dissipation_rate(s)/2e-292,1.,delta=4e-16);s=replace(s,masses=(1e-300,),velocities=((1e150,0.,0.),));p=ViscousDrag(1e-300,type_scales=((1,1e-100),));self.assertAlmostEqual(evaluate(s,(p,)).forces[0][0]/(-1e-250),1.,delta=4e-16);self.assertAlmostEqual(p.dissipation_rate(s)/1e-100,1.,delta=4e-16)
        for params in (dict(gamma=True),dict(gamma=float('inf')),dict(type_scales=((1,1.),(1,2.))),dict(type_scales=((0,1.),)),dict(type_scales=((1,float('inf')),)),dict(virial_mode='bad'),dict(max_atoms=0)):
            args=dict(gamma=.1);args.update(params)
            with self.assertRaises(ValueError):ViscousDrag(**args)
        with self.assertRaises(ValueError):evaluate(fixture(),(ViscousDrag(.1,max_atoms=3),))
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (i+1,1.)
        with self.assertRaises(ValueError):ViscousDrag(.1,type_scales=rows(),max_atoms=3)
        self.assertEqual(len(seen),4)

    def test_json_points_and_bodies_keep_sphere_contact_guards_and_minimum_rejection(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        for shape,dictionary in product(('point','body'),(False,True)):
            s=geometry(fixture(),shape);p=ViscousDrag(.1,type_scales=((1,.5),(2,2.)));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            with TemporaryDirectory() as tmp:
                params=potential_spec(p);params.pop('style');entries=dict(viscous_drag=params) if dictionary else [dict(params,style='viscous_drag')];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)
                if s.semiaxes is not None:data.update(semiaxes=s.semiaxes,angular_momenta=s.angular_momenta)
                path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
            with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())
        for spec in (dict(style='granular'),dict(style='sphere_rotational_drag',gamma=.1)):
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=fixture().positions,potentials=[spec],dt=.001,steps=2)))
                with self.assertRaises(ValueError):read_run(path)


@skipUnless(np is not None,'requires arrays extra')
class ViscousDragContinuation(TestCase):
    def test_all_shapes_ensembles_and_cached_forces_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        model=ViscousDrag(.01,particles=(0,1,2),type_scales=((1,.5),(2,2.)),virial_mode='position')
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('point','sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,89)))):
                s=replace(geometry(fixture(),shape),types=(1,2,1,2));kwargs=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**kwargs,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)
                if not controls:
                    for frame,(current,result) in zip(frames,velocity_verlet(s,(NMPair(epsilon=.03),model),.0001,8)):np.testing.assert_allclose(frame.positions,current.positions,rtol=0.,atol=2e-15);np.testing.assert_allclose(frame.velocities,current.velocities,rtol=0.,atol=3e-17)

    def test_staged_deleted_source_preserves_point_drag_cache(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=ViscousDrag(.1)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='decay',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials[0],model)

    def test_point_cache_format_without_pressure_and_malformed_archives(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=ViscousDrag(.1,virial_mode='position');options=dict(masses=s.masses,potentials=(model,),dt=.001,steps=6);plain=list(periodic_md(s.positions,s.velocities,s.cell,**options));measured=list(periodic_md(s.positions,s.velocities,s.cell,pressure=True,**options))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,plain[2]);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,measured[2:]):np.testing.assert_array_equal(a.forces,b.forces);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            with np.load(path,allow_pickle=False) as archive:data={name:archive[name].copy() for name in archive.files}
            metadata=json.loads(data['metadata'].item());self.assertEqual(metadata['version'],27);self.assertEqual(metadata['velocity_forces_base_version'],14)
            for case in ('missing-forces','nan-forces','bad-virial','bad-lower','bad-energy','bad-base','legacy-no-cache','missing-model'):
                fields={name:value.copy() for name,value in data.items()};meta=dict(metadata)
                if case=='missing-forces':fields.pop('integration_forces')
                elif case=='nan-forces':fields['integration_forces'][0,0]=float('nan')
                elif case=='bad-virial':fields['integration_virial']=np.zeros(5)
                elif case=='bad-lower':fields['integration_virial_lower']=np.zeros(2)
                elif case=='bad-energy':meta['point_energy']=float('nan')
                elif case=='bad-base':meta['velocity_forces_base_version']=27
                elif case=='legacy-no-cache':meta['version']=14;meta.pop('point_energy');meta.pop('velocity_forces_base_version')
                else:meta['potentials']=[]
                fields['metadata']=np.asarray(json.dumps(meta));bad=Path(tmp)/(case+'.npz');np.savez(bad,**fields)
                with self.assertRaises(ValueError):list(restart(bad,steps=1,pressure=True))

    def test_point_cache_wraps_charge_phase_and_triclinic_ensembles(self):
        from matterweave import NoseHoover,TriclinicNPT,StressNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_charge_dynamics import system as charged_system,model as charge_model
        s=charged_system();cell=Cell(s.cell.lengths,(.2,-.1,.3));model=ViscousDrag(.01,virial_mode='position')
        with TemporaryDirectory() as tmp:
            for label,controls in (('free',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.001,-.001,0.,.0001,0.,0.))))):
                frames=list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=(charge_model(),model),dt=.0001,steps=6,pressure=True,**controls));path=Path(tmp)/(label+'.npz');save_checkpoint(path,frames[2]);after=list(restart(path,steps=4,pressure=True))
                with np.load(path,allow_pickle=False) as archive:meta=json.loads(archive['metadata'].item())
                self.assertEqual(meta['version'],27);self.assertEqual(meta['velocity_forces_base_version'],26)
                for a,b in zip(after,frames[2:]):
                    for field in ('positions','velocities','forces','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.charge_kinetic_energy,b.charge_kinetic_energy)
