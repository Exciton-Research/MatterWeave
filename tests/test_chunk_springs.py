"""Conservative COM tethers, saved references, force work and exact ensemble restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ChunkSprings,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def shifted(s,labels):
    moves={1:(.1,-.2,.3),2:(-.2,.1,.05)};return replace(s,positions=tuple(tuple(v+d for v,d in zip(row,moves[label])) for row,label in zip(s.positions,labels)))


def literal(initial,current,labels,stiffness):
    with localcontext() as context:
        context.prec=100;D=Decimal;forces=[(0.,)*3]*len(initial.ids);energy=D(0)
        for label in sorted(set(labels)-{0}):
            indices=tuple(i for i,value in enumerate(labels) if value==label);mass=sum(D(initial.masses[i]) for i in indices);delta=tuple(sum(D(initial.masses[i])*(D(current.positions[i][k])-D(initial.positions[i][k])) for i in indices)/mass for k in range(3));energy+=D(stiffness)*sum(v*v for v in delta)/2
            for i in indices:forces[i]=tuple(float(-D(stiffness)*v*D(initial.masses[i])/mass) for v in delta)
        return float(energy),tuple(forces)


class ChunkSpringPhysics(TestCase):
    def test_100_digit_energy_and_mass_weighted_chunk_forces(self):
        s=fixture();labels=(1,1,2,2);current=shifted(s,labels)
        for stiffness in (0.,.4,-.4):
            model=ChunkSprings.from_state(s,labels,stiffness=stiffness,chunks=(1,2,3));actual=evaluate(current,(model,),virial=True);energy,forces=literal(s,current,labels,stiffness);self.assertAlmostEqual(actual.energy,energy,delta=2e-17);self.assertEqual(evaluate(s,(model,)).energy,0.)
            for row,target in zip(actual.forces,forces):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=3e-17)
            self.assertEqual(actual.virial,(0.,)*6)

    def test_cartesian_gradients_and_all_nine_affine_work_components(self):
        s=fixture();labels=(1,1,2,2);current=shifted(s,labels);model=ChunkSprings.from_state(s,labels,stiffness=.4,virial_mode='position');actual=evaluate(current,(model,),virial=True);h=1e-6
        for i,k in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                rows=[list(row) for row in current.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(current,positions=rows),(model,)).energy)
            self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=4e-11)
        upper={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};lower={(1,0):0,(2,0):1,(2,1):2}
        for a,b in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                rows=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in current.positions);values.append(evaluate(replace(current,positions=rows),(model,)).energy)
            moment=actual.virial[upper[a,b]] if (a,b) in upper else actual.virial_lower[lower[a,b]];self.assertAlmostEqual(moment,-(values[1]-values[0])/(2*h),delta=1e-10)
        from matterweave.minimization import minimize,MinimizationSettings
        relaxed=minimize(current,(model,),MinimizationSettings(ftol=1e-11,maxiter=300));self.assertTrue(relaxed.converged);self.assertLess(relaxed.evaluation.energy,1e-20)

    def test_internal_motion_shape_permutations_and_extra_owners(self):
        s=fixture();labels=(1,1,2,2);model=ChunkSprings.from_state(s,labels,stiffness=.4);rows=[list(row) for row in s.positions];rows[0][0]+=.2;rows[1][0]-=.1;current=replace(s,positions=rows);self.assertAlmostEqual(evaluate(current,(model,)).energy,0.,delta=1e-31)
        current=shifted(s,labels);expected=evaluate(current,(model,));order=(2,0,3,1);other=evaluate(permuted(current,order),(model,));self.assertEqual(other.energy,expected.energy);self.assertEqual(other.forces,tuple(expected.forces[i] for i in order))
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            result=evaluate(replace(current,**geometry),(model,));self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces,expected.forces)
            if result.torques is not None:self.assertEqual(result.torques,((0.,)*3,)*4)
        extra=State((*current.ids,99),(*current.masses,1.),(*current.positions,(1.,1.,1.)),(*current.velocities,(0.,)*3),current.cell);self.assertEqual(evaluate(extra,(model,)).forces,(*expected.forces,(0.,)*3))

    def test_reference_membership_mass_and_zero_stiffness_validation(self):
        s=fixture();model=ChunkSprings.from_state(s,(1,1,2,2),stiffness=.4)
        for current in (replace(s,masses=(2.,*s.masses[1:])),State(s.ids[:3],s.masses[:3],s.positions[:3],s.velocities[:3])):
            with self.assertRaises(ValueError):evaluate(current,(model,))
        empty=ChunkSprings.from_state(s,(0,)*4,stiffness=.4);self.assertEqual(evaluate(s,(empty,)).forces,((0.,)*3,)*4)
        s=State((0,),(1.,),((-1e308,0.,0.),),((0.,)*3,));zero=ChunkSprings.from_state(s,(1,),stiffness=0.);self.assertEqual(evaluate(replace(s,positions=((1e308,0.,0.),)),(zero,)).energy,0.)

    def test_sub_ulp_collective_shift_and_factored_energy_force_ranges(self):
        origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2);model=ChunkSprings.from_state(s,(1,1),stiffness=1.);current=replace(s,positions=((origin+1/128,0.,0.),s.positions[1]));actual=evaluate(current,(model,));self.assertEqual(actual.energy,1/524288);self.assertEqual(actual.forces,((-1/2048,0.,0.),(-3/2048,0.,0.)))
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for stiffness,delta,energy in ((1e200,1e-200,5e-201),(1e-200,1e200,5e199),(1.7e308,1.1,None)):
            model=ChunkSprings.from_state(s,(1,1),stiffness=stiffness);current=replace(s,positions=((delta,0.,0.),)*2);actual=evaluate(current,(model,));expected,forces=literal(s,current,(1,1),stiffness);self.assertAlmostEqual(actual.energy/expected,1.,delta=3e-16)
            for row,target in zip(actual.forces,forces):self.assertAlmostEqual(row[0]/target[0],1.,delta=3e-16)
            if energy is not None:self.assertAlmostEqual(actual.energy/energy,1.,delta=3e-16)

    def test_json_capture_both_forms_and_deleted_input(self):
        from matterweave.runfile import read_run
        s=fixture();labels=(1,1,2,2)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.4,assignments=labels,virial_mode='position');entries=dict(chunk_springs=params) if dictionary else [dict(params,style='chunk_springs')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));run=read_run(path);path.unlink();model=run.potentials[0];self.assertIsInstance(model,ChunkSprings);self.assertNotIn('assignments',potential_spec(model));self.assertEqual(evaluate(run.state,(model,)).energy,0.);self.assertEqual(model,potential_from_spec(json.loads(json.dumps(potential_spec(model)))))

    def test_invalid_references_modes_and_capture_limits(self):
        s=fixture();model=ChunkSprings.from_state(s,(1,1,2,2),stiffness=.4)
        for change in (dict(stiffness=float('inf')),dict(reference=object()),dict(virial_mode='bad'),dict(max_atoms=1),dict(max_chunks=1),dict(max_atoms=0)):
            with self.assertRaises(ValueError):replace(model,**change)
        spec=potential_spec(model);spec['reference']['version']=2
        with self.assertRaises(ValueError):potential_from_spec(spec)
        with self.assertRaises(ValueError):ChunkSprings.from_state(s,(1,),stiffness=.4)


@skipUnless(np is not None,'requires arrays extra')
class ChunkSpringContinuation(TestCase):
    def test_staged_json_capture_survives_deleted_source_and_protocol_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(stiffness=.1,assignments=(1,1,2,2),virial_mode='position');entries=dict(chunk_springs=params) if dictionary else [dict(params,style='chunk_springs')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);reference=run.potentials[0].reference;path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(after),len(frames)-2)
                for a,b in zip(after,frames[2:]):
                    self.assertEqual(a.settings.potentials[0].reference,reference);np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_all_ensembles_and_shapes_retain_reference_and_trajectory_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();model=ChunkSprings.from_state(s,(1,1,2,2),stiffness=.1,virial_mode='position')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)
