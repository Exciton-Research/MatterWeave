"""Analytic multipoles, rotational energy derivatives and native continuation."""

from dataclasses import replace
import csv
import io
import json
from math import cos,sin
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Coulomb,DipoleCut,DipoleField,Langevin,NoseHoover,SpecialBonds,
                         State,evaluate,velocity_verlet)
from matterweave.rotation import multiply,quaternion,to_space

try:
    import numpy as np
except ImportError:
    np = None


def state():
    return State([0,1],[1.,2.],[[1.,1.,1.],[3.8,1.6,1.4]],[[.1,0.,0.],[-.1,.03,.02]],
        Cell([16.]*3),types=[1,2],charges=[.4,-.3],semiaxes=[(.5,.8,1.1),(.7,.6,.9)],
        quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)],angular_momenta=[(.1,.2,.3),(-.1,.3,.1)])


def model(**extra):
    return DipoleCut(6.,[(1,.2,.3,.4),(2,.3,-.1,.2)],**extra)


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


class Multipoles(TestCase):
    def test_aligned_energies_forces_and_charge_limit(self):
        s = State([0,1],[1.,1.],[[0.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*2,semiaxes=[(.5,.5,.5)]*2)
        p = DipoleCut(6.,[(1,0.,0.,1.)])
        side = evaluate(s,[p])
        end = evaluate(replace(s,positions=[[0.,0.,0.],[0.,0.,2.]]),[p])
        self.assertEqual(side.energy,1/8)
        self.assertEqual(side.forces[1],(3/16,0.,0.))
        self.assertEqual(end.energy,-1/4)
        self.assertEqual(end.forces[1],(0.,0.,-3/8))
        s = replace(s,types=[1,2],charges=[1.,0.],positions=[[0.,0.,0.],[0.,0.,2.]])
        mixed = evaluate(s,[DipoleCut(6.,[(1,0.,0.,0.),(2,0.,0.,1.)])])
        self.assertEqual(mixed.energy,-1/4)
        self.assertEqual(mixed.forces[0],(0.,0.,1/4))
        s = replace(s,charges=[.4,-.3])
        actual = evaluate(s,[DipoleCut(6.,[(1,0.,0.,0.),(2,0.,0.,0.)],dielectric=2.)],virial=True)
        expected = evaluate(s,[Coulomb(6.,dielectric=2.)],virial=True)
        self.assertEqual(actual.energy,expected.energy)
        self.assertEqual(actual.forces,expected.forces)
        self.assertEqual(actual.virial,expected.virial)

    def test_all_force_torque_and_cell_energy_derivatives(self):
        s = state()
        field = DipoleField((.04,-.03,.02),model().dipoles,virial_mode='position')
        h = 1e-5
        for terms in ([model(dielectric=2.3)],[field],[model(),field]):
            result = evaluate(s,terms,virial=True)
            for i in range(2):
                for axis in range(3):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += h
                    plus = evaluate(replace(s,positions=x),terms).energy
                    x[i][axis] -= 2*h
                    minus = evaluate(replace(s,positions=x),terms).energy
                    self.assertAlmostEqual(-(plus-minus)/(2*h),result.forces[i][axis],delta=2e-11)
                    values = []
                    for sign in (-1,1):
                        turn = [cos(h/2),0.,0.,0.]
                        turn[axis+1] = sign*sin(h/2)
                        orientations = list(s.quaternions)
                        orientations[i] = multiply(turn,orientations[i])
                        values.append(evaluate(replace(s,quaternions=orientations),terms).energy)
                    self.assertAlmostEqual(-(values[1]-values[0])/(2*h),result.torques[i][axis],delta=2e-11)
            upper = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
            tensor = dict(zip(upper,result.virial))
            tensor.update(zip(((1,0),(2,0),(2,1)),result.virial_lower))
            for a in range(3):
                for b in range(3):
                    values = []
                    for sign in (-1,1):
                        x = [list(row) for row in s.positions]
                        for i in range(2): x[i][a] += sign*h*s.positions[i][b]
                        values.append(evaluate(replace(s,positions=x),terms).energy)
                    self.assertAlmostEqual(-(values[1]-values[0])/(2*h),tensor[b,a],delta=3e-11)

    def test_rotation_covariance_and_global_angular_momentum(self):
        s,p = replace(state(),cell=None),model()
        result = evaluate(s,[p],virial=True)
        orbital = cross(s.displacement(0,1),result.forces[0])
        for axis in range(3):
            self.assertAlmostEqual(orbital[axis]+sum(t[axis] for t in result.torques),0.,delta=2e-16)
        turn = quaternion((.4,-.1,.7,.2))
        rotated = replace(s,positions=[to_space(turn,x) for x in s.positions],
            quaternions=[multiply(turn,q) for q in s.quaternions])
        other = evaluate(rotated,[p])
        self.assertAlmostEqual(other.energy,result.energy,delta=2e-16)
        for name in ('forces','torques'):
            for expected,actual in zip((to_space(turn,v) for v in getattr(result,name)),getattr(other,name)):
                for a,b in zip(expected,actual): self.assertAlmostEqual(a,b,delta=2e-16)

    def test_special_weights_reordering_and_separate_charge_solver(self):
        s,p = state(),model()
        special = SpecialBonds([(0,1)],lj=(.9,1.,1.),coul=(.25,1.,1.))
        result,weighted = evaluate(s,[p]),evaluate(s,[replace(p,special_bonds=special)])
        self.assertEqual(weighted.energy,.25*result.energy)
        for name in ('forces','torques'):
            for a,b in zip(getattr(weighted,name),getattr(result,name)):
                for x,y in zip(a,b): self.assertEqual(x,.25*y)
        composed = evaluate(s,[replace(p,include_charge_charge=False),Coulomb(6.)])
        self.assertAlmostEqual(composed.energy,result.energy,delta=2e-17)
        for a,b in zip(composed.forces,result.forces):
            for x,y in zip(a,b): self.assertAlmostEqual(x,y,delta=2e-17)
        reversed_state = replace(s,**{name:getattr(s,name)[::-1] for name in
            ('ids','masses','positions','velocities','types','charges','semiaxes','quaternions','angular_momenta')})
        reverse = evaluate(reversed_state,[replace(p,special_bonds=special)])
        self.assertAlmostEqual(reverse.energy,weighted.energy,delta=2e-17)
        for a,b in zip(reverse.forces,weighted.forces[::-1]):
            for x,y in zip(a,b): self.assertAlmostEqual(x,y,delta=2e-17)

    def test_uniform_field_selection_and_conservative_motion(self):
        s,p = state(),model()
        field = DipoleField((.04,-.03,.02),p.dipoles,particles=[0])
        result = evaluate(s,[field])
        self.assertEqual(result.forces[0],tuple(s.charges[0]*v for v in field.field))
        self.assertEqual(result.forces[1],(0.,0.,0.))
        self.assertEqual(result.torques[0],cross(field.space_dipoles(s)[0],field.field))
        self.assertEqual(evaluate(s,[field],virial=True).virial,(0.,)*6)
        errors = []
        for dt in (.004,.002):
            frames = list(velocity_verlet(s,[p,field],dt,round(.2/dt)))
            energy = frames[0][0].kinetic_energy+frames[0][1].energy
            errors.append(max(abs(current.kinetic_energy+ev.energy-energy) for current,ev in frames))
        self.assertLess(errors[1],.27*errors[0])
        last,_ = frames[-1]
        backward = replace(last,velocities=[tuple(-v for v in row) for row in last.velocities],
                           angular_momenta=[tuple(-v for v in row) for row in last.angular_momenta])
        restored,_ = list(velocity_verlet(backward,[p,field],.002,100))[-1]
        for name in ('positions','quaternions'):
            for a,b in zip(getattr(restored,name),getattr(s,name)):
                for x,y in zip(a,b): self.assertAlmostEqual(x,y,delta=3e-13)

    def test_invalid_inputs_inactive_overlap_and_qeq(self):
        for rows in (None,[],[(1,0.,0.)],[(True,0.,0.,0.)],[(1,0.,0.,0.),(1,1.,0.,0.)],[(1,float('nan'),0.,0.)]):
            with self.assertRaises(ValueError): DipoleCut(6.,rows)
        for extra in (dict(cutoff=0.),dict(cutoff=1e-300),dict(dielectric=-1.),dict(include_charge_charge=1)):
            with self.assertRaises(ValueError): DipoleCut(dipoles=[(1,0.,0.,1.)],**dict(dict(cutoff=6.),**extra))
        with self.assertRaisesRegex(ValueError,'missing'):
            evaluate(state(),[DipoleCut(6.,[(1,0.,0.,1.)])])
        overlap = replace(state(),positions=[(0.,0.,0.)]*2)
        with self.assertRaisesRegex(ValueError,'overlap'): evaluate(overlap,[model()])
        inactive = replace(overlap,charges=[0.,0.])
        self.assertEqual(evaluate(inactive,[DipoleCut(6.,[(1,0.,0.,0.),(2,0.,0.,0.)])]).energy,0.)
        with self.assertRaisesRegex(ValueError,'unknown'):
            evaluate(state(),[DipoleField((0.,0.,1.),model().dipoles,particles=[99])])
        from matterweave import ChargeEquilibration
        provider = ChargeEquilibration([(1,1.,10.),(2,2.,10.)],cutoff=6.)
        with self.assertRaisesRegex(ValueError,'charge-dependent'):
            provider.validate_companions([provider,model()])

    def test_cutoff_and_periodic_images(self):
        s,p = state(),model()
        at_cutoff = replace(s,positions=[(1.,1.,1.),(7.,1.,1.)])
        result = evaluate(at_cutoff,[p])
        self.assertEqual(result.energy,0.)
        self.assertEqual(result.forces,((0.,0.,0.),)*2)
        wrapped = replace(s,positions=[(15.5,1.,1.),(2.3,1.6,1.4)])
        expected,actual = evaluate(s,[p]),evaluate(wrapped,[p])
        self.assertAlmostEqual(expected.energy,actual.energy,delta=2e-16)
        for name in ('forces','torques'):
            for a,b in zip(getattr(expected,name),getattr(actual,name)):
                for x,y in zip(a,b): self.assertAlmostEqual(x,y,delta=2e-16)


@skipUnless(np is not None,'requires optional NumPy')
class DipolarRuns(TestCase):
    def test_extended_energy_with_dipolar_shear_and_field(self):
        from matterweave.array_md import periodic_md
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        s = state()
        field = DipoleField((.04,-.03,.02),model().dipoles,virial_mode='position')
        controls = [dict(nvt=NoseHoover(.1,.3,tchain=3))]
        controls += [dict(npt=mode(.1,.00002,.3,2.,tchain=3,pchain=3)) for mode in
                     (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for control in controls:
            errors = []
            for dt in (.004,.002):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[model(),field],dt=dt,steps=round(.2/dt),**control))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertLess(errors[1],.27*errors[0])

    def test_exact_continuation_across_all_ensembles(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        s = state()
        terms = [model(),DipoleField((.04,-.03,.02),model().dipoles,virial_mode='position')]
        controls = [{},dict(nvt=NoseHoover(.1,.3,tchain=3)),dict(thermostat=Langevin(.1,.3,517,angmom=1.))]
        controls += [dict(npt=mode(.1,.00002,.3,2.,tchain=3,pchain=3)) for mode in
                     (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for control in controls:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=terms,dt=.002,steps=40,pressure=True,**control))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[13])
                for a,b in zip(restart(path,steps=27,pressure=True),frames[13:]):
                    for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.chain_state,b.chain_state)
                    self.assertEqual(a.settings.potentials,b.settings.potentials)

    def test_cli_protocol_and_safe_parameter_roundtrip(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_from_spec,potential_spec
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = state()
        term = model(include_charge_charge=False)
        self.assertEqual(potential_from_spec(potential_spec(term)),term)
        data = dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,
            masses=s.masses,types=s.types,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,
            angular_momenta=s.angular_momenta,potentials=[potential_spec(model())],dt=.002,steps=30)
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'state.npz'
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--backend','numpy',
                    '--pressure','--body-temperature'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            before = cli('--input',source,'--steps',13,'--checkpoint',path)
            after = cli('--resume',path,'--steps',17)
            self.assertEqual(before+after[1:],full)
            data.pop('steps')
            data['stages'] = [dict(name='heat',steps=10,nvt=dict(temperature=.1,tdamp=.3)),
                              dict(name='release',steps=20)]
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[14])
            for a,b in zip(restart(path,steps=30-frames[14].step,pressure=True),frames[14:]):
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)
