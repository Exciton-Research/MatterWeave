"""Constrained charge oscillators, total energy and complete phase continuation."""

from dataclasses import replace
import csv
import io
from math import cos,sin,sqrt,fsum
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ChargeDynamics,ChargeEquilibration,COMB,PolarizableQEq,InducedDipoles,DipoleCut,
    DipoleEwald,DipolePPPM,State,Cell,evaluate,velocity_verlet,kinetic_temperature,Coulomb,minimize)
from matterweave.native import potential_from_spec,potential_spec
from tests.test_comb import records,model as comb,system as comb_state
from tests.test_reaxff import model as reaxff,system as reaxff_state

try:
    import numpy as np
except ImportError:
    np=None


def model():
    return ChargeDynamics(ChargeEquilibration(((1,-.4,3.),(2,.2,4.)),cutoff=3.),mass_by_type=((1,.3),(2,.7)))


def system():
    return State((0,1),(1.,2.),((2.,2.,2.),(4.,2.1,2.)),((.01,.02,.03),(-.02,.01,.01)),
        Cell((8.,9.,10.)),types=(1,2),charges=(.15,-.15),charge_velocities=(.02,-.02))


class ChargePhase(TestCase):
    def test_independent_unequal_mass_charge_oscillator_and_energy_refinement(self):
        p=model();s=replace(system(),masses=(1e30,1e30),positions=((0.,)*3,(2.,0.,0.)),velocities=((0.,)*3,)*2)
        # Charge sum zero leaves one coordinate q with inertial mass .3+.7.
        # U=(-.4-.2)q + (3+4-2/2)q^2/2, hence q*=.1, omega=sqrt(6).
        frequency=sqrt(6.);errors=[];drifts=[]
        for dt in (.004,.002,.001):
            maximum=drift=0.;initial=None
            for state,result in velocity_verlet(s,[p],dt,round(.2/dt)):
                t=state.step*dt
                exact=.1+.05*cos(frequency*t)+(.02/frequency)*sin(frequency*t)
                maximum=max(maximum,abs(state.charges[0]-exact))
                energy=result.energy+state.kinetic_energy+p.kinetic_energy(state)
                if initial is None:initial=energy
                drift=max(drift,abs(energy-initial))
                self.assertAlmostEqual(fsum(state.charges),0.,delta=1e-17)
                self.assertAlmostEqual(fsum(state.charge_velocities),0.,delta=1e-17)
                self.assertAlmostEqual(p.kinetic_energy(state),.5*state.charge_velocities[0]**2,delta=1e-17)
            errors.append(maximum);drifts.append(drift)
        for a,b in zip(errors,errors[1:]):self.assertTrue(3.9<a/b<4.1)
        for a,b in zip(drifts,drifts[1:]):self.assertTrue(3.9<a/b<4.1)

    def test_mass_metric_projection_selected_sites_and_singleton(self):
        p=replace(model(),particles=(17,24))
        s=State((17,24,31),(1.,)*3,((0.,)*3,(2.,0.,0.),(5.,0.,0.)),((0.,)*3,)*3,
            types=(1,2,1),charges=(.2,.3,.4),charge_velocities=(.4,.2,0.))
        initial=p.initialize(s)
        self.assertAlmostEqual(initial.charges[0],-.15,delta=8e-17)
        self.assertAlmostEqual(initial.charges[1],.15,delta=8e-17)
        self.assertEqual(initial.charges[2],.4)
        self.assertAlmostEqual(initial.charge_velocities[0],-.02,delta=8e-17)
        self.assertAlmostEqual(initial.charge_velocities[1],.02,delta=8e-17)
        end=list(velocity_verlet(initial,[p],.0001,3))[-1][0]
        self.assertEqual(end.charges[2],.4);self.assertEqual(end.charge_velocities[2],0.)
        singleton=replace(p,particles=(17,),total_charge=.12)
        fixed=singleton.initialize(replace(s,charge_velocities=(1e-17,0.,0.)))
        self.assertEqual(fixed.charge_velocities,(0.,)*3)
        self.assertEqual(list(velocity_verlet(fixed,[singleton],.0001,3))[-1][0].charges,fixed.charges)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_complete_charge_energy_gradients_and_instantaneous_charge_forces(self):
        polar=InducedDipoles(((1,.02),(2,.01)),DipoleCut(6.,((1,0.,0.,0.),(2,0.,0.,0.))))
        models=((comb(),comb_state()),(reaxff(equilibrate_charges=False),replace(reaxff_state(),charges=(.2,-.1,-.1))),
            (PolarizableQEq(((1,-.2,3.),(2,.3,4.)),polar),comb_state()))
        h=1e-6
        for parent,state in models:
            p=ChargeDynamics(parent,mass=.01)
            instantaneous=evaluate(state,[p],virial=True)
            expected=parent.evaluate_equilibrated(state,virial=True)
            self.assertEqual(instantaneous.energy,expected.energy)
            self.assertEqual(instantaneous.forces,expected.forces)
            self.assertEqual(instantaneous.virial,expected.virial)
            gradient=parent.charge_gradient(state)
            for i in range(3):
                values=[]
                for sign in (-1,1):
                    charges=list(state.charges);charges[i]+=sign*h
                    values.append(evaluate(replace(state,charges=charges),[p]).energy)
                self.assertAlmostEqual(gradient[i],(values[1]-values[0])/(2*h),delta=2e-7)

    def test_validation_minimization_and_fixed_site_velocities(self):
        p=model();s=system()
        for options in (dict(mass=0.),dict(mass=True),dict(mass_by_type=((1,.2),(1,.3))),
                dict(mass_by_type=((1,-1.),)),dict(particles=(0,0)),dict(model=Coulomb())):
            with self.assertRaises(ValueError):replace(p,**options)
        with self.assertRaisesRegex(ValueError,'original|require'):
            next(velocity_verlet(s,[],.001,1))
        with self.assertRaisesRegex(ValueError,'complete electric energy'):evaluate(s,[p,Coulomb()])
        with self.assertRaisesRegex(ValueError,'dynamics rather'):minimize(s,[p])
        with self.assertRaisesRegex(ValueError,'missing an active'):replace(p,mass_by_type=((1,.3),)).initialize(s)
        with self.assertRaisesRegex(ValueError,'unknown IDs'):replace(p,particles=(99,)).initialize(s)
        with self.assertRaisesRegex(ValueError,'fixed charge'):replace(p,particles=(0,)).initialize(s)
        with self.assertRaises(ValueError):replace(s,charge_velocities=(True,False))
        with self.assertRaises(ValueError):replace(s,charge_velocities=(0.,float('nan')))


@skipUnless(np is not None,'requires arrays extra')
class ChargePhaseArrays(TestCase):
    def test_cli_reports_charge_hamiltonian_in_both_engines(self):
        p=model();s=system()
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,box=s.cell.lengths,
                potentials=[potential_spec(p)],dt=.001,steps=3)))
            rows=[]
            for backend in ('python','numpy'):
                result=subprocess.run([sys.executable,'-m','matterweave','--input',str(source),'--backend',backend,
                    '--extended-energy','--pressure'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                records=list(csv.DictReader(io.StringIO(result.stdout)));self.assertEqual(len(records),4)
                self.assertAlmostEqual(float(records[0]['extended_energy'])-float(records[0]['total']),
                    p.kinetic_energy(s),delta=1e-12)
                rows.append(records)
            self.assertEqual(rows[0],rows[1])

    def test_adiabatic_dipoles_spheres_and_long_range_charge_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        for cls in (DipoleCut,DipoleEwald,DipolePPPM):
            for slab in ((False,) if cls is DipoleCut else (False,True)):
                options=(dict(alpha=.8,kmax=2,neutralizing_background=True,slab_factor=3. if slab else None)
                    if cls is DipoleEwald else dict(alpha=.8,mesh=(8,10,12),order=4,neutralizing_background=True,
                        slab_factor=3. if slab else None) if cls is DipolePPPM else {})
                kernel=cls(3.,((1,0.,0.,0.),(2,0.,0.,0.)),**options)
                parent=PolarizableQEq(((1,-.4,3.),(2,.2,4.)),InducedDipoles(((1,.02),(2,.01)),kernel,field=(.01,-.02,.03)))
                p=ChargeDynamics(parent,mass=.5,total_charge=.1)
                cell=Cell(s.cell.lengths,periodic=(True,True,not slab))
                cases=[]
                for geometry in ({},dict(radii=(.4,.6))):
                    frames=list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,types=s.types,charges=s.charges,
                        charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,pressure=True,**geometry))
                    self.assertLess(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames),1e-9)
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'polar.npz';save_checkpoint(path,frames[3]);actual=list(restart(path,steps=3,pressure=True))
                    for a,b in zip(actual,frames[3:]):
                        np.testing.assert_array_equal(a.charge_velocities,b.charge_velocities)
                        np.testing.assert_array_equal(a.charges,b.charges)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                    cases.append(frames)
                for point,sphere in zip(*cases):
                    np.testing.assert_allclose(point.charges,sphere.charges,rtol=0.,atol=1e-15)
                    np.testing.assert_allclose(point.forces,sphere.forces,rtol=0.,atol=1e-15)

    def test_scalar_array_phase_and_physical_temperature(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p=model();s=system()
        expected=list(velocity_verlet(s,[p],.0001,6,virial=True))
        actual=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
            charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,pressure=True))
        for (state,result),frame in zip(expected,actual):
            np.testing.assert_allclose(state.positions,frame.positions,rtol=0.,atol=1e-15)
            np.testing.assert_allclose(state.charges,frame.charges,rtol=0.,atol=1e-16)
            np.testing.assert_allclose(state.charge_velocities,frame.charge_velocities,rtol=0.,atol=1e-16)
            self.assertEqual(p.kinetic_energy(frame),frame.charge_kinetic_energy)
            self.assertFalse(frame.charge_velocities.flags.writeable)
            self.assertAlmostEqual(kinetic_temperature(frame),2*frame.kinetic_energy/6,delta=1e-17)
            self.assertEqual(frame.extended_energy,frame.potential_energy+frame.kinetic_energy+frame.charge_kinetic_energy)
        frames=list(periodic_md(s.positions,s.velocities,s.cell,types=s.types,charges=s.charges,
            charge_velocities=s.charge_velocities,potentials=[p],dt=.001,steps=4))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'scalar-mass.npz';save_checkpoint(path,frames[2]);continued=list(restart(path,steps=2))
        for a,b in zip(continued,frames[2:]):
            np.testing.assert_array_equal(a.charge_velocities,b.charge_velocities)
            self.assertEqual(a.extended_energy,b.extended_energy)
            self.assertEqual(p.kinetic_energy(a),a.charge_kinetic_energy)

    def test_exact_point_sphere_body_ensemble_phase_continuation(self):
        from matterweave import NoseHoover,IsotropicNPT,AnisotropicNPT,TriclinicNPT,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p=model();s=system()
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.4,.6),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))),
                ('body',dict(semiaxes=((.4,.5,.6),)*2,angular_momenta=((.01,.02,.03),(-.01,.02,-.03))))):
            baths=({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),
                dict(nvt=NoseHoover(.1,.3,final_temperature=.2,ramp_steps=6)),
                dict(npt=IsotropicNPT(.1,.001,.3,1.,final_pressure=.002,ramp_steps=6)),
                dict(npt=AnisotropicNPT(.1,.001,.3,1.)),dict(npt=TriclinicNPT(.1,.001,.3,1.)),
                dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy')),
                dict(thermostat=Langevin(.1,.3,83,**(dict(omega=True) if kind=='sphere' else dict(angmom=3.3) if kind=='body' else {}))))
            for bath in baths:
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,pressure=True,**geometry,**bath))
                if any(getattr(control,'ramp_steps',None) for control in bath.values()):
                    self.assertTrue(all(f.extended_energy is None for f in frames))
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3])
                    with np.load(path,allow_pickle=False) as archive:
                        self.assertEqual(json.loads(archive['metadata'].item())['version'],26)
                    actual=list(restart(path,steps=3,pressure=True))
                for a,b in zip(actual,frames[3:]):
                    for name in ('positions','velocities','forces','charges','charge_velocities','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.charge_kinetic_energy,b.charge_kinetic_energy)
                    self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_nested_file_protocol_continues_phase_after_originals_deleted(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=comb_state()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';coeff=root/'field.comb';checkpoint=root/'continued.npz'
            coeff.write_text('\n'.join(' '.join(map(str,row)) for row in records())+'\n')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,charges=s.charges,charge_velocities=[.02,-.01,-.01],box=s.cell.lengths,dt=.0001,
                potentials=[dict(style='charge_dynamics',mass=.1,model=dict(style='comb',file=coeff.name,
                    type_elements=[[1,'X'],[2,'Y']],coupling=.7))],stages=[dict(name='free',steps=4),
                    dict(name='warm',steps=4,nvt=dict(temperature=.1,tdamp=.3)),
                    dict(name='pressure',steps=4,npt=dict(temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            run=read_run(source);self.assertIn(coeff,run.source_paths)
            frames=list(run_protocol(run,pressure=True));save_checkpoint(checkpoint,frames[2]);source.unlink();coeff.unlink()
            actual=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces','charges','charge_velocities'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.charge_kinetic_energy,b.charge_kinetic_energy)
                self.assertEqual(a.extended_energy,b.extended_energy)

    def test_corrupted_phase_and_metadata_are_rejected(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p=model();s=system()
        frame=next(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
            charge_velocities=s.charge_velocities,potentials=[p],dt=.001,steps=0))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'valid.npz';save_checkpoint(path,frame)
            with np.load(path,allow_pickle=False) as archive:original={name:archive[name] for name in archive.files}
            changes=({'version':26.0},{'charge_dynamics_base_version':True},{'charge_kinetic_energy':-1.},
                {'charge_kinetic_energy':.3},{'version':14},{'potentials':[]})
            for change in changes:
                data=dict(original);metadata=json.loads(data['metadata'].item());metadata.update(change)
                data['metadata']=json.dumps(metadata);bad=root/'bad.npz';np.savez(bad,**data)
                with self.assertRaises(ValueError):list(restart(bad,steps=0))
            for rates in ((.1,.1),(float('nan'),0.),(True,False),(.1,)):
                data=dict(original,charge_velocities=np.asarray(rates));bad=root/'bad.npz';np.savez(bad,**data)
                with self.assertRaises(ValueError):list(restart(bad,steps=0))
            data=dict(original);del data['charge_velocities'];bad=root/'bad.npz';np.savez(bad,**data)
            with self.assertRaises(ValueError):list(restart(bad,steps=0))


if __name__=='__main__':
    import unittest
    unittest.main()
