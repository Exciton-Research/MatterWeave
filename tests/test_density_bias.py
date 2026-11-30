#!/usr/bin/env python3
"""Collective density forces, fixed wavevectors, cell work and continuation."""

from dataclasses import replace
from fractions import Fraction
import json
from math import cos,fsum,isfinite,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DensityModeBias,State,Cell,evaluate,velocity_verlet,NoseHoover,
    Langevin,AxisNPT,minimize,MinimizationSettings)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def particle_state():
    return State((4,9,2,7),(1.,2.,3.,4.),((1.,2.,3.),(2.,2.5,3.1),(2.7,3.,2.),(3.2,2.1,2.4)),((.1,.02,-.01),(-.05,.03,.02),(.02,-.04,.01),(-.01,.03,-.02)),Cell((8.,9.,10.)))


class DensityBias(TestCase):
    def test_two_particle_analytic_energy_and_force(self):
        for theta in (.2,.9,2.4):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(theta,0.,0.)),((0.,)*3,)*2)
            for stiffness in (-2.,0.,3.):
                for target in (-.4,0.,1.1):
                    p=DensityModeBias((1.,0.,0.),stiffness,target);r=evaluate(s,[p]);amplitude=sqrt(2)*cos(theta/2);force=-stiffness*(amplitude-target)*sin(theta)/(2*amplitude);self.assertAlmostEqual(p.mode(s).amplitude,amplitude,places=14);self.assertAlmostEqual(r.energy,.5*stiffness*(amplitude-target)**2,places=14);self.assertAlmostEqual(r.forces[0][0],force,places=14);self.assertAlmostEqual(r.forces[1][0],-force,places=14)

    def test_selected_gradient_translation_and_permutation(self):
        s=particle_state();p=DensityModeBias((.7,-.3,.2),2.,.6,particles=(2,4,9),coordinates='unwrapped');r=evaluate(s,[p]);h=1e-6
        for i in range(4):
            for k in range(3):
                x=[list(row) for row in s.positions];x[i][k]+=h;a=evaluate(replace(s,positions=x),[p]).energy;x[i][k]-=2*h;b=evaluate(replace(s,positions=x),[p]).energy;self.assertAlmostEqual(r.forces[i][k],-(a-b)/(2*h),places=9)
        moved=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,(.4,-.7,.2))) for row in s.positions));self.assertAlmostEqual(evaluate(moved,[p]).energy,r.energy,places=14)
        for k in range(3):self.assertAlmostEqual(fsum(row[k] for row in r.forces),0.,places=14)
        order=(3,1,0,2);permuted=replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order));q=evaluate(permuted,[p]);self.assertEqual(q.energy,r.energy);self.assertEqual(q.forces,tuple(r.forces[i] for i in order))

    def test_full_affine_position_work_and_default_pressure_exclusion(self):
        s=particle_state();p=DensityModeBias((.7,-.3,.2),2.,.6,coordinates='unwrapped',virial_mode='position');r=evaluate(s,[p],virial=True);h=1e-6;components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=r.virial+r.virial_lower
        for k,(a,b) in enumerate(components):
            def energy(sign):
                points=tuple(tuple(x+sign*h*row[a] if j==b else x for j,x in enumerate(row)) for row in s.positions);return evaluate(replace(s,positions=points),[p]).energy
            self.assertAlmostEqual(moments[k],-(energy(1)-energy(-1))/(2*h),places=8)
        self.assertEqual(evaluate(s,[replace(p,virial_mode='none')],virial=True).virial,(0.,)*6)

    def test_reciprocal_cell_capture_and_wrapped_winding(self):
        cell=Cell((8.,9.,10.),(.7,-.3,.4));s=replace(particle_state(),cell=cell);p=DensityModeBias.from_cell(cell,(1,-2,1),stiffness=2.,target=.6);lattice=cell.vectors[1];positions=list(s.positions);positions[0]=tuple(x+3*v for x,v in zip(positions[0],lattice));q=replace(s,positions=positions);self.assertAlmostEqual(evaluate(s,[p]).energy,evaluate(q,[p]).energy,places=13);encoded=potential_spec(p);self.assertEqual(potential_from_spec(encoded),p);larger=replace(s,cell=Cell((10.,11.,12.),cell.tilts));self.assertEqual(p.wavevector,tuple(encoded['wavevector']));self.assertNotEqual(p.mode(larger).amplitude,DensityModeBias.from_cell(larger.cell,(1,-2,1),stiffness=2.,target=.6).mode(larger).amplitude)

    def test_zero_mode_quadratic_limit_and_nondifferentiable_target(self):
        s=State(tuple(range(4)),(1.,)*4,tuple((x,0.,0.) for x in (1.,-1.,pi+1.,-pi-1.)),((0.,)*3,)*4);p=DensityModeBias((1.,0.,0.),2.,0.);self.assertEqual(p.mode(s).amplitude,0.);self.assertEqual(evaluate(s,[p]).energy,0.);self.assertEqual(evaluate(s,[p]).forces,((0.,)*3,)*4)
        with self.assertRaisesRegex(ValueError,'undefined force'):evaluate(s,[replace(p,target=1.)])
        self.assertEqual(evaluate(s,[replace(p,target=1.,stiffness=0.)]).energy,0.)

    def test_finite_dimensional_energy_and_constant_modes(self):
        s=particle_state();p=DensityModeBias((.7,-.3,.2),1e-308,1e308);r=evaluate(s,[p]);self.assertEqual(r.energy,float(Fraction(.5)*Fraction(p.stiffness)*(Fraction(p.mode(s).amplitude)-Fraction(p.target))**2));self.assertTrue(all(isfinite(v) for row in r.forces for v in row));single=replace(p,particles=(4,),stiffness=3.,target=.2);self.assertEqual(single.mode(s).amplitude,1.);self.assertEqual(evaluate(s,[single]).forces,((0.,)*3,)*4);zero=replace(p,wavevector=(0.,)*3,stiffness=3.,target=.2);self.assertEqual(zero.mode(s).amplitude,2.);self.assertEqual(evaluate(s,[zero]).forces,((0.,)*3,)*4)

    def test_selection_validation_and_empty_group(self):
        s=particle_state();p=DensityModeBias((1.,0.,0.),2.,.5,particles=());self.assertEqual(evaluate(s,[p]).energy,0.);self.assertEqual(p.mode(s).count,0)
        for options in (dict(particles=(4,4)),dict(particles=(True,)),dict(coordinates='primary'),dict(virial_mode='cell'),dict(max_atoms=0)):
            with self.assertRaises(ValueError):DensityModeBias((1.,0.,0.),2.,.5,**options)
        for q in (replace(p,particles=(999,)),replace(p,particles=None,max_atoms=2)):
            with self.assertRaises(ValueError):evaluate(s,[q])
        with self.assertRaises(ValueError):DensityModeBias.from_cell(s.cell,(1.,0,0),stiffness=1.,target=0.)

    def test_second_order_conservative_trajectory_and_minimum(self):
        s=particle_state();p=DensityModeBias((.7,-.3,.2),2.,.6);initial=evaluate(s,[p]).energy+s.kinetic_energy;errors=[]
        for dt in (.004,.002,.001):errors.append(max(abs(r.energy+t.kinetic_energy-initial) for t,r in velocity_verlet(s,[p],dt,round(.1/dt))))
        self.assertTrue(all(3.9<a/b<4.1 for a,b in zip(errors,errors[1:])),errors)
        result=minimize(s,[p],settings=MinimizationSettings(maxiter=2000,ftol=1e-8));self.assertLess(abs(p.mode(result.state).amplitude-.6),1e-6)


@skipUnless(np is not None,'requires arrays extra')
class DensityBiasFrames(TestCase):
    def test_ensembles_and_finite_shapes_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=particle_state();p=DensityModeBias.from_cell(s.cell,(1,0,1),stiffness=2.,target=.6)
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)):
                for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93)),dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y')))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=8,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[4]);after=list(restart(path,steps=4,pressure=True));self.assertEqual(len(after),5)
                    for a,b in zip(after,frames[4:]):
                        self.assertEqual(p.mode(a),p.mode(b))
                        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_modes_capture_and_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=particle_state()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[dict(style='density_mode_bias',modes=[1,0,1],stiffness=2.,target=.6)],dt=.0002,stages=[dict(name='nve',steps=4),dict(name='nvt',steps=4,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();self.assertEqual(run.potentials[0].wavevector,s.cell.reciprocal((1,0,1)));frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[2:]))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
