"""Pressure relaxation, coupled axes, implicit origin shifts and complete phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BerendsenPressure,State,Cell,Evaluation,Morse,evaluate,velocity_verlet

try:
    import numpy as np
except ImportError:
    np=None


def system():return State((0,1,2,3),(1.,2.,1.5,.7),((1.,1.,1.),(2.,1.7,2.2),(3.2,2.5,1.4),(4.,3.2,2.5)),((.04,.02,.01),(-.02,.04,.03),(.03,-.01,.02),(-.01,.03,-.02)),Cell((8.,9.,10.)),types=(1,2,3,4))


def oracle(s,result,p,dt):
    with localcontext() as context:
        context.prec=100;D=Decimal;volume=D(1)
        for length in s.cell.lengths:volume*=D(length)
        pressure=[(D(result.virial[k])+sum((D(m)*D(v[k])**2 for m,v in zip(s.masses,s.velocities)),D(0)))/volume for k in range(3)];coupled=list(pressure)
        if p.couple!='none':
            indices=['xyz'.index(a) for a in p.couple];mean=sum((pressure[i] for i in indices),D(0))/len(indices)
            for i in indices:coupled[i]=mean
        scales=[(1+D(dt)*(coupled[i]-D(p.pressure))/(D(p.damping_time)*D(p.modulus)))**(D(1)/3) if axis in p.axes else D(1) for i,axis in enumerate('xyz')];selected=set(s.ids if p.dilate_particles is None else p.dilate_particles);positions=[tuple(float(D(x)*scale if pid in selected else D(x)+(scale-1)*D(length)/2) for x,scale,length in zip(row,scales,s.cell.lengths)) for pid,row in zip(s.ids,s.positions)];return positions,tuple(float(D(length)*scale) for length,scale in zip(s.cell.lengths,scales))


class BerendsenPressureLaw(TestCase):
    def test_independent_decimal_coupled_axes_full_and_partial_dilation(self):
        s=system();result=Evaluation(-.5,((0.,)*3,)*4,(.6,.3,.9,.1,.2,.3))
        for couple,partial in product(('none','xyz','xy','xz','yz'),(False,True)):
            p=BerendsenPressure(.15,.3,modulus=1.7,couple=couple,dilate_particles=(0,1) if partial else None);actual=p.response(s,result,.003);positions,lengths=oracle(s,result,p,.003);self.assertEqual(actual.state.velocities,s.velocities);self.assertEqual(actual.state.masses,s.masses)
            for row,expected in zip(actual.state.positions,positions):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=3e-15)
            for a,b in zip(actual.state.cell.lengths,lengths):self.assertAlmostEqual(a,b,delta=3e-15)
        p=BerendsenPressure(.15,.3,axes=('x',),couple='none');actual=p.response(s,result,.003);self.assertEqual(actual.state.cell.lengths[1:],s.cell.lengths[1:])

    def test_targets_axis_controls_finite_dimensional_increment_and_invalid_states(self):
        p=BerendsenPressure(.1,.3,final_pressure=-.2,ramp_steps=10,start_step=4,step_offset=2);self.assertEqual(p.target(0),(.1,)*3);self.assertEqual(p.target(12),(-.2,)*3)
        p=BerendsenPressure(0.,.3,axis_controls=(('x',.1,.2,.3),('y',.1,.2,.3),('z',-.2,-.4,.6)),couple='xy',ramp_steps=10);self.assertAlmostEqual(p.target(5)[2],-.3,delta=1e-16)
        s=State((0,1),(1e-200,1.),((0.,)*3,)*2,((1e-50,0.,0.),(0.,)*3),Cell((1e100,)*3));p=BerendsenPressure(0.,1.,modulus=1.,axes=('x',),couple='none',dilate_particles=(0,));actual=p.response(s,Evaluation(0.,((0.,)*3,)*2,(0.,)*6),1e300)
        with localcontext() as context:
            context.prec=500;D=Decimal;expected=D(1e300)*D(1e-200)*D(1e-50)**2/(6*D(1e100)**2);self.assertAlmostEqual(actual.state.positions[1][0]/float(expected),1.,delta=3e-15)
        self.assertEqual(actual.dilation,(1.,)*3);self.assertGreater(actual.state.positions[1][0],0.)
        s=system();result=Evaluation(0.,((0.,)*3,)*4,(0.,)*6)
        for kwargs in ({'couple':'bad'},{'axes':('x',)},{'modulus':0.},{'damping_time':0.},{'ramp_steps':3},{'axis_controls':(('x',0.,0.,.3),)},{'dilate_particles':(0,0)}):
            options=dict(pressure=0.,damping_time=.3);options.update(kwargs)
            with self.assertRaises(ValueError):BerendsenPressure(**options)
        for p,body in [(BerendsenPressure(1e3,.001),s),(BerendsenPressure(0.,.3,dilate_particles=(99,)),s),(BerendsenPressure(0.,.3),replace(s,cell=None)),(BerendsenPressure(0.,.3),replace(s,cell=replace(s.cell,tilts=(.1,0.,0.)))),(BerendsenPressure(0.,.3),replace(s,cell=replace(s.cell,periodic=(True,False,True))))]:
            with self.assertRaises(ValueError):p.response(body,result,.1)

    def test_scalar_cached_force_energy_and_virial_survive_cell_remap(self):
        s=system();pair=Morse(.2,1.3,1.1,3.5);control=BerendsenPressure(.05,.2,modulus=1.);frames=list(velocity_verlet(s,(pair,control),.003,steps=2));ordinary=list(velocity_verlet(s,(pair,),.003,steps=1,virial=True));before,cache=ordinary[-1];expected=control.apply(before,evaluation=cache,dt=.003);self.assertEqual(frames[1][0],expected);self.assertEqual(frames[1][1].forces,cache.forces);self.assertEqual(frames[1][1].energy,cache.energy);self.assertEqual(frames[1][1].virial,cache.virial);self.assertGreater(abs(cache.energy-evaluate(expected,(pair,)).energy),1e-5)
        second=list(velocity_verlet(expected,(pair,),.003,1,virial=True,_restart_evaluation=cache))[-1];expected=control.apply(second[0],evaluation=second[1],dt=.003);self.assertEqual(frames[2][0],expected)


@skipUnless(np is not None,'NumPy is optional')
class BerendsenPressureDynamics(TestCase):
    def test_point_array_scalar_phase_and_registered_run_file(self):
        import json
        from matterweave.array_md import periodic_md
        from matterweave.native import potential_spec,potential_from_spec
        from matterweave.runfile import read_run
        s=system();terms=(Morse(.2,1.3,1.1,3.5),BerendsenPressure(.05,.2,modulus=1.,dilate_particles=(0,1)));scalar=list(velocity_verlet(s,terms,.003,5,virial=True));arrays=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.003,steps=5,pressure=True));self.assertEqual(potential_from_spec(potential_spec(terms[1])),terms[1])
        for (a,result),b in zip(scalar,arrays):
            np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=3e-14);np.testing.assert_allclose(a.velocities,b.velocities,rtol=0,atol=3e-14);np.testing.assert_allclose(result.forces,b.forces,rtol=0,atol=3e-14);self.assertAlmostEqual(result.energy,b.potential_energy,delta=3e-14);np.testing.assert_allclose(a.cell.lengths,b.settings.box,rtol=0,atol=3e-14)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.003,steps=3)));run=read_run(path);self.assertEqual(run.potentials,terms)

    def test_complete_point_sphere_body_baths_and_pressure_free_restart(self):
        from matterweave import NoseHoover,Langevin,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();terms=(Morse(.2,1.3,1.1,3.5),BerendsenPressure(.05,.2,modulus=1.))
        for geometry,bath,observed in product(('point','sphere','body'),('nve','nvt','langevin'),(False,True)):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.001,steps=5,pressure=observed,**extra,**options))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=observed))
                for a,b in zip(tail,frames[2:]):
                    for name in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    np.testing.assert_array_equal(a.settings.box,b.settings.box);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
        with self.assertRaises(ValueError):list(periodic_md(s.positions,s.velocities,s.cell,potentials=terms,npt=IsotropicNPT(.01,.01,.3,1.),steps=0))
