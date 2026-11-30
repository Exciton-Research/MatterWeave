"""Prescribed cell rates, affine geometry, cached phase and changing tilt restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CellDeformation,Cell,State,Morse,evaluate,velocity_verlet
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,p,dt):
    with localcontext() as context:
        context.prec=100;D=Decimal;old=list(map(D,s.cell.lengths));tilt=list(map(D,s.cell.tilts));new=old.copy();shear=tilt.copy()
        for name,mode,rate in p.axial_rates:
            i='xyz'.index(name);new[i]=old[i]+D(rate)*D(dt) if mode=='vel' else old[i]*(D(rate)*D(dt)).exp()
        for name,mode,rate in p.tilt_rates:
            i=('xy','xz','yz').index(name);shear[i]=tilt[i]+D(rate)*D(dt) if mode=='vel' else tilt[i]*(D(rate)*D(dt)).exp()
        rows=[];selected=set(s.ids if p.particles is None else p.particles)
        for pid,row in zip(s.ids,s.positions):
            x,y,z=map(D,row)
            if p.remap=='x' and pid in selected:
                fz=z/old[2];fy=(y-tilt[2]*fz)/old[1];fx=(x-tilt[0]*fy-tilt[1]*fz)/old[0];value=(fx*new[0]+fy*shear[0]+fz*shear[1],fy*new[1]+fz*shear[2],fz*new[2])
            else:value=tuple(a+(b-c)/2 for a,b,c in zip((x,y,z),new,old))
            rows.append(tuple(map(float,value)))
        return rows,tuple(map(float,new)),tuple(map(float,shear))


class PrescribedCellLaw(TestCase):
    def test_independent_decimal_affine_maps_and_partial_remapping(self):
        s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1)))
        for remap,partial in product(('x','none'),(False,True)):
            p=CellDeformation((('x','vel',.2),('y','trate',.03),('z','vel',-.1)),(('xy','vel',.07),('xz','trate',-.05),('yz','vel',.02)),remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.004).state;positions,lengths,tilts=oracle(s,p,.004);self.assertEqual(actual.velocities,s.velocities)
            for row,expected in zip(actual.positions,positions):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=3e-15)
            for a,b in zip(actual.cell.lengths+actual.cell.tilts,lengths+tilts):self.assertAlmostEqual(a,b,delta=3e-15)

    def test_finite_dimensional_increments_and_geometry_guards(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)));p=CellDeformation((('x','trate',1e-300),),remap='none');response=p.response(s,1e-300);self.assertGreater(response.state.positions[0][0],0.);self.assertAlmostEqual(response.state.positions[0][0]/5e-301,1.,delta=4e-15);self.assertEqual(response.state.cell.lengths,s.cell.lengths)
        for kwargs in ({},{'axial_rates':(('x','bad',1.),)},{'axial_rates':(('x','vel',0.),('x','trate',1.))},{'axial_rates':(('x','vel',1.),),'remap':'v'},{'tilt_rates':(('xy','vel',1.),),'particles':(0,0)}):
            with self.assertRaises(ValueError):CellDeformation(**kwargs)
        s=system()
        for p,body,dt in [(CellDeformation((('x','vel',-10.),)),s,1.),(CellDeformation(tilt_rates=(('xy','trate',.1),)),s,.001),(CellDeformation((('x','vel',1.),),particles=(99,)),s,.001),(CellDeformation((('x','vel',1.),)),replace(s,cell=None),.001)]:
            with self.assertRaises(ValueError):p.response(body,dt)

    def test_scalar_cached_force_phase_after_prescribed_box_change(self):
        s=system();pair=Morse(.2,1.3,1.1,3.5);p=CellDeformation((('x','vel',.2),),(('xy','vel',.07),));before,result=list(velocity_verlet(s,(pair,),.003,1,virial=True))[-1];expected=p.apply(before,dt=.003);actual,cache=list(velocity_verlet(s,(pair,p),.003,1))[-1];self.assertEqual(actual,expected);self.assertEqual(cache.forces,result.forces);self.assertEqual(cache.energy,result.energy);self.assertGreater(abs(evaluate(actual,(pair,)).energy-cache.energy),1e-7)


@skipUnless(np is not None,'NumPy is optional')
class PrescribedCellDynamics(TestCase):
    def test_initially_orthogonal_lj_array_scalar_and_all_geometry_bath_restarts(self):
        from matterweave import LennardJones,NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();pair=LennardJones(epsilon=.1,sigma=.8,cutoff=3.5);p=CellDeformation((('x','vel',.2),('z','trate',-.02)),(('xy','vel',.07),));scalar=list(velocity_verlet(s,(pair,p),.001,5,virial=True));arrays=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,model=pair,potentials=[p],dt=.001,steps=5,pressure=True))
        for (a,result),b in zip(scalar,arrays):np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=3e-14);np.testing.assert_allclose(result.forces,b.forces,rtol=0,atol=3e-14);np.testing.assert_allclose(a.cell.tilts,b.settings.cell.tilts,rtol=0,atol=3e-14)
        for geometry,bath in product(('point','sphere','body'),('nve','nvt','langevin')):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,model=pair,potentials=[p],dt=.001,steps=5,pressure=True,**extra,**options))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for name in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_run_file_deleted_input_protocol_with_variable_timestep(self):
        import json
        from matterweave.native import potential_spec,potential_from_spec
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=CellDeformation((('x','vel',.2),),(('xy','vel',.07),));self.assertEqual(potential_from_spec(potential_spec(p)),p)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertAlmostEqual(frames[-1].settings.cell.lengths[0],8.+.2*(3*.001+4*.002),delta=4e-15)
            for mid in (2,3,4,6):
                cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.protocol_state,b.protocol_state)
