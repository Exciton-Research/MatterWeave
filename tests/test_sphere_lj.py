"""Live diameter mixing, physical cutoffs, molecular weights and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SphereLennardJones,SphereLennardJonesMixture,SpecialBonds,PeriodicImages,ImageSpecialBonds,State,Cell,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_particle_expressions import system as expression_system

try:
    import numpy as np
except ImportError:
    np=None


def model(rule='geometric',mode='none',override=False):
    rows=((1,1,.4,2.7),(2,2,.7,2.2))
    if override:rows+=((1,2,.3,2.4),)
    return SphereLennardJonesMixture(rows,mix=rule,cutoff_mode=mode)


def system():
    s=expression_system()
    return replace(s,positions=tuple(tuple(.8*v for v in row) for row in s.positions))


def oracle(p,r,ra,rb,first=1,second=1):
    # Evaluate the law at the binary mixed diameter and physical cutoff;
    # the independent Decimal arithmetic retains the cutoff cancellation.
    epsilon,ratio=p._parameters_for(first,second);diameter=p._sigma(ra,rb);physical_cutoff=ratio*diameter
    with localcontext() as ctx:
        ctx.prec=110;r,epsilon,sigma,cut=map(Decimal,(r,epsilon,diameter,physical_cutoff))
        if not epsilon or not sigma or r>=cut:return 0.,0.
        t=(sigma/r)**6;energy=4*epsilon*(t*t-t);force=24*epsilon*(2*t*t-t)/r
        if p.cutoff_mode!='none':
            edge=(sigma/cut)**6;ec=4*epsilon*(edge*edge-edge);fc=24*epsilon*(2*edge*edge-edge)/cut;energy-=ec
            if p.cutoff_mode=='force_shift':energy+=(r-cut)*fc;force-=fc
        return float(energy),float(force)


def write_data(path,p,s=None,diagonal=True):
    s=system() if s is None else s;lines=['Live diameter LJ','',f'{len(s.ids)} atoms',f'{max(s.types)} atom types']
    lines += [f'0 {v:.17g} {a}lo {a}hi' for a,v in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    lines+=['',('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # lj/cut/sphere','']
    for a,b,*row in p.coefficients:lines.append(' '.join(map(str,(a,*row) if diagonal else (a,b,*row))))
    lines+=['','Atoms # sphere','']
    for i,(t,m,r,x) in enumerate(zip(s.types,s.masses,s.radii,s.positions)):
        density=m/(4*pi*r**3/3) if r else m;lines.append(' '.join(map(str,(i+1,t,2*r,density,*x))))
    lines+=['','Velocities','']
    for i,(v,w) in enumerate(zip(s.velocities,s.angular_velocities)):lines.append(' '.join(map(str,(i+1,*v,*w))))
    path.write_text('\n'.join(lines)+'\n')


class SphereLJPhysics(TestCase):
    def test_independent_diameters_shifts_and_zero_radius_limits(self):
        for rule,mode,ra,rb in product(('geometric','arithmetic'),('none','energy_shift','force_shift'),(0.,.2),(.3,)):
            p=SphereLennardJones(.4,2.5,mix=rule,cutoff_mode=mode);sigma=p._sigma(ra,rb)
            if not sigma:self.assertEqual(p.radial(0.,ra,rb),(0.,0.));continue
            for r in (.8*sigma,sigma,1.3*sigma,2*sigma,nextafter(2.5*sigma,0.),2.5*sigma):
                for x,y in zip(p.radial(r,ra,rb),oracle(p,r,ra,rb)):
                    if y:self.assertAlmostEqual(x/y,1.,delta=3e-13)
                    else:self.assertAlmostEqual(x,0.,delta=2e-14)

    def test_cartesian_and_all_cell_derivatives_with_fixed_particle_radii(self):
        s=system();h=2e-6
        for rule,mode in product(('geometric','arithmetic'),('none','energy_shift','force_shift')):
            p=model(rule,mode);a=evaluate(s,(p,),virial=True)
            self.assertNotEqual(a.energy,0.);self.assertGreater(max(abs(v) for row in a.forces for v in row),.01)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)

    def test_live_neighbor_reach_type_mixing_and_stable_extreme_scaling(self):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(1.3,0.,0.)),((0.,)*3,)*2,radii=(.2,.2));p=SphereLennardJones(.4,2.5)
        self.assertEqual(evaluate(s,(p,)).energy,0.);larger=replace(s,radii=(.3,.3));self.assertNotEqual(evaluate(larger,(p,)).energy,0.);self.assertEqual(p.interaction_cutoff(larger),1.5)
        for rule in ('geometric','arithmetic'):
            p=model(rule);self.assertAlmostEqual(p._parameters[1,2][0],(.4*.7)**.5,delta=2e-16);self.assertEqual(model(rule,override=True)._parameters[1,2],(.3,2.4))
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        for scale in (1e-200,1e200):
            p=SphereLennardJones(scale);s=State((0,1),(1/scale,)*2,((0.,0.,0.),(scale,0.,0.)),((0.,)*3,)*2,radii=(scale/2,)*2);a=evaluate(s,(p,),virial=True);self.assertEqual(a.energy,0.);self.assertAlmostEqual(a.forces[1][0],24.,delta=2e-11)

    def test_complete_images_molecular_channels_and_validation(self):
        s=system();p=model();special=SpecialBonds(((0,1),(1,2),(2,3)),(.2,.4,.6),(0.,)*3);a=evaluate(s,(replace(p,special_bonds=special),));b=evaluate(s,(replace(p,special_bonds=replace(special,coul=(1.,)*3)),));self.assertEqual(a,b)
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),radii=(.5,));p=PeriodicImages(SphereLennardJones(.3,2.2));a=evaluate(s,(p,),virial=True);self.assertEqual(a.forces,((0.,)*3,));self.assertNotEqual(a.energy,0.);dielectric_tests.DielectricPhysics.affine(self,p,s,a)
        weighted=replace(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),(.2,.4,.6),(0.,)*3));b=evaluate(s,(weighted,));self.assertAlmostEqual(b.energy,a.energy-.8*p.pair.radial(1.73,.5,.5)[0],delta=2e-17);self.assertEqual(weighted,potential_from_spec(json.loads(json.dumps(potential_spec(weighted)))))
        with self.assertRaises(ValueError):SphereLennardJones(mix='sixthpower')
        with self.assertRaises(ValueError):SphereLennardJonesMixture(((1,2,.3),))
        with self.assertRaises(ValueError):evaluate(replace(s,radii=None,angular_velocities=None),(p,))
        with self.assertRaises(ValueError):SphereLennardJones().radial(0.,.2,.3)
        self.assertEqual(SphereLennardJones(epsilon=0.).radial(0.,.2,.3),(0.,0.))

    def test_source_coefficient_imports_both_json_forms_and_file_independence(self):
        from matterweave.runfile import read_run
        for rule,dictionary in product(('geometric','arithmetic'),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model(rule);data=root/'spheres.data';write_data(data,p);coeff=read_lammps_data(data).pair_coefficients('lj/cut/sphere');self.assertEqual(coeff,p.coefficients);params=dict(lammps_coefficients='lj/cut/sphere',cutoff_ratio=2.5,mix=rule);entries=dict(sphere_lj_mixture=params) if dictionary else [dict(params,style='sphere_lj_mixture')];source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,steps=3)));run=read_run(source);source.unlink();data.unlink();self.assertEqual(run.potentials,(p,));self.assertAlmostEqual(evaluate(run.state,run.potentials).energy,evaluate(system(),(p,)).energy,delta=2e-16)


@skipUnless(np is not None,'requires arrays extra')
class SphereLJRuns(TestCase):
    def test_sphere_baths_rotation_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((10.,)*3));p=model();s=replace(s,angular_velocities=((.01,.02,.03),)*4)
        with TemporaryDirectory() as tmp:
            for mode,controls in product(('none','energy_shift','force_shift'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(replace(p,cutoff_mode=mode),),dt=.0001,steps=6,pressure=True,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_imports_survive_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            root=Path(tmp);p=model();data=root/'spheres.data';write_data(data,p);source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=dict(sphere_lj_mixture=dict(lammps_coefficients='lj/cut/sphere')),dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);source.unlink();data.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
            for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
