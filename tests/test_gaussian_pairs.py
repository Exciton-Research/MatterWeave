"""Gaussian pair laws, signed mixing, bounded overlaps and imported dynamics."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,log,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (GaussianPair,GaussianBarrier,GaussianMixture,RadialMixture,SpecialBonds,
    PeriodicImages,ImageSpecialBonds,State,Cell,evaluate,read_lammps_data)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_mie import system

try:
    import numpy as np
except ImportError:
    np=None


def mixture(method='well',mix='geometric',mode='none',override=False):
    rows=((1,1,.4,.8,2.7),(2,2,-.7,1.3,3.2)) if method=='well' else ((1,1,.4,1.1,.5,2.7),(2,2,-.7,1.4,.7,3.2))
    if override:rows+=((1,2,.2,1.1,3.),) if method=='well' else ((1,2,.2,1.2,.6,3.),)
    return GaussianMixture(rows,method=method,mix=mix,cutoff_mode=mode)


def write_data(path,p,*,diagonal=True):
    s=system();style='gauss' if p.method=='well' else 'gauss/cut'
    coefficients='\n'.join(' '.join(map(str,(a,*row) if diagonal else (a,b,*row))) for a,b,*row in p.coefficients)
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Gaussian pair import\n\n4 atoms\n2 atom types\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n'
        '\nMasses\n\n1 1\n2 2\n\n'+('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # '+style+'\n\n'+coefficients+
        '\n\nAtoms # full\n\n'+atoms+'\n\nVelocities\n\n'+velocities+'\n')


class GaussianPairPhysics(TestCase):
    def test_analytic_energy_force_signs_normalization_and_shifts(self):
        for method,mode,r in product(('well','barrier'),('none','energy_shift','force_shift'),(0.,.4,1.2,2.4)):
            p=GaussianPair(-.4,.8,2.8,cutoff_mode=mode) if method=='well' else GaussianBarrier(-.4,0.,.5,2.8,cutoff_mode=mode)
            def law(r):
                if method=='well':energy=.4*exp(-.8*r*r);return energy,1.6*r*energy
                energy=-.4/(sqrt(2*pi)*.5)*exp(-.5*(r/.5)**2);return energy,r/.25*energy
            expected,force=law(r)
            if mode!='none':
                edge,edge_force=law(p.cutoff);expected-=edge
                if mode=='force_shift':expected+=(r-p.cutoff)*edge_force;force-=edge_force
            state=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            if not r and force:
                with self.assertRaises(ValueError):evaluate(state,(p,))
            else:
                actual=evaluate(state,(p,));self.assertAlmostEqual(actual.energy,expected,delta=3e-16)
                self.assertAlmostEqual(actual.forces[0][0],force,delta=3e-16)
        self.assertEqual(GaussianPair(.4,0.).radial(2.),(-.4,0.))
        p=GaussianPair(.4,-.2);energy=-.4*exp(.2)
        self.assertAlmostEqual(p.radial(1.)[0],energy,delta=2e-16)
        self.assertAlmostEqual(p.radial(1.)[1],-.4*energy,delta=2e-16)

    def test_signed_source_type_mixing_and_explicit_overrides(self):
        for method,rule in product(('well','barrier'),('geometric','arithmetic','sixthpower')):
            p=mixture(method,rule);child=p._table._parameters[1,2]
            distance=lambda a,b:sqrt(a*b) if rule=='geometric' else (a+b)/2 if rule=='arithmetic' else ((a**6+b**6)/2)**(1/6)
            if method=='well':
                amplitude=-sqrt(.4*.7)
                if rule=='sixthpower':
                    a,b=sqrt(.5/.8),sqrt(.5/1.3);amplitude*=2*a**3*b**3/(a**6+b**6)
                self.assertAlmostEqual(child.amplitude,amplitude,delta=3e-16)
                width=distance(sqrt(.5/.8),sqrt(.5/1.3));self.assertAlmostEqual(child.decay,.5/width**2,delta=3e-16)
            else:
                height=sqrt(.4*.7)
                if rule=='sixthpower':height*=2*.5**3*.7**3/(.5**6+.7**6)
                self.assertAlmostEqual(child.integral,height,delta=3e-16)
                self.assertEqual(child.center,distance(1.1,1.4));self.assertEqual(child.width,distance(.5,.7))
            override=mixture(method,rule,override=True);self.assertEqual(override._table._parameters[1,2].cutoff,3.)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        both=GaussianMixture(((1,1,.4,-.8,2.7),(2,2,.7,-1.3,3.2)))
        self.assertLess(both._table._parameters[1,2].decay,0.)
        with self.assertRaises(ValueError):GaussianMixture(((1,1,.4,0.,2.7),(2,2,.7,1.3,3.2)))
        explicit=GaussianMixture(((1,1,.4,0.,2.7),(2,2,.7,1.3,3.2),(1,2,.3,.4,3.)))
        self.assertEqual(explicit._table._parameters[1,1].decay,0.)
        extreme=GaussianMixture(((1,1,1e300,0.,1e-100,3.),(2,2,1e300,0.,1e50,3.)),method='barrier',mix='sixthpower')
        self.assertAlmostEqual(extreme._table._parameters[1,2].integral/2e-150,1.,delta=3e-13)

    def test_cartesian_and_all_affine_work_under_fractional_weights(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for method,mode in product(('well','barrier'),('none','energy_shift','force_shift')):
            p=replace(mixture(method,'arithmetic',mode),special_bonds=special);actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-10)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-10)

    def test_smooth_overlap_cusps_far_tails_and_kernel_underflow(self):
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for p in (GaussianPair(.4,.8),GaussianBarrier(.4,0.,.5)):
            self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(s,(GaussianBarrier(.4,1.,.5),))
        width=1e-300;p=GaussianBarrier(width*sqrt(2*pi),0.,width)
        r=width*sqrt(1500.);energy,force=p.radial(r)
        self.assertEqual(energy,0.);self.assertGreater(force,0.)
        with localcontext() as ctx:
            ctx.prec=80;h,w,x=map(Decimal.from_float,(p.integral,p.width,r))
            value=h/w/Decimal.from_float(sqrt(2*pi))*(-x*x/(2*w*w)).exp()
            expected=float(x/(w*w)*value)
        self.assertAlmostEqual(force/expected,1.,delta=5e-13)
        self.assertEqual(GaussianBarrier(1.,1.,1e-300).radial(10.),(0.,0.))
        for options in (dict(width=0.),dict(width=-1.)):
            with self.assertRaises(ValueError):GaussianBarrier(**options)
        with self.assertRaises(ValueError):GaussianPair(1.,-1000.).radial(2.)

    def test_primitive_images_resolved_exclusions_and_geometric_occupancy(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
        for p in (GaussianPair(.4,.8,2.8),GaussianBarrier(.4,1.,.5,2.8)):
            actual=evaluate(s,(PeriodicImages(p),),virial=True);energy,force=p.radial(2.)
            self.assertAlmostEqual(actual.energy,3*energy,delta=1e-16);self.assertEqual(actual.forces,((0.,)*3,))
            for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=1e-16)
            excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,)*3))
            self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*energy,delta=1e-16)
        s=system();p=GaussianPair(.4,.1,3.2)
        expected=sum(sum(v*v for v in s.displacement(i,j))<5 for i in range(4) for j in range(i+1,4))
        self.assertEqual(p.occupancy(s),expected)
        table=GaussianMixture(((1,1,.4,.1,3.2),(2,2,.4,.1,3.2)))
        self.assertEqual(table.occupancy(s),expected)
        inside=sum(sum(v*v for v in s.displacement(i,j))<2.5**2 for i in range(4) for j in range(i+1,4))
        self.assertEqual(GaussianPair(.4,0.).occupancy(s),inside)

    def test_source_coefficients_missing_cutoffs_and_explicit_hybrid_table(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for method,diagonal in product(('well','barrier'),(False,True)):
                p=mixture(method,override=not diagonal);write_data(path,p,diagonal=diagonal)
                style='gauss' if method=='well' else 'gauss/cut'
                self.assertEqual(GaussianMixture(read_lammps_data(path).pair_coefficients(style),method=method),p)
                lines=[];coefficients=False
                for line in path.read_text().splitlines():
                    if line.startswith('Pair'):coefficients=True
                    elif line.startswith('Atoms'):coefficients=False
                    elif coefficients and line.strip():line=line.rsplit(' ',1)[0]
                    lines.append(line)
                path.write_text('\n'.join(lines)+'\n')
                with self.assertRaises(ValueError):read_lammps_data(path).pair_coefficients(style)
                self.assertEqual(tuple(row[-1] for row in read_lammps_data(path).pair_coefficients(style,3.)),(3.,)*len(p.coefficients))
            table=RadialMixture(((1,1,GaussianPair()),(1,2,GaussianBarrier()),(2,2,GaussianPair(-.4,.8))))
            self.assertEqual(table,potential_from_spec(json.loads(json.dumps(potential_spec(table)))))


@skipUnless(np is not None,'requires arrays extra')
class GaussianPairRuns(TestCase):
    def test_all_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p in (mixture('well',mode='force_shift'),mixture('barrier',mode='force_shift')):
                for geometry in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),
                        dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_imported_protocol_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for method,dictionary in product(('well','barrier'),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json';p=mixture(method);write_data(data,p)
                params=dict(lammps_coefficients='gauss' if method=='well' else 'gauss/cut',cutoff_mode='energy_shift')
                entries=dict(gaussian_mixture=params) if dictionary else [dict(params,style='gaussian_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials,(replace(p,cutoff_mode='energy_shift'),))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
