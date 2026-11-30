"""Custom radial pairs, typed imports, shifts, image sums and continuation."""

from dataclasses import replace
from itertools import combinations,product
import json
from math import cos,exp,log,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ExpressionPair,RadialMixture,SpecialBonds,PeriodicImages,ImageSpecialBonds,Cell,State,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_mie import system

try:
    import numpy as np
except ImportError:
    np=None


def model(mode='none'):
    return RadialMixture(((1,1,ExpressionPair('.4*(exp(-3*(r-1.1))-2*exp(-1.5*(r-1.1)))',2.7,cutoff_mode=mode)),
        (1,2,ExpressionPair('.3*exp(-.8*r)/r',3.2,cutoff_mode=mode)),
        (2,2,ExpressionPair('.2*(1+cos(1.0471975511965976*r))',3.,cutoff_mode=mode))))


def write_data(path,p,s=None,*,compact=False):
    s=system() if s is None else s;coefficients=[]
    for a,b,child in p.pairs:
        expression=child.expression+''.join('; '+name+'='+format(v,'.17g') for name,v in child.parameters)
        if compact:expression=''.join(expression.split())
        coefficients.append(f'{a} {b} '+json.dumps(expression)+' '+str(child.cutoff))
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Pair expression import\n\n4 atoms\n2 atom types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'
        'PairIJ Coeffs # lepton\n\n'+'\n'.join(coefficients)+'\n\nAtoms # full\n\n'+atoms+
        '\n\nVelocities\n\n'+velocities+'\n')


class PairExpressionPhysics(TestCase):
    def test_independent_analytic_shifted_energy_force_and_rc_parameter(self):
        for mode,r in product(('none','energy_shift','force_shift'),(.4,1.,2.4)):
            p=ExpressionPair('k*r^2+.2*sin(r)',2.5,parameters=(('k',.4),),cutoff_mode=mode)
            s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            energy=.4*r*r+.2*sin(r);force=-.8*r-.2*cos(r)
            if mode!='none':energy-=.4*2.5**2+.2*sin(2.5)
            if mode=='force_shift':
                edge=-.8*2.5-.2*cos(2.5);energy+=(r-2.5)*edge;force-=edge
            actual=evaluate(s,(p,),virial=True)
            self.assertAlmostEqual(actual.energy,energy,delta=1e-15);self.assertAlmostEqual(actual.forces[0][0],force,delta=8e-16)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        p=ExpressionPair('(rc-r)^2',2.5)
        self.assertEqual(p.radial(1.),(2.25,3.))

    def test_cartesian_all_affine_work_molecular_weights_and_pair_sum(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        for mode in ('none','energy_shift','force_shift'):
            p=replace(model(mode),special_bonds=special);actual=evaluate(s,(p,),virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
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
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=4e-10)

    def test_primitive_self_images_and_explicit_image_exclusions(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));p=ExpressionPair('.4*exp(-r)',2.8)
        actual=evaluate(s,(PeriodicImages(p),),virial=True)
        self.assertAlmostEqual(actual.energy,1.2*exp(-2),delta=3e-17)
        self.assertEqual(actual.forces,((0.,)*3,))
        for v in actual.virial[:3]:self.assertAlmostEqual(v,.8*exp(-2),delta=2e-17)
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,0.,0.)))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,.8*exp(-2),delta=2e-17)

    def test_expression_domain_is_sampled_only_where_needed_and_overlap_limits(self):
        s=State((0,1),(1.,)*2,((1.,0.,0.),(0.,)*3),((0.,)*3,)*2)
        p=ExpressionPair('log(rc-r)',2.5)
        actual=evaluate(s,(p,));self.assertAlmostEqual(actual.energy,log(1.5),delta=1e-16)
        self.assertAlmostEqual(actual.forces[0][0],1/1.5,delta=1e-16)
        with self.assertRaises(ValueError):evaluate(s,(replace(p,cutoff_mode='energy_shift'),))
        finite_edge=ExpressionPair('sqrt(rc-r)',2.5,cutoff_mode='energy_shift')
        for potential in (finite_edge,RadialMixture(((1,1,finite_edge),))):
            result=evaluate(s,(potential,));self.assertAlmostEqual(result.energy,sqrt(1.5),delta=1e-16)
            self.assertAlmostEqual(result.forces[0][0],.5/sqrt(1.5),delta=1e-16)
        with self.assertRaises(ValueError):evaluate(s,(replace(finite_edge,cutoff_mode='force_shift'),))
        origin=replace(s,positions=((0.,)*3,)*2)
        self.assertEqual(evaluate(origin,(ExpressionPair('r^2'),)).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(origin,(ExpressionPair('r'),))
        for text in ('open(1)','r.__class__','r; x=x','[r]'):
            with self.assertRaises(ValueError):ExpressionPair(text)

    def test_source_pairij_import_quoted_spaces_fallbacks_and_missing_pairs(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';p=model('energy_shift');write_data(path,p)
            parsed=read_lammps_data(path).radial_pairs('lepton',cutoff_mode='energy_shift')
            self.assertEqual(RadialMixture(parsed),p)
            incomplete=RadialMixture(((1,1,ExpressionPair('r^2')),))
            with self.assertRaises(ValueError):evaluate(system(),(incomplete,))
            raw=path.read_text()
            path.write_text('\n'.join(line.rsplit(' ',1)[0] if line.startswith(('1 1 "','1 2 "','2 2 "')) else line
                for line in raw.splitlines())+'\n')
            with self.assertRaises(ValueError):read_lammps_data(path).radial_pairs('lepton')
            rows=read_lammps_data(path).radial_pairs('lepton',cutoff=3.)
            self.assertEqual(tuple(r[2]['cutoff'] for r in rows),(3.,3.,3.))


@skipUnless(np is not None,'requires arrays extra')
class PairExpressionRuns(TestCase):
    def test_all_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p in (ExpressionPair('.4*exp(-r)',3.2,cutoff_mode='force_shift'),model('force_shift')):
                for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_import_and_protocol_restart_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';source=root/'run.json';write_data(data,model())
                params=dict(lammps_coefficients='lepton',cutoff_mode='energy_shift')
                entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
