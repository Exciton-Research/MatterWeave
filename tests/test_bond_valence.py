"""Bond-valence site energies, noncentral forces and periodic cell work."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,product
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BondValence,BondValenceVector,State,Cell,PeriodicImages,ImageSpecialBonds,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system as mofff_system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


def system():return replace(mofff_system(),types=(1,2,1,2),charges=(0.,)*4)


def model(vector=False,**kwargs):
    return (BondValenceVector if vector else BondValence)(((1,1,.9,3.,.3,.5,3.5),(1,2,1.,2.5,0.,0.,3.2),(2,2,.8,4.,.4,.7,3.)),cutoff=3.5,**kwargs)


def oracle(p,s):
    with localcontext() as ctx:
        ctx.prec=100;n=len(s.ids);sums=[[Decimal(0) for _ in range(3 if p._vector else 1)] for _ in s.ids]
        for i,j in combinations(range(n),2):
            r0,alpha,penalty,target,cutoff=map(Decimal,p._parameters[s.types[i],s.types[j]]);delta=tuple(map(Decimal,s.displacement(i,j)));r=sum(d*d for d in delta).sqrt()
            if r>=cutoff or (not p._vector and not alpha) or (not r0 and alpha):continue
            valence=(r0/r)**alpha if alpha else Decimal(1)
            if p._vector:
                for axis,d in enumerate(delta):sums[i][axis]+=valence*d/r;sums[j][axis]-=valence*d/r
            else:sums[i][0]+=valence;sums[j][0]+=valence
        energies=[]
        for row,t in zip(sums,s.types):
            _,_,penalty,target,_=map(Decimal,p._parameters[t,t]);residual=sum(v*v for v in row)-target*target if p._vector else row[0]-target;energies.append(penalty*residual*residual)
        return float(sum(energies)),tuple(tuple(map(float,row)) if p._vector else float(row[0]) for row in sums),tuple(map(float,energies))


def dimer_oracle(vector,r0,alpha,penalty,target,r,cutoff):
    with localcontext() as ctx:
        ctx.prec=110;r0,alpha,penalty,target,r,cutoff=map(Decimal,(r0,alpha,penalty,target,r,cutoff))
        v=(r0/r)**alpha if r<cutoff and r0 and alpha else (Decimal(1) if vector and not alpha and r<cutoff else Decimal(0))
        residual=v*v-target*target if vector else v-target
        energy=2*penalty*residual*residual
        force=(8*penalty*alpha*v*v*residual/r if vector else 4*penalty*alpha*v*residual/r) if r<cutoff else Decimal(0)
        return float(energy),float(force)


def write_data(path,p,s=None):
    mofff_data(path,system() if s is None else s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);style='bondval/vec' if p._vector else 'bondval';text=text[:start]+'PairIJ Coeffs # '+style+'\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in p.coefficients)+text[end:];path.write_text(text)


def affine(test,p,s,a):
    indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5};h=1e-4
    for first,second in product(range(3),repeat=2):
        energies=[]
        for factor in (-2,-1,1,2):
            transform=lambda row:tuple(v+factor*h*row[first] if axis==second else v for axis,v in enumerate(row))
            cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
            energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
        derivative=(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
        test.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-derivative,delta=2e-9)


class BondValencePhysics(TestCase):
    def test_independent_dimer_forces_and_cutoff_baselines(self):
        for vector,r0,alpha,target,r in product((False,True),(0.,.9),(0.,2.,3.5),(.0,.5),(.5,.9,1.5,3.5,4.)):
            cls=BondValenceVector if vector else BondValence;p=cls(((1,1,r0,alpha,.3,target),),cutoff=3.5);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3));a=evaluate(s,(p,));energy,force=dimer_oracle(vector,r0,alpha,.3,target,r,3.5)
            self.assertAlmostEqual(a.energy,energy,delta=2e-12*max(1.,abs(energy)));self.assertAlmostEqual(a.forces[1][0],force,delta=2e-12*max(1.,abs(force)))

    def test_independent_scalar_and_vector_site_energies(self):
        s=system()
        for vector in (False,True):
            p=model(vector);energy,descriptors,atomic=oracle(p,s);a=evaluate(s,(p,));self.assertAlmostEqual(a.energy,energy,delta=3e-15)
            for x,y in zip(p.atomic_energies(s),atomic):self.assertAlmostEqual(x,y,delta=3e-15)
            first=sum(p.valences(s),()) if vector else p.valences(s);second=sum(descriptors,()) if vector else descriptors
            for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=8e-16)
            self.assertAlmostEqual(fsum(p.atomic_energies(s)),a.energy,delta=2e-16)

    def test_every_cartesian_force_and_nine_affine_cell_derivatives(self):
        s=system();h=2e-6
        for vector in (False,True):
            p=model(vector);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=8e-9)
            affine(self,p,s,a)
            for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in a.forces),0.,delta=3e-15)

    def test_zero_exponents_inactive_pairs_and_baseline_energy(self):
        s=State((0,1,2),(1.,)*3,((.2,.3,.4),(1.3,.4,.2),(.5,1.4,.6)),((0.,)*3,)*3,Cell((8.,)*3))
        scalar=BondValence(((1,1,0.,0.,.3,.5),));vector=BondValenceVector(scalar.coefficients)
        a=evaluate(s,(scalar,));self.assertAlmostEqual(a.energy,3*.3*.5**2,delta=2e-17);self.assertEqual(a.forces,((0.,)*3,)*3)
        a=evaluate(s,(vector,),virial=True);self.assertGreater(max(abs(v) for row in a.forces for v in row),.1);self.assertAlmostEqual(a.energy,oracle(vector,s)[0],delta=3e-15)
        h=2e-6;x=[list(row) for row in s.positions];x[0][1]+=h;y=[list(row) for row in s.positions];y[0][1]-=h
        self.assertAlmostEqual(a.forces[0][1],-(evaluate(replace(s,positions=x),(vector,)).energy-evaluate(replace(s,positions=y),(vector,)).energy)/(2*h),delta=2e-9)
        overlap=replace(s,positions=((0.,)*3,)*3);self.assertEqual(evaluate(overlap,(scalar,)).energy,a.energy*0+3*.3*.5**2)
        with self.assertRaises(ValueError):evaluate(overlap,(vector,))
        inactive=BondValenceVector(((1,1,0.,4.,.3,.5),));self.assertAlmostEqual(evaluate(overlap,(inactive,)).energy,3*.3*.5**4,delta=2e-17)

    def test_primitive_images_permutations_and_conservative_validation(self):
        for vector in (False,True):
            cls=BondValenceVector if vector else BondValence;p=cls(((1,1,.5,3.,.2,.3),),cutoff=2.2);s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3,(.2,.1,.15)));image=PeriodicImages(p);a=evaluate(s,(image,),virial=True)
            self.assertEqual(a,evaluate(s,(replace(p,images=True),),virial=True));self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,image,s,a)
            if vector:self.assertAlmostEqual(a.energy,.2*.3**4,delta=2e-18);self.assertEqual(a.virial,(0.,)*6)
            s=system();p=model(vector);order=(3,1,0,2);other=replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order));self.assertAlmostEqual(evaluate(s,(p,)).energy,evaluate(other,(p,)).energy,delta=2e-15)
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
            with self.assertRaises(ValueError):replace(p,power=3.)
            with self.assertRaises(ValueError):cls(((1,1,1.,2.,.3,.5),(2,2,1.,2.,.3,.5)))
            with self.assertRaises(ValueError):PeriodicImages(p,image_special_bonds=ImageSpecialBonds(()))

    def test_source_coefficients_and_deleted_file_run_inputs(self):
        from matterweave.runfile import read_run
        for vector,dictionary in product((False,True),repeat=2):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model(vector);style='bondval/vec' if vector else 'bondval';key='bond_valence_vector' if vector else 'bond_valence';path=root/'system.data';write_data(path,p);coeff=read_lammps_data(path).pair_coefficients(style);self.assertEqual(coeff,p.coefficients)
                params=dict(lammps_coefficients=style,cutoff=3.5);entries={key:params} if dictionary else [dict(params,style=key)];source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file='system.data'),potentials=entries,dt=.0001,steps=3)));run=read_run(source);source.unlink();path.unlink();self.assertEqual(run.potentials,(p,));self.assertAlmostEqual(evaluate(run.state,run.potentials).energy,evaluate(system(),(p,)).energy,delta=2e-15)


@skipUnless(np is not None,'requires arrays extra')
class BondValenceRuns(TestCase):
    def test_staged_imported_coefficients_survive_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for vector in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model(vector);data=root/'system.data';write_data(data,p);source=root/'run.json';key='bond_valence_vector' if vector else 'bond_valence';style='bondval/vec' if vector else 'bondval';source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials={key:dict(lammps_coefficients=style,cutoff=3.5)},dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);source.unlink();data.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

    def test_arrays_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for vector,geometry,controls in product((False,True),({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                p=model(vector);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)
