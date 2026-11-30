"""SNAP invariants, analytic density limits, complete forces and embedded files."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,fsum,hypot,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SNAP,Cell,State,evaluate,PeriodicImages,ImageSpecialBonds,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from matterweave.snap_math import indices
from tests.test_bond_valence import affine
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def model(chemical=False,quadratic=False,twojmax=2,**kwargs):
    n=len(indices(twojmax))*(8 if chemical else 1);width=1+n+(n*(n+1)//2 if quadratic else 0);coefficients=tuple((name,tuple([intercept]+[.004*sin(i+1+offset) for i in range(n)]+[.00002*cos(i+.3+offset) for i in range(width-n-1)])) for name,intercept,offset in (('A',.01,0),('B',-.02,.7)))
    return SNAP((('A',1.5,1.),('B',1.4,.7)),coefficients,twojmax=twojmax,chemflag=int(chemical),quadraticflag=int(quadratic),**kwargs)


def symmetric_representation(p):
    if not p.chemflag:return p
    keys=[tuple(sorted(zip(triple,channels))) for channels in product(range(p._channels),repeat=3) for triple in p._triples];groups={key:tuple(i for i,other in enumerate(keys) if other==key) for key in keys};result=[]
    for name,row in p.coefficients:
        linear={key:fsum(row[1+i] for i in group)/len(group) for key,group in groups.items()};values=[row[0]]+[linear[key] for key in keys]
        if p.quadraticflag:
            matrix=[[0.]*p._count for _ in keys];offset=p._count+1
            for first in range(p._count):
                for second in range(first,p._count):matrix[first][second]=matrix[second][first]=row[offset];offset+=1
            blocks={}
            for first in range(p._count):
                for second in range(first,p._count):
                    pair=tuple(sorted((keys[first],keys[second])))
                    if pair not in blocks:blocks[pair]=fsum(matrix[i][j] for i in groups[pair[0]] for j in groups[pair[1]])/(len(groups[pair[0]])*len(groups[pair[1]]))
                    values.append(blocks[pair])
        result.append((name,tuple(values)))
    return replace(p,coefficients=tuple(result))


def write_model(coefficient_file,parameter_file,p):
    coeff=dict(p.coefficients);width=len(next(iter(coeff.values())));lines=[f'{len(p.elements)} {width}']
    for name,radius,weight in p.elements:lines+=[' '.join(map(str,(name,radius,weight)))]+list(map(str,coeff[name]))
    coefficient_file.write_text('\n'.join(lines)+'\n');fields=('rcutfac','twojmax','rfac0','rmin0','switchflag','bzeroflag','quadraticflag','chemflag','bnormflag','wselfallflag','switchinnerflag');lines=[name+' '+str(getattr(p,name)) for name in fields]
    if p.switchinnerflag:
        inner={name:(s,d) for name,s,d in p.inner_parameters};lines+=['sinner '+' '.join(str(inner[name][0]) for name in p._active),'dinner '+' '.join(str(inner[name][1]) for name in p._active)]
    parameter_file.write_text('\n'.join(lines)+'\n')


def uniform_oracle(p,s):
    """100-digit rho products at rfac0=0 and no distance switches."""
    with localcontext() as ctx:
        ctx.prec=100;rows=[];energy=[]
        for i,kind in enumerate(s.types):
            label=p._labels[kind]
            if label is None:rows.append((0.,)*p._count);energy.append(0.);continue
            center=p._active.index(label) if p.chemflag else 0;rho=[Decimal(int(p.wselfallflag or channel==center)) for channel in range(p._channels)]
            for j,other_kind in enumerate(s.types):
                other=p._labels[other_kind]
                if i==j or other is None:continue
                if hypot(*s.displacement(i,j))<p.rcutfac*(p._metadata[label][0]+p._metadata[other][0]):rho[p._active.index(other) if p.chemflag else 0]+=Decimal(p._metadata[other][1])
            values=[]
            for a,b,c in product(range(p._channels),repeat=3):
                baseline=Decimal(int(all(p.wselfallflag or channel==center for channel in (a,b,c)))) if p.bzeroflag else Decimal(0)
                for j1,j2,j in p._triples:values.append((rho[a]*rho[b]*rho[c]-baseline)*(1 if p.bnormflag else j+1))
            coefficients=tuple(map(Decimal,p._coefficients[label]));e=coefficients[0]+sum(a*b for a,b in zip(coefficients[1:],values));offset=p._count+1
            if p.quadraticflag:
                for first in range(p._count):
                    e+=coefficients[offset]*values[first]**2/2;offset+=1
                    for second in range(first+1,p._count):e+=coefficients[offset]*values[first]*values[second];offset+=1
            rows.append(tuple(map(float,values)));energy.append(float(e))
        return tuple(rows),tuple(energy)


class SNAPPhysics(TestCase):
    def test_exact_uniform_density_chemical_quadratic_self_and_normalization(self):
        s=system()
        for chemical,quadratic,zero,normalize,self_all in product((False,True),repeat=5):
            p=model(chemical,quadratic,rfac0=0.,switchflag=0,bzeroflag=int(zero),bnormflag=int(normalize),wselfallflag=int(self_all));rows,energies=uniform_oracle(p,s);actual=p.bispectrum(s)
            for first,second in zip(actual,rows):
                for a,b in zip(first,second):self.assertAlmostEqual(a,b,delta=8e-14)
            for a,b in zip(p.atomic_energies(s),energies):self.assertAlmostEqual(a,b,delta=8e-15)
            self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*4)

    def test_cartesian_and_all_nine_cell_derivatives(self):
        s=system();h=1e-6
        for chemical,quadratic in product((False,True),repeat=2):
            p=model(chemical,quadratic,switchinnerflag=1,inner_parameters=(('A',.8,.4),('B',.9,.35)));a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h;energies.append(sum(p.atomic_energies(replace(s,positions=positions))))
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-9)
            affine(self,p,s,a)

    def test_rotation_aliases_null_types_and_extreme_unit_covariance(self):
        s=replace(system(),cell=None);p=model(True,True);a=evaluate(s,(p,),virial=True);angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);b=evaluate(replace(s,positions=tuple(rotate(row) for row in s.positions)),(p,))
        self.assertAlmostEqual(a.energy,b.energy,delta=8e-16)
        for first,second in zip(a.forces,b.forces):
            for x,y in zip(rotate(first),second):self.assertAlmostEqual(x,y,delta=3e-15)
        for scale in (1e-200,1e200):
            scaled=replace(p,elements=tuple((name,radius*scale,weight) for name,radius,weight in p.elements),coefficients=tuple((name,tuple(value*scale for value in row)) for name,row in p.coefficients));t=replace(s,positions=tuple(tuple(value*scale for value in row) for row in s.positions));actual=evaluate(t,(scaled,),virial=True)
            self.assertAlmostEqual(actual.energy/scale,a.energy,delta=2e-14)
            for first,second in zip(a.forces,actual.forces):
                for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=3e-14)
        q=replace(p,type_elements=((1,'A'),(2,'B'),(3,'A'),(4,'NULL')));t=replace(s,types=(1,2,3,4));actual=evaluate(t,(q,));self.assertEqual(actual.forces[3],(0.,)*3);self.assertEqual(q.atomic_energies(t)[3],0.);self.assertEqual(q.bispectrum(t)[3],(0.,)*q._count)

    def test_file_embedding_scalar_normalization_limits_and_inactive_geometry(self):
        for p in (model(),model(True,True),model(True,switchinnerflag=1,inner_parameters=(('A',.8,.4),('B',.9,.35)))):
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            with TemporaryDirectory() as tmp:
                coeff=Path(tmp)/'model.snapcoeff';params=Path(tmp)/'model.snapparam';write_model(coeff,params,p);self.assertEqual(SNAP.from_files(coeff,params),p)
                spec=dict(style='snap',file=coeff.name,parameter_file=params.name);loaded=potential_from_spec(spec,base_directory=tmp);coeff.unlink();params.unlink();self.assertEqual(evaluate(system(),(loaded,)),evaluate(system(),(p,)))
        p=model();constant=replace(p,coefficients=tuple((name,(.1,*(0.,)*(len(row)-1))) for name,row in p.coefficients),rmin0=.2);s=replace(system(),positions=((0.,)*3,)*4);self.assertAlmostEqual(evaluate(s,(constant,)).energy,.4,delta=1e-16)
        for kwargs in (dict(twojmax=-1),dict(rfac0=2.),dict(rmin0=4.),dict(max_terms=1),dict(max_sites=1)):
            with self.assertRaises(ValueError):evaluate(system(),(model(**kwargs),))
        with self.assertRaises(ValueError):PeriodicImages(p,image_special_bonds=ImageSpecialBonds(()))
        if np is not None:
            q=replace(p,rfac0=np.float32(.8),twojmax=np.int64(2));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(q)))),q)


class SNAPRepresentations(TestCase):
    def test_equivalent_chemical_coefficient_representations(self):
        s=system()
        for quadratic,normalize,self_all in product((False,True),repeat=3):
            p=model(True,quadratic,bnormflag=int(normalize),wselfallflag=int(self_all));q=symmetric_representation(p);a=evaluate(s,(p,),virial=True);b=evaluate(s,(q,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for x,y in zip(sum(a.forces,()),sum(b.forces,())):self.assertAlmostEqual(x,y,delta=2e-15)
            for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y,delta=3e-15)

    def test_complete_primitive_cell_stars_and_supercell_identity(self):
        p=model(True,twojmax=0);s=State((0,1),(1.,)*2,((.2,.3,.4),(1.,.9,.7)),((0.,)*3,)*2,Cell((2.73,)*3,(.2,-.1,.3)),types=(1,2));a=evaluate(s,(p,),virial=True);self.assertEqual(a,evaluate(s,(PeriodicImages(p),),virial=True))
        positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian(shift))) for shift in product(range(3),repeat=3) for row in s.positions);large=State(range(54),(1.,)*54,positions,((0.,)*3,)*54,Cell((8.19,)*3,(.6,-.3,.9)),types=(1,2)*27);b=evaluate(large,(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy/27,delta=3e-14)
        for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/27,delta=3e-14)
        for x,y in zip(sum(a.forces,()),sum(b.forces[:2],())):self.assertAlmostEqual(x,y,delta=3e-14)


@skipUnless(np is not None,'requires arrays extra')
class SNAPRuns(TestCase):
    def test_all_ensemble_shapes_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for p in (model(),model(True,True,bnormflag=1)):
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                    for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_file_backed_json_forms_stages_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_eim import write_data
        p=model(True,True,bnormflag=1)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);coefficient=root/'model.snapcoeff';parameter=root/'model.snapparam';data=root/'atoms.data';source=root/'run.json';write_model(coefficient,parameter,p);write_data(data,system());params=dict(file=coefficient.name,parameter_file=parameter.name);entry=dict(snap=params) if dictionary else [dict(params,style='snap')];source.write_text(json.dumps(dict(version=1,system=dict(file=data.name,atom_style='atomic'),potentials=entry,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source)
                for path in (coefficient,parameter,data,source):path.unlink()
                frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
