"""Cyclic table oracles, conservative work, unit conversion and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,fsum,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import TabulatedDihedrals,read_dihedral_table,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.dihedral_tables import _CyclicCurve,PERIOD
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_spherical_dihedrals import angular_state,write_data as spherical_data,models as spherical_models

try:
    import numpy as np
except ImportError:
    np=None


def model(interpolation='spline',supplied=False,resolution=11):
    x=(-pi,-2.2,-1.,0.,1.,2.2);e=tuple(.4*(1-cos(q))+.1*(1-cos(2*q)) for q in x)
    f=tuple(-.4*sin(q)-.2*sin(2*q) if q!=-pi else 0. for q in x) if supplied else ()
    return TabulatedDihedrals(((0,1,2,3,1),),((1,x,e,f),),interpolation,resolution)


def decimal_cyclic(x,y,interpolation='spline'):
    """Independent dense 75-digit periodic spline solve and scalar derivative."""
    with localcontext() as context:
        context.prec=75;period=Decimal(PERIOD);x=list(map(Decimal,x));y=list(map(Decimal,y));n=len(x)
        h=[b-a for a,b in zip(x,x[1:])]+[x[0]+period-x[-1]];matrix=[[Decimal(0)]*(n+1) for _ in x]
        for i in range(n):
            matrix[i][i]=2*(h[i-1]+h[i]);matrix[i][(i-1)%n]=h[i-1];matrix[i][(i+1)%n]=h[i]
            matrix[i][-1]=6*((y[(i+1)%n]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
        for i in range(n):
            pivot=matrix[i][i];matrix[i]=[v/pivot for v in matrix[i]]
            for j in range(n):
                if j==i:continue
                scale=matrix[j][i];matrix[j]=[a-scale*b for a,b in zip(matrix[j],matrix[i])]
        second=[row[-1] if interpolation=='spline' else Decimal(0) for row in matrix]
        def sample(q):
            with localcontext() as local:
                local.prec=75;q=Decimal(q)%period
                if q<0:q+=period
                if q<x[0]:q+=period
                i=min(n-1,max(0,sum(v<=q for v in x)-1));j=(i+1)%n;d=h[i];t=q-x[i];b=t/d;a=1-b
                value=a*y[i]+b*y[j]+((a**3-a)*second[i]+(b**3-b)*second[j])*d*d/6
                slope=(y[j]-y[i])/d+((1-3*a*a)*second[i]+(3*b*b-1)*second[j])*d/6
                return float(value),float(slope)
        return sample


def independent_curves(p):
    _,x,e,f=p.coefficients[0];order=sorted(range(len(x)),key=lambda i:x[i]%PERIOD)
    xx=tuple(x[i]%PERIOD for i in order);ee=tuple(e[i] for i in order);ff=tuple(f[i] for i in order) if f else ()
    initial=decimal_cyclic(xx,ee,p.interpolation);n=p.resolution or len(x);grid=tuple(i*(PERIOD/n) for i in range(n))
    energies=tuple(initial(q)[0] for q in grid);raw=decimal_cyclic(grid,energies,p.interpolation)
    if not f and p.interpolation=='spline':return lambda q:(raw(q)[0],-raw(q)[1],raw(q)[0],0.)
    if f:
        initial_force=decimal_cyclic(xx,ff,p.interpolation);forces=tuple(initial_force(q)[0] for q in grid)
    else:forces=tuple(-(energies[(i+1)%n]-energies[i-1])/(2*(PERIOD/n)) for i in range(n))
    force=decimal_cyclic(grid,forces,p.interpolation);extended=(*grid,PERIOD)
    def area(a,b):return (b-a)*(force(a)[0]+4*force((a+b)/2)[0]+force(b)[0])/6
    areas=tuple(area(a,b) for a,b in zip(extended,extended[1:]));mean=fsum(areas)/PERIOD
    def sample(q):
        q=q%PERIOD;i=min(n-1,max(0,sum(v<=q for v in grid)-1))
        energy=fsum((energies[0],-fsum(areas[:i]),-area(grid[i],q),mean*q))
        return energy,force(q)[0]-mean,raw(q)[0],mean
    return sample


def write_table(path,p,keyword='TORSION',degrees=True):
    _,x,e,f=p.coefficients[0];factor=180/pi if degrees else 1.
    lines=['# Periodic dihedral table',keyword,'N '+str(len(x))+' '+('DEGREES' if degrees else 'RADIANS')+('' if f else ' NOF'),'']
    for i,(q,energy) in enumerate(zip(x,e),1):
        line=f'{i} {q*factor:.17g} {energy:.17g}'
        if f:line+=' '+format(f[i-1]/factor,'.17g')
        lines.append(line)
    Path(path).write_text('\n'.join(lines)+'\n')


def write_data(path,p,s=None,table='torsion.table'):
    template=spherical_models()[0]
    template=replace(template,dihedrals=p.dihedrals,coefficients=tuple((row[0],template.coefficients[0][1]) for row in p.coefficients))
    spherical_data(path,template,s or angular_state());text=path.read_text();start=text.index('Dihedral Coeffs');end=text.index('\n\nAtoms',start)
    rows='\n'.join(str(row[0])+' '+table+' TORSION' for row in p.coefficients)
    path.write_text(text[:start]+'Dihedral Coeffs # table\n\n'+rows+text[end:])


class DihedralTableTests(TestCase):
    def test_independent_cyclic_linear_and_spline_solutions(self):
        for n in (3,5,11):
            x=tuple(i*(PERIOD/n) for i in range(n));y=tuple(.4*cos(q)+.1*sin(2*q) for q in x)
            for interpolation in ('linear','spline'):
                actual=_CyclicCurve(x,y,interpolation);oracle=decimal_cyclic(x,y,interpolation)
                for q in (-9.,-.2,0.,.7,1.3,4.2,PERIOD,13.):
                    for a,b in zip(actual.sample(q),oracle(q)):self.assertAlmostEqual(a,b,delta=1e-15)

    def test_independent_resampling_force_integrals_and_periodicity(self):
        for interpolation,supplied,resolution in product(('linear','spline'),(False,True),(5,11)):
            p=model(interpolation,supplied,resolution);curve=p._terms[0].curve;oracle=independent_curves(p)
            for q in (-7.,-.1,0.,.3,.9,2.1,4.8,6.2,PERIOD,9.):
                energy,force,raw,mean=oracle(q);actual=curve.sample(q)
                self.assertAlmostEqual(actual[0],energy,delta=2e-15);self.assertAlmostEqual(actual[1],force,delta=2e-15)
                self.assertAlmostEqual(curve.source_energy(q),raw,delta=2e-15)
                for a,b in zip(curve.sample(q),curve.sample(q+PERIOD)):self.assertAlmostEqual(a,b,delta=3e-15)
            if not supplied and interpolation=='spline':self.assertEqual(curve.mean_force,0.)

    def test_nonzero_cyclic_work_requires_explicit_projection(self):
        p=model('spline',True);label,x,e,f=p.coefficients[0];row=(label,x,e,tuple(v+.2 for v in f))
        with self.assertRaises(ValueError):replace(p,coefficients=(row,))
        projected=replace(p,coefficients=(row,),project_mean=True);curve=projected._terms[0].curve
        self.assertAlmostEqual(curve.mean_force,.2,delta=2e-16)
        original=p._terms[0].curve
        for q in (.1,.7,2.4,6.2):
            for a,b in zip(curve.sample(q),original.sample(q)):self.assertAlmostEqual(a,b,delta=5e-16)
        constant=replace(p,coefficients=((1,x,e,(1.,)*len(x)),),project_mean=True)
        s=replace(angular_state(),positions=((2.,)*3,)*5)
        self.assertEqual(evaluate(s,(constant,)).forces,((0.,)*3,)*5)
        self.assertAlmostEqual(evaluate(s,(constant,)).energy,constant._terms[0].curve.anchor,delta=1e-16)

    def test_cartesian_all_affine_derivatives_and_angular_work(self):
        s=angular_state();h=1e-6
        for interpolation,supplied in product(('linear','spline'),(False,True)):
            p=model(interpolation,supplied);a=evaluate(s,(p,),virial=True)
            expected=p._terms[0].curve.sample(.9)[1]
            direction=(0.,-1.2*sin(1.4)*sin(.9),1.2*sin(1.4)*cos(.9))
            self.assertAlmostEqual(sum(x*y for x,y in zip(a.forces[3],direction)),expected,delta=5e-16)
            for i,axis in product(range(5),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-10)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=4e-10)

    def test_files_units_nof_sections_and_quoted_source_paths(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'torsion table';data=root/'molecule.data'
            for supplied,degrees in product((False,True),(False,True)):
                p=model(supplied=supplied);write_table(path,p,degrees=degrees);text=path.read_text()
                path.write_text(text.replace('TORSION','OTHER')+'\n'+text)
                arrays=read_dihedral_table(path,'TORSION')
                for a,b in zip(arrays,p.coefficients[0][1:]):
                    for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=5e-16)
                write_data(data,p,table='"torsion table"')
                self.assertEqual(read_lammps_data(data).typed_coefficients('Dihedrals','table'),((1,'torsion table','TORSION'),))
                loaded=TabulatedDihedrals.from_file(path,sections=((1,'TORSION'),(2,'OTHER')),dihedrals=p.dihedrals,resolution=11)
                self.assertEqual(len(loaded.coefficients),2)
                self.assertAlmostEqual(evaluate(angular_state(),(loaded,)).energy,evaluate(angular_state(),(p,)).energy,delta=3e-16)
            text=text.replace('N 6 DEGREES','N 6 DEGREES CHECKU ignored-u.dat CHECKF ignored-f.dat');path.write_text(text)
            read_dihedral_table(path,'TORSION');self.assertFalse((root/'ignored-u.dat').exists())
            for malformed in (text.replace('N 6','N 2'),text.replace('N 6','N 9'),text.replace('N 6','UNKNOWN 6'),text.replace('N 6','N 6 N 6')):
                path.write_text(malformed)
                with self.assertRaises(ValueError):read_dihedral_table(path,'TORSION')

    def test_serde_domains_constants_and_winding(self):
        p=model();self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for changes in (dict(resolution=2),dict(interpolation='bad'),dict(project_mean=1),dict(coefficients=((1,(0.,pi,PERIOD),(0.,1.,0.)),)),
                dict(coefficients=((1,(0.,0.,1.),(0.,1.,2.)),))):
            with self.assertRaises(ValueError):replace(p,**changes)
        with self.assertRaises(ValueError):evaluate(angular_state(theta1=0.),(p,))
        s=angular_state();x=list(s.positions);x[0]=(x[0][0]+s.cell.lengths[0],*x[0][1:])
        self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,evaluate(s,(p,)).energy,delta=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class DihedralTableRuns(TestCase):
    def test_baths_finite_particles_and_exact_continuations(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for interpolation,supplied in product(('linear','spline'),(False,True)):
                p=model(interpolation,supplied);s=replace(angular_state(),cell=Cell(angular_state().cell.lengths))
                for geometry,controls in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_files_both_protocol_forms_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary,imported in product((False,True),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,table,source=root/'molecule.data',root/'torsion.table',root/'run.json';p=model(supplied=True)
                write_data(data,p);write_table(table,p)
                params=dict(topology='system',resolution=11,interpolation='spline')
                params.update(dict(lammps_coefficients='table') if imported else dict(files=[[1,table.name,'TORSION']]))
                entries=dict(tabulated_dihedrals=params) if dictionary else [dict(params,style='tabulated_dihedrals')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertIn(table.resolve(),run.source_paths);data.unlink();table.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
