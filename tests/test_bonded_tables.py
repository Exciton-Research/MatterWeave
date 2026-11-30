"""Bond/angle table interpolation, independent integrals and embedded inputs."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import TabulatedBonds,TabulatedAngles,read_bonded_table,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_angle_extensions import system
from tests.test_gaussian_angles import write_data as gaussian_data,model as gaussian_model

try:
    import numpy as np
except ImportError:
    np=None


def polynomial(q):
    d=q-.8
    return .2+.4*d*d+.03*d**4,-.8*d-.12*d**3,-.8-.36*d*d


def model(angle=True,interpolation='spline',resolution=9):
    knots=(0.,.3,1.2,2.,pi) if angle else (.2,.4,1.2,2.5,3.)
    values=[polynomial(q) for q in knots];row=(1,knots,tuple(v[0] for v in values),tuple(v[1] for v in values),
        (values[0][2],values[-1][2]),.8)
    return (TabulatedAngles if angle else TabulatedBonds)(((0,1,2,1),) if angle else ((0,1,1),),(row,),interpolation,resolution)


def write_table(path,p,keyword='POLY'):
    angle=isinstance(p,TabulatedAngles);_,x,e,f,fp,eq=p.coefficients[0];factor=180/pi if angle else 1.
    lines=['# Nonuniform force table',keyword,'N '+str(len(x))+' FP '+format(fp[0]/factor**2,'.17g')+' '+
        format(fp[1]/factor**2,'.17g')+' EQ '+format(eq*factor,'.17g'),'']
    lines += [f'{i} {q*factor:.17g} {u:.17g} {force/factor:.17g}' for i,(q,u,force) in enumerate(zip(x,e,f),1)]
    Path(path).write_text('\n'.join(lines)+'\n')


def write_data(path,p,s=None,table='forces.table'):
    s=s or system();gaussian_data(path,gaussian_model(),s)
    text=Path(path).read_text()
    if isinstance(p,TabulatedAngles):
        start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
        text=text[:start]+'Angle Coeffs # table\n\n1 '+table+' POLY'+text[end:]
    else:
        text=text.replace('1 angles','1 bonds').replace('1 angle types','1 bond types')
        start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
        text=text[:start]+'Bond Coeffs # table\n\n1 '+table+' POLY'+text[end:]
        start=text.index('\nAngles');text=text[:start]+'\nBonds\n\n1 1 1 2\n'
    for axis,length in zip('xyz',s.cell.lengths):
        text=text.replace(f'0 10 {axis}lo {axis}hi',f'0 {length:.17g} {axis}lo {axis}hi')
    if any(s.cell.tilts):text=text.replace('\n\nMasses','\n'+' '.join(map(str,s.cell.tilts))+' xy xz yz\n\nMasses')
    Path(path).write_text(text)


def decimal_curve(x,y,derivatives):
    """Independent dense clamped-spline solve in 70-digit decimal arithmetic."""
    with localcontext() as context:
        context.prec=70;x=list(map(Decimal,x));y=list(map(Decimal,y));n=len(x)
        matrix=[[Decimal(0)]*(n+1) for _ in x];h=[b-a for a,b in zip(x,x[1:])]
        matrix[0][0]=2*h[0];matrix[0][1]=h[0];matrix[0][-1]=6*((y[1]-y[0])/h[0]-Decimal(derivatives[0]))
        matrix[-1][-3]=h[-1];matrix[-1][-2]=2*h[-1];matrix[-1][-1]=6*(Decimal(derivatives[1])-(y[-1]-y[-2])/h[-1])
        for i in range(1,n-1):
            matrix[i][i-1]=h[i-1];matrix[i][i]=2*(h[i-1]+h[i]);matrix[i][i+1]=h[i]
            matrix[i][-1]=6*((y[i+1]-y[i])/h[i]-(y[i]-y[i-1])/h[i-1])
        for i in range(n):
            pivot=matrix[i][i];matrix[i]=[v/pivot for v in matrix[i]]
            for j in range(n):
                if j==i:continue
                factor=matrix[j][i];matrix[j]=[a-factor*b for a,b in zip(matrix[j],matrix[i])]
        seconds=[row[-1] for row in matrix]
        def sample(q):
            with localcontext() as local:
                local.prec=70;q=Decimal(q);i=min(n-2,max(0,sum(t<=q for t in x)-1));d=h[i]
                a=(x[i+1]-q)/d;b=(q-x[i])/d
                return a*y[i]+b*y[i+1]+((a**3-a)*seconds[i]+(b**3-b)*seconds[i+1])*d*d/6
        return sample


class BondedTableTests(TestCase):
    def test_cubic_forces_integrate_to_quartic_on_nonuniform_resampled_knots(self):
        for angle,resolution in product((False,True),(2,5,9,17)):
            p=model(angle,resolution=resolution);curve=p._terms[0].curve
            lo,hi=p.coefficients[0][1][0],p.coefficients[0][1][-1]
            for i in range(19):
                q=lo+(hi-lo)*i/18
                for actual,expected in zip(curve.sample(q),polynomial(q)):
                    self.assertAlmostEqual(actual,expected,delta=2e-14)
        p=model(False,resolution=17);row=p.coefficients[0]
        independent=decimal_curve(row[1],row[3],row[4])
        for q in (.2,.33,1.1,2.7,3.):self.assertAlmostEqual(p._terms[0].curve.sample(q)[1],float(independent(q)),delta=2e-15)

    def test_linear_force_conservative_integral_and_independent_source_energy(self):
        for angle in (False,True):
            p=model(angle,'linear',7);curve=p._terms[0].curve;x=curve.knots
            initial=decimal_curve(p.coefficients[0][1],p.coefficients[0][2],tuple(-f for f in (p.coefficients[0][3][0],p.coefficients[0][3][-1])))
            area=0.
            for i,(a,b) in enumerate(zip(x,x[1:])):
                q=a+.37*(b-a);f0,f1=polynomial(a)[1],polynomial(b)[1];d=q-a
                expected=p.coefficients[0][2][0]-area-f0*d-(f1-f0)*d*d/(2*(b-a))
                energy,force,_=curve.sample(q)
                self.assertAlmostEqual(energy,expected,delta=2e-15)
                self.assertAlmostEqual(force,f0+.37*(f1-f0),delta=3e-15)
                raw=float(initial(a))*.63+float(initial(b))*.37
                self.assertAlmostEqual(curve.source_energy(q),raw,delta=2e-15)
                area+=(f0+f1)*(b-a)/2
            self.assertGreater(abs(curve.source_energy(.93)-curve.sample(.93)[0]),1e-4)

    def test_cartesian_and_all_affine_derivatives(self):
        h=2e-6
        for angle,interpolation in product((False,True),('linear','spline')):
            p=model(angle,interpolation);s=system(1.1);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(3),range(3)):
                energies=[]
                for sign in (-1,1):
                    positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=positions),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    positions=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,cell=cell,positions=positions),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-9)

    def test_file_units_sections_and_defaults(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'forces.table'
            for angle in (False,True):
                p=model(angle);write_table(path,p);text=path.read_text();path.write_text(text.replace('POLY','OTHER')+'\n'+text)
                values=read_bonded_table(path,'POLY',angle=angle)
                for a,b in zip(values,p.coefficients[0][1:]):
                    if isinstance(a,tuple):
                        for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-14)
                    else:self.assertAlmostEqual(a,b,delta=2e-15)
                with self.assertRaises(ValueError):read_bonded_table(path,'MISSING',angle=angle)
                line=text.splitlines()[2];path.write_text(text.replace(line,'N 5'))
                values=read_bonded_table(path,'POLY',angle=angle)
                self.assertAlmostEqual(values[3][0],(values[2][1]-values[2][0])/(values[0][1]-values[0][0]),delta=1e-15)
                self.assertEqual(values[4],pi if angle else values[0][min(range(5),key=values[1].__getitem__)])

    def test_domains_collinearity_overlap_winding_and_serde(self):
        p=model(False);curve=p._terms[0].curve
        for q in (.199999999,3.000000001,float('nan')):
            with self.assertRaises(ValueError):curve.sample(q)
        angle=TabulatedAngles(((0,1,2,1),),((1,(0.,pi/2,pi),(0.,pi*pi/4,pi*pi),(0.,-pi,-2*pi)),))
        s=replace(system(0.),positions=((3.,2.,2.),(2.,2.,2.),(4.,2.,2.)))
        self.assertEqual(evaluate(s,(angle,)).energy,0.)
        with self.assertRaises(ValueError):evaluate(replace(s,positions=((3.,2.,2.),(2.,2.,2.),(1.,2.,2.))),(angle,))
        zero=TabulatedBonds(((0,1,1),),((1,(0.,1.,2.),(0.,1.,4.),(0.,-2.,-4.)),))
        self.assertEqual(evaluate(replace(s,positions=((2.,2.,2.),)*3),(zero,)).forces,((0.,)*3,)*3)
        bad=replace(zero,coefficients=((1,(0.,1.),(0.,0.),(1.,1.)),))
        with self.assertRaises(ValueError):evaluate(replace(s,positions=((2.,2.,2.),)*3),(bad,))
        for p in (model(False),model(True)):
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            state=system(1.1);wound=replace(state,positions=tuple((r[0]+10 if i==0 else r[0],r[1],r[2]) for i,r in enumerate(state.positions)))
            self.assertAlmostEqual(evaluate(state,(p,)).energy,evaluate(wound,(p,)).energy,delta=2e-15)
        for kwargs in (dict(resolution=1),dict(interpolation='bad'),dict(coefficients=((1,(0.,0.),(0.,0.),(0.,0.)),))):
            with self.assertRaises(ValueError):replace(model(),**kwargs)

    def test_stationary_upper_endpoint_and_multiple_sections(self):
        tiny=1e-8;state=system(tiny);result=evaluate(state,(model(),))
        self.assertAlmostEqual(1.2*(-result.forces[2][0]*sin(tiny)+result.forces[2][1]*cos(tiny)),polynomial(tiny)[1],delta=5e-15)
        p=TabulatedAngles(((0,1,2,1),),((1,(0.,.3,1.2,2.,pi),(0.,.1,.2,.3,.4),(0.,.2,.5,.7,0.)),),resolution=11)
        self.assertEqual(p._terms[0].curve.sample(pi)[1],0.)
        self.assertEqual(p._terms[0].curve.source_energy(pi),.4)
        s=replace(system(),positions=((3.,2.,2.),(2.,2.,2.),(1.,2.,2.)))
        self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*3)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tables';write_table(path,p);text=path.read_text();path.write_text(text+'\n'+text.replace('POLY','OTHER'))
            loaded=TabulatedAngles.from_file(path,sections=((1,'POLY'),(2,'OTHER')),angles=p.angles,resolution=11)
            self.assertEqual(len(loaded.coefficients),2)
            self.assertAlmostEqual(evaluate(s,(loaded,)).energy,evaluate(s,(p,)).energy,delta=2e-15)
            for malformed in (text.replace('N 5','N 1'),text.replace('N 5','N 7'),text.replace('N 5','UNKNOWN 5'),
                    text.replace('1 0 ', '2 0 '),text.replace('POLY\n','POLY\nN 5\n'),text.replace('N 5','N 5 N 5')):
                path.write_text(malformed)
                with self.assertRaises(ValueError):read_bonded_table(path,'POLY',angle=True)

    def test_typed_id_validation_and_automatic_molecular_exclusions(self):
        from matterweave.native import validate_topology
        from matterweave.runfile import _parse
        p=model(False);p=replace(p,bonds=((0,1,19),),coefficients=((19,*p.coefficients[0][1:]),))
        validate_topology(p,3)
        with self.assertRaises(ValueError):validate_topology(replace(p,bonds=((0,3,19),)),3)
        s=system();run=_parse(json.loads(json.dumps(dict(version=1,positions=s.positions,box=s.cell.lengths,
            potentials=[potential_spec(p),dict(style='lennard_jones',epsilon=.1,sigma=1.,cutoff=3.)],
            special_bonds=dict(lj=[0.,0.,0.])))))
        self.assertEqual(run.potentials[1].special_bonds.bonds,((0,1),))


@skipUnless(np is not None,'requires arrays extra')
class BondedTableRuns(TestCase):
    def test_baths_finite_particles_and_exact_continuations(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for angle in (False,True):
                p=model(angle);s=system()
                for geometry,control in product(({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                        dt=.0001,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imports_protocol_forms_multiple_tables_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for angle,dictionary,import_coefficients in product((False,True),(False,True),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,table,source=root/'molecule.data',root/'forces.table',root/'run.json';p=model(angle)
                write_table(table,p);write_data(data,p);style='tabulated_angles' if angle else 'tabulated_bonds'
                params=dict(topology='system',interpolation='spline',resolution=9)
                params.update(dict(lammps_coefficients='table') if import_coefficients else dict(files=[[1,table.name,'POLY']]))
                entries={style:params} if dictionary else [dict(params,style=style)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertIn(table.resolve(),run.source_paths);self.assertIn(data.resolve(),run.source_paths)
                data.unlink();table.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
