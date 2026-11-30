"""MM3 unit scaling, independent quartic derivatives, imports and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import MM3Bonds,Cell,State,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_bonded_tables import write_data as table_data,model as table_model

try:
    import numpy as np
except ImportError:
    np=None


def model(angstrom=1.):return MM3Bonds(((0,1,1),),((1,.4,1.2),),angstrom)


def decimal_radial(p,r):
    with localcontext() as ctx:
        ctx.prec=100;k,ref=map(Decimal,p.coefficients[0][1:]);d=Decimal(r)-ref;a=Decimal(2.55);length=Decimal(p.angstrom);b=Decimal(7)/12*a*a
        # Independent expansion into dimensional polynomial coefficients.
        k2=k;k3=-k*a/length;k4=k*b/length**2
        return float(k2*d*d+k3*d**3+k4*d**4),float(-2*k2*d-3*k3*d*d-4*k4*d**3)


def write_data(path,p,s=None):
    table_data(path,table_model(False),s);text=path.read_text();start=text.index('Bond Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Bond Coeffs # mm3\n\n'+' '.join(format(v,'.17g') for v in p.coefficients[0])+text[end:];path.write_text(text)


class MM3BondTests(TestCase):
    def test_independent_polynomial_signed_parameters_and_length_units(self):
        for angstrom,k,reference in product((1.,1e-10,1.88972612,1e-150,1e150),(-.4,0.,.4),(-1.2,0.,1.2)):
            p=MM3Bonds(((0,1,1),),((1,k/(angstrom*angstrom),reference*angstrom),),angstrom)
            for radius in (0.,.2,1.1,1.2,1.7,2.6):
                r=radius*angstrom;actual=p._terms[0].radial(r);expected=decimal_radial(p,r)
                self.assertAlmostEqual(actual[0],expected[0],delta=3e-14*max(1.,abs(expected[0])))
                self.assertAlmostEqual(actual[1]*angstrom,expected[1]*angstrom,delta=5e-14*max(1.,abs(expected[1]*angstrom)))
        p=model()
        for r in (nextafter(1.2,0.),1.2,nextafter(1.2,2.)):
            for a,b in zip(p._terms[0].radial(r),decimal_radial(p,r)):
                if b:self.assertAlmostEqual(a/b,1.,delta=4e-16)
                else:self.assertEqual(a,0.)

    def test_cartesian_gradients_all_nine_cell_changes_and_winding(self):
        s=system();p=model(.7);a=evaluate(s,(p,),virial=True);h=1e-6
        for i,axis in product(range(3),range(3)):
            values=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-10)
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=3e-10)
        x=list(s.positions);x[0]=tuple(a+b for a,b in zip(x[0],s.cell.cartesian((1,-2,1))));b=evaluate(replace(s,positions=x),(p,),virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=1e-15)

    def test_imports_serde_validation_and_defined_overlap_limits(self):
        p=model(.7);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';write_data(path,p)
            self.assertEqual(read_lammps_data(path).typed_coefficients('Bonds','mm3'),p.coefficients)
        for params in (dict(angstrom=0.),dict(angstrom=True),dict(angstrom=float('nan')),dict(coefficients=((1,.4),)),dict(coefficients=((1,.4,1.2),(1,.5,1.3))),dict(bonds=((0,0,1),))):
            with self.assertRaises((ValueError,TypeError)):replace(p,**params)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(s,(p,))
        for coefficients in (((1,0.,1.2),),((1,.4,0.),)):
            a=evaluate(s,(replace(p,coefficients=coefficients),));self.assertEqual(a.energy,0.);self.assertEqual(a.forces,((0.,)*3,)*2)
        ids=State((7,23),(1.,)*2,((0.,0.,0.),(1.1,0.,0.)),((0.,)*3,)*2)
        self.assertAlmostEqual(evaluate(ids,(replace(p,bonds=((7,23,1),)),)).energy,p._terms[0].radial(1.1)[0])


@skipUnless(np is not None,'requires arrays extra')
class MM3BondRuns(TestCase):
    def test_units_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for angstrom in (.7,1.):
                p=model(angstrom)
                for geometry,controls in product(({},dict(radii=(.2,)*3),dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_protocol_forms_imports_auto_exclusions_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary,imported in product((False,True),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';p=model(.7);write_data(data,p);source=root/'run.json';params=dict(topology='system',angstrom=.7)
                params.update(dict(lammps_coefficients='mm3') if imported else dict(coefficients=p.coefficients))
                entries=dict(mm3_bonds=params,soft=dict(amplitude=.1,cutoff=3.)) if dictionary else [dict(params,style='mm3_bonds'),dict(style='soft',amplitude=.1,cutoff=3.)]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,special_bonds=dict(lj=[0.,1.,1.]),dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[1].special_bonds.bonds,((0,1),));data.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
