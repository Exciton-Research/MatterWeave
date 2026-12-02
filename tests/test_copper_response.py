"""Independent controls for the frozen Cu response experiment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks.copper_response import PROTOCOL, cases, shear_curvature, prior
    from benchmarks.copper_stress_conventions import shear_responses, fraction_shift
    from matterweave import Cell,EAM,State
    from benchmarks.copper_response_analysis import configurational_modulus,analyze,source_oracle


@skipUnless(np is not None,'requires arrays extra')
class CopperResponse(TestCase):
    def test_replay_requires_matching_strain_and_bath_stream(self):
        from benchmarks.copper_response_analysis import historical_prefix
        p=json.loads(PROTOCOL.read_text());plan=cases(p);old=prior.cases(json.loads(prior.PROTOCOL.read_text()))
        strain=next(c for c in plan if c['model']=='mishin' and c['phase']=='strain' and c['variant']=='long')
        previous=historical_prefix(strain,old)
        self.assertEqual(previous['bath_seed'],strain['bath_seed'])
        with self.assertRaisesRegex(ValueError,'bath stream'):
            historical_prefix(dict(strain,bath_seed=strain['bath_seed']+1),old)
        unstrained=next(c for c in plan if c['model']=='mishin' and c['phase']=='fluctuation')
        prestress=next(c for c in old if c['model']=='mishin' and c['ensemble']=='NVT' and c['amount']==0 and
            c['target']==c['reference_temperature']==600 and c['replica']==unstrained['replica'])
        self.assertEqual(prestress['root_name'],unstrained['root_name'])
        self.assertNotEqual(prestress['bath_seed'],unstrained['bath_seed'])
        self.assertIsNone(historical_prefix(unstrained,old))
        self.assertEqual(sum(historical_prefix(c,old) is not None for c in plan),80)

    def test_optional_scheduling_does_not_extend_the_frozen_plan(self):
        from benchmarks.copper_response_supplement import selection
        p=json.loads(PROTOCOL.read_text());original=cases(p);selected=selection(p)
        self.assertEqual(len(selected),8)
        self.assertTrue(all(c in original for c in selected))
        self.assertEqual(len({c['name'] for c in selected}),8)
        self.assertTrue(all(c['model']=='mishin' and c['variant']=='long' for c in selected))

    def test_publisher_rejects_partial_cohort_without_creating_destination(self):
        from benchmarks.publish_copper_response import publish
        with TemporaryDirectory() as temp:
            folder=Path(temp);dest=folder/'published'
            (folder/'collection.json').write_text(json.dumps(dict(planned=120,failed=0,cases=[])))
            with self.assertRaisesRegex(ValueError,'complete cohort'):publish(folder,dest)
            self.assertFalse(dest.exists())

    def test_incomplete_cohort_is_rejected_before_inference(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp);p=json.loads(PROTOCOL.read_text())
            (folder/'environment.json').write_text(json.dumps(dict(settings=p)))
            (folder/'collection.json').write_text(json.dumps(dict(planned=120,failed=0,cases=[])))
            with self.assertRaisesRegex(ValueError,'incomplete cohort'):analyze(folder,write=False)

    def test_oracle_rejects_missing_boundary_configurations(self):
        from benchmarks import copper_response_analysis as analysis
        case=next(c for c in cases(json.loads(PROTOCOL.read_text())) if c['phase']=='fluctuation')
        with TemporaryDirectory() as temp:
            folder=Path(temp);dest=folder/'raw'/case['name'];dest.mkdir(parents=True)
            np.savez(dest/'curvature-configurations.npz',positions=np.zeros((2,108,3)),lengths=[12.,12.,12.],steps=[0,80000])
            with patch.object(analysis.experiment,'cases',return_value=[case]):
                with self.assertRaisesRegex(ValueError,'boundary'):source_oracle(folder,Path('/unreached'))

    def test_gaussian_relaxation_and_ideal_gas_have_analytic_response(self):
        # U=k*(x-a*gamma)^2/2+G0*V*gamma^2/2. At gamma=0,
        # <x>=0 and <x^2>=kBT/k; two symmetric quadrature points
        # integrate the required first and second moments exactly.
        k,a,kbt,volume,g0=2.,3.,.4,5.,7.
        x=np.array([-1.,1.])*np.sqrt(kbt/k)
        r=configurational_modulus([k*a*a+g0*volume]*2,k*a*x,volume,kbt,conversion=1.)
        self.assertAlmostEqual(r['total'],g0)
        self.assertAlmostEqual(r['fluctuation'],-k*a*a/volume)
        shifted=configurational_modulus([k*a*a+g0*volume]*2,k*a*x+5.,volume,kbt,conversion=1.)
        self.assertAlmostEqual(shifted['total'],r['total'])
        self.assertAlmostEqual(shifted['centering_term'],25/(volume*kbt))
        self.assertEqual(configurational_modulus([0.,0.],[0.,0.],1.,1.)['total'],0.)
        for args in (([1.],[1.],1.,1.),([1.,2.],[1.,2.],0.,1.),([1.,2.],[1.,float('nan')],1.,1.)):
            with self.assertRaises(ValueError):configurational_modulus(*args)

    def test_design_keeps_parents_and_physical_windows(self):
        p=json.loads(PROTOCOL.read_text());plan=cases(p)
        self.assertEqual(len(plan),120)
        self.assertEqual(sum(c['phase']=='fluctuation' for c in plan),24)
        for condition in p['conditions']:
            selected=[c for c in plan if c['name'].startswith('cu-response-'+condition['name']+'-')]
            self.assertEqual(len({c['root_name'] for c in selected}),8)
            for replica in range(8):
                rows=[c for c in selected if c['replica']==replica]
                self.assertEqual(len({c['bath_seed'] for c in rows}),1)
                self.assertEqual(len({c['root_name'] for c in rows}),1)
        for profile in p['profiles']:
            for t in (p['duration_ps'],p['discard_ps'],p['born_observation_ps']):
                self.assertAlmostEqual(t/profile['dt_ps'],round(t/profile['dt_ps']))

    def test_piola_identity_matches_full_tensor_transformation(self):
        rng=np.random.default_rng(917)
        h=.005;stress=[];pressure=[]
        for gamma in (h,-h):
            a=rng.normal(size=(3,3));p=(a+a.T)/2
            f=np.eye(3);f[0,1]=gamma;inv=np.linalg.inv(f)
            stress.append((inv@(-p)@inv.T)[0,1]);pressure.append(dict(pxy=p[0,1],pyy=p[1,1]))
        result=shear_responses(*pressure,h)
        self.assertAlmostEqual(result['second_piola'],(stress[0]-stress[1])/(2*h))
        self.assertAlmostEqual(result['second_piola']-result['cauchy'],result['normal_pressure'])

    def test_common_stress_shift_leaves_fraction_shift_zero(self):
        a=np.arange(8)*.01
        c=[70+a,67+a,63+a,66+a];s=[x+2 for x in c]
        for path in ('original','reverse'):
            result=fraction_shift(c,s,path)
            self.assertAlmostEqual(result['mean'],0.)
            self.assertLess(result['standard_error'],1e-8)

    def test_energy_curvature_matches_analytic_many_body_potential(self):
        # F(rho)=rho^2, rho(r)=(3-r)^2, pair term=0. For two atoms,
        # U=2*(3-r)^4. Interior quadratic tables interpolate these exactly.
        radial=np.arange(31)*.1
        model=EAM(('X',),(tuple((np.arange(101)*.1)**2),),(tuple((3-radial)**2),),
                  ((0.,)*31,),.1,.1,3.,array_backend='numpy')
        state=State((0,1),(1.,1.),((0.,0.,0.),(1.3,.7,.2)),((0.,0.,0.),)*2,Cell((8.,)*3))
        positions=np.asarray(state.positions);delta=positions[0]-positions[1];r=np.linalg.norm(delta)
        first=delta[0]*delta[1]/r;second=delta[1]**2/r-(delta[0]*delta[1])**2/r**3
        exact=24*(3-r)**2*first**2-8*(3-r)**3*second
        value=shear_curvature(model,state.types,1e-4)(positions,state.cell)
        self.assertAlmostEqual(value['energy'],2*(3-r)**4,places=11)
        self.assertAlmostEqual(value['derivative'],-value['virial_xy'],delta=1e-6)
        self.assertAlmostEqual(value['curvature'],exact,delta=1e-5)
        with self.assertRaises(ValueError):shear_curvature(model,state.types,0.)
