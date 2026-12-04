#!/usr/bin/env python3
"""Independent decoder, variance and full-precision decision controls."""

import copy
import gzip
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks.verify_copper_precision import (FIELDS,check_decision,population_variance,
        scalar_interval,source_rows,verify_coordinates,verify_estimators,verify_main_statistics,verify_statistics,native_final)


@unittest.skipUnless(np is not None,'requires arrays extra')
class Verification(unittest.TestCase):
    def test_publication_roundtrip_replays_original_float64_reductions(self):
        from benchmarks import copper_native_precision as study
        from benchmarks.copper_native_precision_analysis import summarize
        from benchmarks.copper_sampling_analysis import curvature_window
        from benchmarks.publish_copper_precision import restore_curvature_scalars
        p=json.loads(study.PROTOCOL.read_text()); times=np.arange(81)*.05; records=[]
        settings=dict(scalar_ps=.05,units=dict(GPa_per_eV_per_A3=1.,kb_eV_per_K=1.))
        for case in study.cases(p):
            phase=.137*case['replica']+.01*(case['engine']=='native')
            rows=dict(elapsed_ps=times,volume=np.full(len(times),2.),wxy=np.cos(2*np.pi*times/.8+phase),pyy=np.full(len(times),.03))
            observations=[dict(elapsed_ps=float(t),regular_eV=160.+.001*case['replica']+.03*t,
                nonlinear_density=.063,remaining_regular=160.+.001*case['replica']+.03*t-.063,
                energy_curvature_eV={'0.0001':160.002+.001*case['replica']+.03*t},
                virial_curvature_eV={'0.0001':160.002+.001*case['replica']+.03*t},cutoff_shell_eV={'0.003':.002}) for t in range(4)]
            windows={name:{str(c):curvature_window(rows,observations,lo,hi,c,settings,600.) for c in (.05,.2,1.,2.)}
                for name,(lo,hi) in dict(primary=(0.,4.),early=(0.,2.),late=(2.,4.)).items()}
            records.append(dict(case=case,windows=windows))
        original=summarize(records); encoded=json.dumps(records,sort_keys=True)
        decoded=json.loads(encoded); restored=[restore_curvature_scalars(row) for row in decoded]
        self.assertEqual(json.dumps(restored,sort_keys=True),encoded)
        self.assertIsInstance(restored[0]['windows']['primary']['0.05']['nonlinear_density_GPa'],np.float64)
        self.assertIs(type(restored[0]['windows']['primary']['0.05']['normal_pressure_GPa']),float)
        self.assertEqual(summarize(restored),original)

    def test_native_checkpoint_geometry_and_analytic_free_particle_pressure(self):
        from matterweave import Cell
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        units=dict(kb_eV_per_K=1.,GPa_per_eV_per_A3=1.)
        settings=dict(dt_ps=.002,configuration_ps=.002,nvt=dict(duration_ps=.004),units=units)
        for cell in (Cell((8.,9.,10.)),Cell((8.,9.,10.),(.4,.2,-.1))):
            frames=list(periodic_md([[1.,1.,1.],[3.,3.,3.]],[[.1,.2,.3],[-.1,-.2,-.3]],
                cell,masses=[2.,2.],potentials=(),dt=.002,steps=2,pressure=True))
            with TemporaryDirectory() as temporary:
                folder=Path(temporary);save_checkpoint(folder/'checkpoint.npz',frames[-1])
                restored=next(iter(restart(folder/'checkpoint.npz',steps=0,pressure=True)))
                self.assertEqual(restored.settings.cell is None,cell.tilts==(0.,0.,0.))
                np.savez_compressed(folder/'configurations.npz',positions=[f.positions for f in frames],steps=[0,1,2])
                # Two masses of 2 with velocities +/- (.1,.2,.3):
                # K=.28, P=4*v*v^T/V, and the potential virial vanishes.
                last=dict(step=2.,elapsed_ps=.004,potential=0.,kinetic=.28,temperature=.56/3,volume=720.,
                    pxx=.04/720,pyy=.16/720,pzz=.36/720,pxy=.08/720,pxz=.12/720,pyz=.24/720,wxy=0.,wyy=0.)
                result=native_final(folder,dict(particles=2),settings,last)
                self.assertTrue(result['coordinates_exact']);self.assertEqual(result['step'],2)
                self.assertLess(result['maximum_field_difference'],1e-12)
                with self.assertRaises(ValueError): native_final(folder,dict(particles=2),settings,dict(last,pxx=last['pxx']+.0001))

    def test_companion_responses_paired_components_and_all_diagnostics(self):
        from benchmarks import copper_native_precision as study
        from benchmarks.copper_native_precision_analysis import summarize
        from benchmarks.research_followup import digest,write_json
        p=json.loads(study.PROTOCOL.read_text()); rng=np.random.default_rng(82711); records=[]
        with TemporaryDirectory() as temporary:
            folder=Path(temporary); entries={}
            for case in study.cases(p):
                windows={}
                for window in ('primary','early','late'):
                    values=rng.normal(0,.005,4)+[.01,80.,.001,-20.]
                    windows[window]={}
                    for cadence in (.05,.2,1.,2.):
                        fluct=float(values[3]+cadence*.01); total=float(sum(values[:3])+fluct)
                        windows[window][str(cadence)]=dict(nonlinear_density_GPa=float(values[0]),
                            remaining_regular_GPa=float(values[1]),fluctuation_GPa=fluct,
                            analytic=dict(boundary_GPa=float(values[2]),total_GPa=total),
                            energy=dict(total_GPa=total+.0001),virial=dict(total_GPa=total-.0001))
                row=dict(case=case,windows=windows); records.append(row)
                ident=case['engine']+'/'+case['name']; path=folder/(ident+'.json.gz'); path.parent.mkdir(exist_ok=True)
                path.write_bytes(gzip.compress(json.dumps(row).encode('ascii'),mtime=0))
                entries[ident]=dict(path=path.relative_to(folder).as_posix(),sha256=digest(path))
            report=dict(cases=entries,**summarize(records)); write_json(folder/'analysis.json',report)
            checked=verify_statistics(folder,'native')
            self.assertEqual(checked['intervals_checked'],27)
            report['paired_components']['values']['R']['mean']+=.01
            write_json(folder/'analysis.json',report)
            with self.assertRaises(ValueError): verify_statistics(folder,'native')

    def test_all_registered_paths_sizes_samplers_and_diagnostics(self):
        from benchmarks import copper_precision as study
        from benchmarks.copper_precision_analysis import summarize
        import json
        p=json.loads(study.PROTOCOL.read_text()); records={}; rng=np.random.default_rng(39256)
        for case in study.branches(p):
            windows={}; scalar={}
            for window in ('primary','early','late'):
                components=rng.normal(size=4)+[.03,100.,.02,-20.]
                windows[window]={}
                for cadence in (.05,.2,1.,2.):
                    fluct=float(components[3]+cadence*.01)
                    total=float(sum(components[:3])+fluct)
                    windows[window][str(cadence)]=dict(nonlinear_density_GPa=float(components[0]),
                        remaining_regular_GPa=float(components[1]),fluctuation_GPa=fluct,
                        analytic=dict(boundary_GPa=float(components[2]),total_GPa=total),
                        energy=dict(total_GPa=total+.003),virial=dict(total_GPa=total-.002))
                scalar[window]=dict(means=dict(pxy=-case['gamma']*(80.+rng.normal()),pyy=float(rng.normal())))
            records[case['name']]=dict(case=case,windows=windows,scalar=scalar)
        report=summarize(list(records.values()),p)
        errors=verify_main_statistics(report,records)
        self.assertEqual(len(errors),1264); self.assertLess(max(errors),1e-9)
        # An incorrect size result or finite-stress result must fail, even if
        # the original microscopic paths and all raw scalar values are intact.
        for item in (report['contrasts'][0]['microscopic']['contrasts']['interaction']['total'],
                report['paths'][0]['second_piola']['contrasts']['total']['total']):
            item['estimate']['mean']+=.01
            with self.assertRaises(ValueError): verify_main_statistics(report,records)
            item['estimate']['mean']-=.01

    def test_source_compute_names_override_column_positions(self):
        labels=['Step','PotEng','KinEng','Volume','c_completed_pressure[6]','c_completed_temp',
            'c_completed_pressure[1]','c_completed_pressure[2]','c_completed_pressure[3]',
            'c_completed_pressure[4]','c_completed_pressure[5]','c_potential[2]','c_potential[4]']
        values=[50,-4,3,2,6,600,1,2,3,4,5,7,5]
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'screen.txt.gz'
            with gzip.open(path,'wt') as stream:
                stream.write(' '.join(labels)+'\n'+' '.join(map(str,values))+'\nLoop time of 1\n')
            row,=source_rows(path,.002,dict(lammps_bar_per_eV_per_A3=100.,GPa_per_eV_per_A3=10.))
            self.assertEqual(row['elapsed_ps'],.1); self.assertEqual(row['temperature'],600)
            self.assertAlmostEqual(row['pxy'],.4); self.assertAlmostEqual(row['wxy'],.1)
            self.assertAlmostEqual(row['wyy'],.14)
            values[5]=float('nan')
            with gzip.open(path,'wt') as stream: stream.write(' '.join(labels)+'\n'+' '.join(map(str,values))+'\n')
            with self.assertRaises(ValueError): list(source_rows(path,.002,dict(lammps_bar_per_eV_per_A3=100.,GPa_per_eV_per_A3=10.)))

    def test_independent_temperature_groups_are_not_paired_by_replica_index(self):
        a=list(range(16)); b=list(reversed(a)); result=scalar_interval(a,b)
        self.assertEqual(result['mean'],15.)
        half=2.131449545559323*math.sqrt(2*statistics.variance(a)/16)
        self.assertAlmostEqual(result['upper']-15.,half)
        self.assertGreater(half,0.)
        self.assertAlmostEqual(population_variance([1.,3.]),1.)
        with self.assertRaises(ValueError): scalar_interval(range(8))

    def test_touching_zero_is_not_resolved_and_zero_containment_is_not_agreement(self):
        d=dict(estimate=dict(mean=.05,lower=0.,upper=.1,halfwidth=.05),margin_GPa=.2,
            comparison='within_margin',interaction='practically_small',meets_precision_goal=True)
        check_decision(d)
        wrong=dict(d,interaction='resolved_nonzero')
        with self.assertRaises(ValueError): check_decision(wrong)
        d=dict(estimate=dict(mean=.01,lower=-.22,upper=.24,halfwidth=.23),margin_GPa=.2,
            comparison='inconclusive',interaction='unresolved',meets_precision_goal=False)
        check_decision(d)
        with self.assertRaises(ValueError): check_decision(dict(d,comparison='within_margin'))

    def test_independent_window_estimator_on_exact_sinusoidal_variance(self):
        settings=dict(scalar_ps=.05,units=dict(GPa_per_eV_per_A3=1.,kb_eV_per_K=1.))
        rows=[]
        for i in range(81):
            row=dict.fromkeys(FIELDS,0.); row.update(step=i,elapsed_ps=i*.05,potential=-1.,kinetic=3.,
                temperature=600.,volume=2.,wxy=math.cos(2*math.pi*i/80)); rows.append(row)
        observations=[dict(elapsed_ps=float(i),regular_eV=2.,nonlinear_density=.2,remaining_regular=1.8,
            cutoff_shell_eV={'0.003':.1},energy_curvature_eV={'0.0001':2.},virial_curvature_eV={'0.0001':2.}) for i in range(4)]
        fluct=-.5/(2*600)
        value=dict(fluctuation_GPa=fluct,normal_pressure_GPa=0.,regular_GPa=1.,
            nonlinear_density_GPa=.1,remaining_regular_GPa=.9,configurations=4,virial_samples=80)
        for route,a in (('energy',1.),('virial',1.),('analytic',1.05)):
            value[route]=dict(affine_GPa=a,total_GPa=a+fluct,green_GPa=a+fluct)
        means={k:rows[0][k] for k in FIELDS[2:]}; means['wxy']=0.
        record=dict(case=dict(target=600,particles=2),observations=observations,scalar=dict(primary=dict(means=means,kinetic_variance_ratio=0.)),
            windows=dict(primary={'0.05':value}))
        result=verify_estimators(rows,record,settings,dict(primary=[0.,4.]))
        self.assertLess(result['maximum_estimator_difference'],1e-12)
        wrong=copy.deepcopy(record); wrong['windows']['primary']['0.05']['analytic']['total_GPa']+=.01
        with self.assertRaises(ValueError): verify_estimators(rows,wrong,settings,dict(primary=[0.,4.]))

    def test_coordinate_decoder_checks_complete_physical_grid(self):
        with TemporaryDirectory() as temporary:
            folder=Path(temporary); positions=np.asarray([[[i*.1,0,0],[1+i*.1,0,0]] for i in range(3)])
            np.savez_compressed(folder/'configurations.npz',positions=positions,steps=[0,500,1000],
                elapsed_ps=[0.,1.,2.],lengths=[5.,5.,5.])
            with gzip.open(folder/'coordinates.dump.gz','wt') as stream:
                for step,x in zip((0,500,1000),positions):
                    stream.write(f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\nITEM: ATOMS id type xu yu zu\n')
                    for i,row in enumerate(x,1): stream.write(f'{i} 1 '+' '.join(map(str,row))+'\n')
            case=dict(ensemble='NVT',gamma=0.,particles=2)
            settings=dict(dt_ps=.002,configuration_ps=1.,nvt=dict(duration_ps=2.))
            self.assertEqual(verify_coordinates(folder,case,settings)['frames'],3)
            settings['nvt']['duration_ps']=3.
            with self.assertRaises(ValueError): verify_coordinates(folder,case,settings)


if __name__=='__main__': unittest.main()
