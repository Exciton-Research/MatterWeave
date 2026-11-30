"""Source vector blocks, ragged pooling, full float precision and bounded input."""

from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from matterweave import MBARSample,MBARWriter,iter_mbar,read_mbar,write_mbar,multistate_free_energy


class MBARFiles(TestCase):
    def test_roundtrip_steps_full_precision_and_unequal_counts(self):
        samples=tuple(MBARSample(step,(1e200+step*1e185,-0.,1e-300*step)) for step in (0,1,2,3,4,5))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'scores.dat';write_mbar(path,samples);self.assertEqual(tuple(iter_mbar(path)),samples);data=read_mbar(path,2,require_all_states=True);self.assertEqual(data.sample_counts,(3,2,1));self.assertEqual(data.sampling_states,(0,0,0,1,1,2));self.assertEqual(data.reduced_potentials,tuple(tuple(sample.reduced_potentials[i] for sample in samples) for i in range(3)))
            before=path.read_bytes()
            with self.assertRaises(FileExistsError):write_mbar(path,samples)
            self.assertEqual(path.read_bytes(),before)

    def test_source_comments_row_permutations_and_unsampled_targets(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.dat';path.write_text('# Source vector\n\n1 3\n3 30\n1 10\n# retained comment\n2 20\n');sample=tuple(iter_mbar(path))[0];self.assertEqual(sample,MBARSample(1,(10.,20.,30.)));data=read_mbar(path,2);self.assertEqual(data.sample_counts,(1,0,0))
            with self.assertRaises(ValueError):read_mbar(path,2,require_all_states=True)
            with self.assertRaises(ValueError):read_mbar(path,0)
            with self.assertRaises(ValueError):read_mbar(path,2,require_all_states=1)

    def test_complete_finite_partition_pipeline_preserves_all_samples(self):
        weights=((1,2,1),(2,1,3),(3,3,1));samples=[];counts=tuple(sum(row) for row in weights)
        for state,row in enumerate(weights):
            offset=0
            for x,count in enumerate(row):
                for _ in range(count):
                    offset+=1;samples.append(MBARSample(state*100+offset,tuple(-log(model[x]) for model in weights)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'partition.dat';write_mbar(path,samples);data=read_mbar(path,100,require_all_states=True);self.assertEqual(data.sample_counts,counts);self.assertEqual(len(data.samples),sum(counts));result=multistate_free_energy(data.reduced_potentials,data.sample_counts)
            for actual,count in zip(result.reduced_free_energies,counts):self.assertAlmostEqual(actual,-log(count/counts[0]),delta=3e-10)

    def test_malformed_blocks_finite_values_and_monotonic_steps(self):
        invalid=('# Time-averaged data for fix scores mode vector ave running version 20261113\n','# Time-averaged data for fix scores mode scalar ave one version 20261113\n','1 2\n1 0\n','1 2\n1 0\n1 1\n','1 2\n0 0\n2 1\n','1 2\n1 nan\n2 1\n','1 2\n1 inf\n2 1\n','1 2\n1 0 1\n2 1\n','1 2\n1 0\n2 1\n1 2\n1 0\n2 1\n','1 2\n1 0\n2 1\n2 3\n1 0\n2 1\n3 2\n','-1 2\n1 0\n2 1\n','1 x\n','1 2 3\n')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.dat'
            for text in invalid:
                path.write_text(text)
                with self.assertRaises(ValueError):tuple(iter_mbar(path))
            path.write_text('# empty\n');self.assertEqual(tuple(iter_mbar(path)),())
            with self.assertRaises(ValueError):read_mbar(path,1)
            path.write_bytes(b'# nonascii \xff\n')
            with self.assertRaises(ValueError):tuple(iter_mbar(path))
            path.write_text('7 2\n1 0\n2 1\n')
            with self.assertRaises(ValueError):read_mbar(path,2)

    def test_reader_and_writer_resource_bounds(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'scores.dat';write_mbar(path,(MBARSample(1,(0.,1.)),MBARSample(2,(1.,2.))))
            for options in (dict(max_states=1),dict(max_samples=1),dict(max_values=3),dict(max_bytes=1),dict(max_line_bytes=2),dict(max_samples=0)):
                with self.assertRaises(ValueError):tuple(iter_mbar(path,**options))
            for i,options in enumerate((dict(max_states=1),dict(max_samples=1),dict(max_values=3),dict(max_bytes=100))):
                with self.assertRaises(ValueError):write_mbar(Path(tmp)/str(i),(MBARSample(1,(0.,1.)),MBARSample(2,(1.,2.))),**options)
            with MBARWriter(Path(tmp)/'writer') as writer:
                writer.write(MBARSample(1,(0.,1.)))
                with self.assertRaises(ValueError):writer.write(MBARSample(1,(0.,1.)))
                with self.assertRaises(ValueError):writer.write(MBARSample(2,(0.,1.,2.)))
                with self.assertRaises(ValueError):writer.write((2,(0.,1.)))

    def test_sample_validation_and_64_bit_steps(self):
        for step,values in ((-1,(0.,1.)),(True,(0.,1.)),(2**63,(0.,1.)),(1.,(0.,1.)),(1,(0.,)),(1,(0.,float('inf'))),(1,(0.,True))):
            with self.assertRaises(ValueError):MBARSample(step,values)
        self.assertEqual(MBARSample(2**63-1,(0.,1.)).step,2**63-1)
