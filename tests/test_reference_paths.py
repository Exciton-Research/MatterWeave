from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

HAS_BENCHMARKS = (Path(__file__).resolve().parents[1]/'benchmarks/reference_paths.py').is_file()
if HAS_BENCHMARKS:
    from benchmarks.reference_paths import lammps_source


@skipUnless(HAS_BENCHMARKS, 'requires benchmark sources outside the runtime wheel')
class ReferencePaths(TestCase):
    def test_prefers_workspace_reference_to_enclosing_checkout(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'LAMMPS_SOURCE': ''}):
            enclosing = Path(directory).resolve()
            workspace = enclosing/'matterweave-micro-repo'
            source = workspace/'lammps'
            for checkout in (source, enclosing):
                (checkout/'src').mkdir(parents=True)
                (checkout/'src/lammps.cpp').touch()
                (checkout/'potentials').mkdir()
            engine = workspace/'modules/matterweave'
            engine.mkdir(parents=True)
            self.assertEqual(lammps_source(engine), source)
            with patch.dict('os.environ', {'LAMMPS_SOURCE': str(enclosing)}):
                self.assertEqual(lammps_source(engine), enclosing)

    def test_finds_enclosing_reference_checkout_after_relocation(self):
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'LAMMPS_SOURCE': ''}):
            source = Path(directory).resolve()
            (source/'src').mkdir()
            (source/'src/lammps.cpp').touch()
            (source/'potentials').mkdir()
            engine = source/'matterweave-micro-repo/modules/matterweave'
            engine.mkdir(parents=True)
            self.assertEqual(lammps_source(engine), source)

    def test_explicit_reference_takes_precedence(self):
        with TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            with patch.dict('os.environ', {'LAMMPS_SOURCE': str(source)}):
                self.assertEqual(lammps_source(source/'elsewhere/matterweave'), source)
