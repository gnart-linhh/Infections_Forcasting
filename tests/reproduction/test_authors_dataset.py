"""Missing released curves cannot silently become a new Python simulation."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from experiments.data.authors_synthetic import enforce_cli,require_authors_release,ARCHIVE_ENV
from experiments.robust.pipeline import run

ROOT=Path(__file__).resolve().parents[2]


class AuthorsDatasetTests(unittest.TestCase):
    def test_default_refuses_before_any_reference_load(self):
        with patch.dict(os.environ,{ARCHIVE_ENV:'0'}),patch('experiments.robust.pipeline.load_reference',side_effect=AssertionError('Reference reused')):
            with self.assertRaisesRegex(FileNotFoundError,'sim_ts'):run({},'all')

    def test_custom_archive_requires_explicit_opt_in(self):
        with patch.dict(os.environ,{ARCHIVE_ENV:'0'}),patch.object(sys,'argv',['fixture','--archive-custom-data']):
            enforce_cli();self.assertEqual(os.environ[ARCHIVE_ENV],'1')
            self.assertNotIn('--archive-custom-data',sys.argv)
            require_authors_release()

    def test_cli_defaults_fail_before_creating_output(self):
        env=os.environ.copy();env.pop(ARCHIVE_ENV,None)
        for script in ['experiments/run.py','experiments/run_pipeline.py','experiments/reproduction/run_full.py','experiments/reproduction/experiment_0.py','experiments/synthetic/generate_python.py']:
            p=subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,env=env,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0,script)
            self.assertIn('No original-data experiment was started',p.stderr,script)

    def test_help_does_not_start_a_dataset(self):
        with patch.dict(os.environ,{ARCHIVE_ENV:'0'}),patch.object(sys,'argv',['fixture','--help']):enforce_cli()


if __name__=='__main__':unittest.main()
