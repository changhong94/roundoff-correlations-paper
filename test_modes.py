"""Exercise device file matching without claiming an accelerator run."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from device_run import commands, compare_device, references
from run import compare, ROOT


class TestDrivers(unittest.TestCase):
    def test_devices(self):
        for backend, count in [('cuda',117), ('npu',28)]:
            subprocess.run(['bash','-n','-c',commands(backend)],check=True)
            refs=references(ROOT,backend)
            self.assertEqual(len(refs),count)
            with TemporaryDirectory() as tmp:
                folder=Path(tmp)/'records'
                folder.mkdir()
                for file in refs:
                    (folder/file.name).symlink_to(file)
                compare_device(ROOT,folder,backend)
                (folder/refs[0].name).unlink()
                with self.assertRaises(ValueError):
                    compare_device(ROOT,folder,backend)

    def test_csv(self):
        with TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/p for p in ('a.csv','b.csv'))
            a.write_text('seed,x,ms\n1,3,1\n')
            b.write_text('seed,x,ms\n1,3,2\n')
            self.assertIn('numeric',compare(a,b))
            for x in ['1,4,2','1,nan,1','1,3']:
                b.write_text('seed,x,ms\n'+x+'\n')
                with self.assertRaises(ValueError):
                    compare(a,b)


if __name__ == '__main__':
    unittest.main()
