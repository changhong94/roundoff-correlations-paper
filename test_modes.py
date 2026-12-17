"""Exercise device file matching without claiming an accelerator run."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from device_run import commands, compare_device, references
from run import compare, check_cpu, ROOT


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

    def test_rank16(self):
        for backend in ('cuda','npu'):
            with TemporaryDirectory() as tmp:
                folder=Path(tmp)/'records'
                folder.mkdir()
                refs=references(ROOT,backend,True)
                self.assertEqual(len(refs),3)
                for f in refs:
                    (folder/f.name).symlink_to(f)
                compare_device(ROOT,folder,backend,True)
                self.assertIn('16 42000',commands(backend,True))

    def test_cpu_windows(self):
        root=ROOT/'matrix'
        for end,n in [(16384,65),(100000,161)]:
            with TemporaryDirectory() as tmp:
                fresh=Path(tmp)
                dest=fresh/'results/native'
                dest.mkdir(parents=True)
                for f in (root/'results/native').glob('cpu_16_42000_*.csv'):
                    (dest/f.name).write_bytes(b''.join(f.read_bytes().splitlines(True)[:n]))
                with (fresh/'gauss.csv').open('w') as report:
                    subprocess.run(['python3',root/'gauss_report.py',dest,str(end)],check=True,stdout=report)
                self.assertIn('3 exact',check_cpu(fresh,root,end,fresh/'ok'))
                (fresh/'gauss.csv').write_text('step,arm,mean,ratio,rlo,rhi\n')
                with self.assertRaises(ValueError):
                    check_cpu(fresh,root,end,fresh/'bad')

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
