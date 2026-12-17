"""Run the paper's checks in temporary copies. No network or Git required."""
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "kernel": """python3 kernel.py | cmp - kernel.txt
python3 independent.py""",
    "orbits": "python3 replay.py",
    "matrix": """sha256sum --quiet -c results/native/inputs.sha256
cp results/native/summary.csv original.csv
python3 native_stats.py
python3 -m unittest test_native
python3 - <<'END'
import csv, math
for a,b in zip(csv.reader(open('original.csv')),csv.reader(open('results/native/summary.csv')),strict=True):
    for x,y in zip(a,b,strict=True):
        if x != y and not math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-11):
            raise ValueError((x,y))
END""",
    "particles": """bash reproduce.sh
for f in summary.txt repeat.txt native.txt audit.log; do cmp "$f" analysis.*/"$f"; done""",
    "charges": """python3 results.py transfer
python3 checks.py
python3 gate_score.py""",
    "kepler": "python3 score.py | cmp - score.log",
    "transfer": "python3 score.py | cmp - scores",
    "sampling": """python3 audit.py
python3 score.py
python3 budget.py
(cd follow && python3 compare.py && python3 certificate.py && python3 budget.py)""",
    "risk": """python3 analyze.py
python3 paired.py
python3 checks.py
python3 decisions.py
python3 timing.py
(cd transfer && python3 check.py)
python3 stress.py | cmp - stress.txt
python3 amortize.py
python3 s19/check.py | cmp - s19/results.txt
python3 s19/table.py"""
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["verify","all",*TASKS],default="verify",nargs="?")
    args=parser.parse_args()
    for record in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name=record.split("  ",1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    print("Release checksums verified",flush=True)
    env=dict(os.environ, OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    for key,commands in TASKS.items():
        if args.task not in ("all",key):continue
        print("Checking",key,flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/key
            shutil.copytree(ROOT/key,dest)
            subprocess.run(["bash","-euo","pipefail","-c",commands],cwd=dest,env=env,check=True)
        print("PASS",key,flush=True)
if __name__=="__main__":
    main()
