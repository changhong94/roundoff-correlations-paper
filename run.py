"""One-command paper reproduction, using isolated working directories."""
import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
START = time.monotonic()
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1")
ENV.pop("PYTHONPATH", None)
ENV.pop("PYTHONHOME", None)
rows = []


def elapsed():
    return round(time.monotonic()-START, 3)


def run(cmd, cwd, log, exe=None):
    env = ENV.copy()
    if log == 'quick-orbits':
        env['PAPER_PLOTS'] = str(OUT/'plots')
    if exe:
        env['PATH'] = str(Path(exe).parent)+os.pathsep+env['PATH']
    with (OUT/(log+'.log')).open('a') as f:
        print('$', cmd, file=f, flush=True)
        subprocess.run(['bash','-euo','pipefail','-c',cmd], cwd=cwd, env=env,
                       stdout=f, stderr=subprocess.STDOUT, check=True)


def setup():
    if sys.version_info[:2] != (3,10):
        raise RuntimeError("Use CPython 3.10, e.g. PYTHON=python3.10 bash reproduce_cpu.sh")
    tools = ['bash','sha256sum','cmp']
    if args.mode in ('standard','full'):
        tools += ['g++','clang++','awk','sed']
    missing = [t for t in tools if not shutil.which(t)]
    if missing:
        raise RuntimeError('Missing system tools: '+', '.join(missing))
    if os.environ.get('PYTHONOPTIMIZE') or not __debug__:
        raise RuntimeError('Turn off Python optimization to enable all assertions')
    run('"$BASEPY" reproduce.py verify', ROOT, 'setup')
    if args.mode in ('standard','full'):
        # Avoid silently substituting a wheel with a different BLAS for the
        # reference Ubuntu build. Keep this search local to child processes.
        system = Path('/usr/bin/python3')
        lib = Path('/usr/lib/x86_64-linux-gnu/blas')
        if (lib/'libblas.so.3.10.0').is_file():
            ENV['LD_LIBRARY_PATH'] = str(lib) + (os.pathsep + ENV['LD_LIBRARY_PATH'] if ENV.get('LD_LIBRARY_PATH') else '')
    for label,req,probe in [
        ('analysis','numpy==1.21.5','import sys, numpy as n; assert sys.version_info[:2]==(3,10) and n.__version__=="1.21.5"'),
        ('plots','-r orbits/requirements.txt','import numpy as n, matplotlib as m; assert (n.__version__,m.__version__)==("2.2.6","3.10.9")')]:
        target = CACHE/label
        python = target/'bin/python'
        def valid(path):
            return path.exists() and subprocess.call([path,'-c',probe],env=ENV,
                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0
        if (label=='analysis' and args.mode in ('standard','full') and system.exists()
            and (lib/'libblas.so.3.10.0').is_file() and valid(system)):
            python=system
        elif valid(Path(sys.executable)):
            python = Path(sys.executable)
        elif not valid(python):
            ENV['DEST']=str(target)
            run('"$BASEPY" -m venv "$DEST" && "$DEST/bin/python" -m pip install --disable-pip-version-check --only-binary=:all: '+req,ROOT,'setup')
            if not valid(python):
                raise RuntimeError('Environment check failed for '+label)
        ENV[label.upper()] = str(python)
        run('"$'+label.upper()+'" -c \''+probe+'; print(n.__version__,n.__file__)\'', ROOT,'setup')
    return 'Analysis NumPy 1.21.5, plotting NumPy 2.2.6 and Matplotlib 3.10.9'


def compare(src, ref):
    if not ref.is_file() or not src.is_file():
        raise FileNotFoundError(str(src)+' or '+str(ref))
    if src.read_bytes()==ref.read_bytes():
        return 'exact'
    if src.suffix!='.csv':
        raise ValueError('Binary or text mismatch: '+str(src))
    with src.open() as a, ref.open() as b:
        x,y=csv.reader(a),csv.reader(b)
        header=next(x)
        if header!=next(y):
            raise ValueError('Header mismatch: '+str(src))
        skip={j for j,s in enumerate(header) if s=='ms' or s.startswith('ms_') or s.endswith('_ms')}
        for i,(r,t) in enumerate(zip(x,y,strict=True),2):
            for j,(u,v) in enumerate(zip(r,t,strict=True)):
                if j not in skip and u!=v and not math.isclose(float(u),float(v),rel_tol=1e-8,abs_tol=0.0):
                    raise ValueError(f'{src}:{i}, column {j+1}: {u} vs {v}')
    return 'numeric (excluding time)' if skip else 'numeric'


def check_pairs(pairs):
    counts={}
    for src,ref in pairs:
        status=compare(src,ref)
        counts[status]=counts.get(status,0)+1
    if not counts:
        raise RuntimeError('No files compared')
    return ', '.join(f'{v} {k}' for k,v in counts.items())


def check_cpu(fresh,orig,end,out):
    # Keep fresh trajectories even if a different BLAS causes disagreement.
    data=out/'cpu-matrix'
    shutil.copytree(fresh/'results/native',data)
    shutil.copyfile(fresh/'gauss.csv',data/'gauss.csv')
    pairs=[]
    for arm in ('equal','split','merged'):
        name=f'cpu_16_42000_{arm}.csv'
        ref=orig/'results/native'/name
        if end==16384:
            lines=ref.read_bytes().splitlines(keepends=True)
            ref=fresh/name
            ref.write_bytes(b''.join(lines[:65]))
        pairs.append((data/name,ref))
    detail=check_pairs(pairs)
    with (orig/'results/native/summary.csv').open() as stream:
        expected={(r['step'],r['arm']):r for r in csv.DictReader(stream)
                  if r['device']=='cpu' and r['field']=='g2' and int(r['step'])<=end}
    ratios={}
    with (data/'gauss.csv').open() as stream:
        for r in csv.DictReader(stream):
            old=expected.pop((r['step'],r['arm']))
            for key in ('mean','ratio','rlo','rhi'):
                if not math.isclose(float(r[key]),float(old[key]),rel_tol=1e-8):
                    raise ValueError('CPU summary mismatch: '+str(r))
            if int(r['step'])==end:
                ratios[r['arm']]=float(r['ratio'])
    if expected or len(ratios)!=3:
        raise ValueError('Incomplete CPU summary')
    return f"{detail}, {end} steps, split {ratios['split']:.6f}, merged {ratios['merged']:.6f}"


def full(key):
    folder=key.split('-')[0]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)/folder
        orig=ROOT/folder
        shutil.copytree(orig,d)
        def cmd(script,where=d):
            run(script,where,args.mode+'-'+key,ENV['ANALYSIS'])
        def check(files,where=d):
            return check_pairs((where/n,orig/n) for n in files)
        if key=='matrix':
            fresh=d/'new'
            (fresh/'results/native').mkdir(parents=True)
            end = 100000 if args.mode=='full' else 16384
            cmd(f'python3 ../native_cpu.py ../init16_42000.npz {end}',fresh)
            cmd(f'python3 ../gauss_report.py results/native {end} > gauss.csv',fresh)
            return check_cpu(fresh,orig,end,OUT)
        if key=='particles':
            cmd('bash reproduce.sh recompute')
            new=next(p for p in d.glob('replay.*') if p.is_dir())
            return check([p.name for p in orig.glob('*.csv') if p.name not in
                          ('timing.csv','final-cost.csv','time.csv','interior-time.csv')],new)
        if key=='charges':
            cmd('bash replay.sh')
            new=next(p for p in d.glob('replay.*') if p.is_dir())
            return check([p.name for p in orig.glob('*.csv')],new)
        if key=='kepler':
            cmd('''rm prediction.npy radius.npy cal.npy test.npy
python3 predict.py
sha256sum -c locked
python3 measure.py
python3 score.py | cmp - score.log
python3 diagnostic.py > fresh-verification
python3 phasecheck.py > fresh-phase
python3 meter.py > fresh-meter
python3 history_check.py > fresh-history''')
            for a,b in [('verification','verified'),('phase','conditional'),('meter','meter'),('history','history')]:
                compare(d/('fresh-'+a),orig/(b+'.log'))
            return check(['prediction.npy','radius.npy','cal.npy','test.npy'])+', scores and four diagnostics'
        if key=='transfer':
            cmd('''rm forecasts.csv cal.csv radius.txt test.csv alternate.csv
g++ -O3 -std=c++17 -ffp-contract=off forecast.cpp -o forecast
./forecast > forecasts.csv
bash run.sh
python3 score.py | cmp - scores
g++ -O3 -std=c++17 -ffp-contract=off verify.cpp -o verify
./verify > alternate.csv
python3 verify.py | cmp - controls''')
            return check(['forecasts.csv','cal.csv','radius.txt','test.csv','alternate.csv'])
        if key=='sampling':
            for where in [d,d/'follow']:
                cmd('''rm pred-* obs--1-*
python3 generate.py
bash launch.sh''',where)
            return check([p.relative_to(orig) for pat in ('pred-*','obs--1-*') for p in orig.rglob(pat)])
        if key=='risk':
            cmd('''python3 train.py
bash replay.sh
bash repeats.sh
python3 mechanism.py''')
            return check(['params','decomp.npy'])+', two panels checked by replay.sh'
        if key=='risk-s19':
            cmd('''python3 starts.py
clang++ -std=c++17 -O3 -ffp-contract=off independent.cc -o independent
for i in 0 1 2 3 4; do
  for k in 0 128; do ./independent "$i" "$k" > "r-$k-$i"; done
done
python3 check.py | cmp - results.txt''',d/'s19')
            return check([p.relative_to(orig) for p in (orig/'s19').glob('r-*')])
        if key=='orbits':
            fresh=d/'new'
            fresh.mkdir()
            scripts=['phase_forecast','phase_probe','composition_forecast','lag_forecast',
                     'orbital_regimes.py forecast','native_check.py forecast','unseen.py forecast']
            scripts += ['validate_phase.py '+v for v in ['0','1','2','second']]
            scripts += ['orbit_tests.py '+str(i) for i in range(5)]
            scripts += ['validate_composition.py '+str(i) for i in range(4)]
            scripts += ['validate_lags','orbital_regimes.py actual','native_check.py actual','unseen.py outcome']
            def orbit(s):
                cmd('python3 ../'+s+('' if ' ' in s else '.py'),fresh)
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(orbit,scripts))
            cmd('python3 ../symmetry.py && python3 ../step_scan.py',fresh)
            names=['forecast','probe','stage_predictions','lags_pred','speed_forecast','native_forecast',
                   'unseen_forecast','out_kepler','out_kepler_second','out_quartic','out_harmonic',
                   'lags_true','speed_actual','native_actual','unseen_outcome','symmetry','sensitivity']
            names.extend(p.stem for pat in ['mechanism_*','validate_*'] for p in (orig/'results/orbits').glob(pat))
            return check_pairs((fresh/(n+'.csv'),orig/'results'/('universal' if n in
                                ('symmetry','sensitivity') else 'orbits')/(n+'.csv')) for n in names)
        raise ValueError(key)


def quick(key):
    exe=ENV['PLOTS' if key=='orbits' else 'ANALYSIS']
    run('python3 reproduce.py '+key,ROOT,'quick-'+key,exe)
    logs = {
        'risk': ['results','checks.log','paired.log','transfer/scores'],
        'sampling': ['result','follow/checked','follow/result','costs','follow/costs'],
        'charges': ['transfer.log','hold.log','scores.log'],
    }
    data=(OUT/('quick-'+key+'.log')).read_text()
    for name in logs.get(key,[]):
        if (ROOT/key/name).read_text() not in data:
            raise ValueError('Summary mismatch: '+name)
    if key in logs:
        return f'{len(logs[key])} archived summaries matched'
    if key=='orbits':
        names=['phase.png','transfer.png','extrapolation.png']
        n=sum((OUT/'plots'/name).read_bytes()==(ROOT/'orbits/paper'/name).read_bytes() for name in names)
        return f'15 CSV tables, 16 tests. Three plots generated ({n}/3 byte-identical)'
    return {'kernel':'1,015 exact cases','matrix':'Stored device summaries and two unit tests',
            'kepler':'Five model scores','transfer':'Four-system scores',
            'particles':'Four particle summaries'}[key]


def record(name,fn):
    t=elapsed()
    print(f'[{t:.1f}s] start {name}',flush=True)
    try:
        detail=fn()
        state='PASS'
    except Exception as exc:
        state='FAIL'
        detail=str(exc) if not isinstance(exc,subprocess.CalledProcessError) else f'Command returned {exc.returncode}. See log and traceback.'
        (OUT/(name+'.error.txt')).write_text(traceback.format_exc())
    item=dict(task=name,status=state,seconds=round(elapsed()-t,3),detail=detail)
    rows.append(item)
    print(f'[{elapsed():.1f}s] {state} {name}: {detail[:140]}',flush=True)
    return state=='PASS'


def report():
    result='PASS' if rows and all(r['status']=='PASS' for r in rows) else 'FAIL'
    cpu=platform.machine()
    if Path('/proc/cpuinfo').exists():
        cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                  if l.startswith('model name')),cpu)
    data=dict(mode=args.mode,status=result,started_utc=stamp,cpu=cpu,python=platform.python_version(),
              elapsed_seconds=elapsed(),jobs=args.jobs,tasks=rows)
    if args.mode=='hardware':
        data['device']=args.device
        data['rank16_only']=args.rank16_only
    if args.mode in ('standard','full'):
        data['bfss_steps']=100000 if args.mode=='full' else 16384
        data['scope']='CPU trajectory checks plus archived reductions. No fresh accelerator runs.'
    (OUT/'report.json').write_text(json.dumps(data,indent=2)+'\n')
    body=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in
                ('task','status','seconds','detail'))+'</tr>' for r in rows)
    scope={'quick':'Stored data and exact checks only. No accelerator required.',
           'standard':'CPU through 16,384 BFSS steps. Longer BFSS and device records use archived analyses.',
           'full':'CPU through 100,000 BFSS steps plus archived analyses. GPU and NPU records were analyzed, not regenerated. Time columns are excluded from equality checks.',
           'hardware':'Fresh '+str(args.device)+' device outputs. See device log for details.'}[args.mode]
    (OUT/'report.html').write_text(f"""<!doctype html><meta charset=utf-8><title>Reproduction report</title>
<style>body{{max-width:1050px;margin:3em auto;font:16px/1.6 system-ui;color:#123447}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #ddd;overflow-wrap:anywhere}}h1{{color:#12685e}}</style>
<h1>{args.mode} · {result}</h1><p>{stamp} · {html.escape(cpu)} · Python {platform.python_version()}</p>
<p>Elapsed {data['elapsed_seconds']} s. Concurrent tasks overlap.</p><p>{scope}</p>
<p>{' · '.join(f'<a href="plots/{p.name}">{p.stem}</a>' for p in sorted((OUT/'plots').glob('*.png')))}</p>
{'<p><a href="cpu-matrix/gauss.csv">Fresh CPU ratios and paired intervals</a></p>' if (OUT/'cpu-matrix/gauss.csv').exists() else ''}
<table><tr><th>Task</th><th>Result</th><th>Seconds</th><th>Check</th></tr>{body}</table>""")
    print(result,OUT/'report.html',flush=True)
    return int(result!='PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['quick','standard','full','hardware'],default='full',nargs='?')
    parser.add_argument('--device',choices=['cuda','npu'])
    parser.add_argument('--rank16-only',action='store_true',help='Hardware mode: only the three 100,000-step comparisons')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.rank16_only and args.mode!='hardware':
        parser.error('--rank16-only requires hardware mode')
    if args.jobs<1 or (args.mode=='hardware')!=bool(args.device):
        parser.error('Use --jobs >= 1 and supply --device only for hardware mode')
    stamp=datetime.now(timezone.utc).isoformat()
    OUT=(args.output or ROOT/'runs'/str(time.time_ns())).resolve()
    if any(OUT.is_relative_to(ROOT/key) for key in
           ('charges','orbits','matrix','kernel','particles','sampling','transfer','risk','kepler')):
        parser.error('Choose an output directory outside experiment folders')
    OUT.mkdir(parents=True,exist_ok=False)
    CACHE=ROOT/'.repro-env'
    ENV['BASEPY']=sys.executable
    print(OUT,flush=True)
    if args.mode=='hardware':
        from device_run import hardware
        ENV.pop("PYTHONNOUSERSITE",None)
        record('device-'+args.device,lambda:hardware(args.device,ROOT,OUT,run,ENV,args.rank16_only))
    else:
        ENV.update(CUDA_VISIBLE_DEVICES='',ASCEND_RT_VISIBLE_DEVICES='')
        if record('setup',setup):
            def task(spec):
                mode,key=spec.split('-' ,1)
                record(spec,lambda:(quick if mode=='quick' else full)(key))
            jobs=[]
            if args.mode in ('standard','full'):
                jobs=[args.mode+'-'+s for s in 'orbits risk particles sampling matrix risk-s19 charges transfer kepler'.split()]
            jobs+=['quick-'+s for s in 'orbits risk sampling particles matrix kepler charges transfer kernel'.split()]
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(task,jobs))
    sys.exit(report())
