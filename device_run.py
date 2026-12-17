"""Regenerate the paper's device-specific records, with no CPU fallback."""
import csv
import json
import math
from pathlib import Path
import statistics


def commands(device,rank16_only=False):
    if device not in ('cuda','npu'):
        raise ValueError(device)
    if rank16_only:
        return f'"$BASEPY" "$M/native_transfer.py" {device} 16 42000 equal split merged'
    if device == 'cuda':
        return """for spec in "64 30 1024" "128 12 512" "256 12 512" "512 4 256"; do
    "$BASEPY" "$O/scale_split.py" cuda32 $spec
done
for half in 0 1; do "$BASEPY" "$O/replicate.py" "$half"; done
"$BASEPY" "$M/native_transfer.py" cuda 16 41000
for n in 16 32 64 128; do "$BASEPY" "$M/native_transfer.py" cuda "$n" 42000 equal split merged ref; done"""
    if device == 'npu':
        return """"$BASEPY" "$O/scale_split.py" fp32 32 30 1024
for m in verlet dkd minimum_norm yoshida; do
    "$BASEPY" "$O/bfss_methods.py" "$m:1" "$m:2" "$m:3"
done
"$BASEPY" "$M/native_transfer.py" npu 16 41000
for n in 16 32; do "$BASEPY" "$M/native_transfer.py" npu "$n" 42000; done"""
    raise ValueError(device)


def references(root, device, rank16_only=False):
    if rank16_only:
        return [root/'matrix/results/native'/f'{device}_16_42000_{arm}.csv'
                for arm in ('equal','split','merged')]
    masks = {'cuda': ['largekick_cuda32_*.csv'],
             'npu': ['largekick_fp32_*.csv', 'composition_*.csv']}[device]
    files = list((root/'matrix/results/native').glob(device+'_*.csv'))
    for mask in masks:
        files.extend((root/'orbits/results').rglob(mask))
    if not files or len(files)!=len(set(p.name for p in files)):
        raise ValueError('Missing or ambiguous reference data')
    return sorted(files)


def compare_device(root, fresh, device, rank16_only=False):
    """Compare each recorded field and summarize the long-window arm ratios."""
    values={}
    report=[]
    keys={'seed','step','n','steps','a','b','method'}
    refs=references(root,device,rank16_only)
    if {p.name for p in fresh.glob('*.csv')} != {p.name for p in refs}:
        raise ValueError('Unexpected or missing device CSV files')
    for p in refs:
        q=fresh/p.name
        n=0
        worst={}
        with q.open() as f,p.open() as g:
            a,b=csv.DictReader(f),csv.DictReader(g)
            if a.fieldnames!=b.fieldnames:
                raise ValueError(q.name+' header')
            for x,y in zip(a,b,strict=True):
                if set(x)!=set(y):
                    raise ValueError(q.name+' malformed row')
                for k,u in x.items():
                    v=y[k]
                    if k in keys:
                        if u!=v:
                            raise ValueError(q.name+' misaligned '+k)
                        continue
                    u,v=float(u),float(v)
                    if not math.isfinite(u) or not math.isfinite(v):
                        raise ValueError(q.name+' nonfinite '+k)
                    worst[k]=max(worst.get(k,0),abs(u-v))
                    n+=int(not math.isclose(u,v,rel_tol=1e-8,abs_tol=0.0))
                if p.name.startswith(device+'_16_42000_') and x.get('step')=='100000':
                    values.setdefault(p.stem.split('_')[-1],[]).append(float(x['g2']))
        report.append(dict(file=p.name,outside_tolerance=n,max_abs_error=worst))
    ratios={arm:statistics.mean(values[arm])/statistics.mean(values['equal'])
            for arm in ('split','merged')}
    (fresh.parent/'comparison.json').write_text(json.dumps(
        dict(device=device,ratios=ratios,files=report),indent=2)+'\n')
    errors=sum(r['outside_tolerance'] for r in report)
    if errors:
        raise ValueError(f'{errors} values differ beyond tolerance. Inspect comparison.json for device drift.')
    return f'{len(refs)} fresh files; rank 16, 100000 steps: {ratios}'


def hardware(device,root,out,run,env,rank16_only=False):

    env.update(O=str(root/'orbits'),M=str(root/'matrix'))
    run('"$BASEPY" reproduce.py verify',root,'device')
    check='import torch, numpy; '
    if device=='npu':
        check+='import torch_npu; '
    check+=f'd=torch.{device}; assert d.is_available() and d.device_count()>0; print(torch.__version__, d.get_device_name(0))'
    run('"$BASEPY" -c "' + check + '"',root,'device')
    dest=out/'device-data'
    dest.mkdir()
    for p in (root/'matrix').glob('init*.npz'):
        (dest/p.name).symlink_to(p)
    run('sha256sum -c "$M/results/native/inputs.sha256"\n'+commands(device,rank16_only),dest,'device')
    return compare_device(root,dest,device,rank16_only)
