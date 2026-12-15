"""Recreate this cut from the indicated local checkout with the pinned commit available.
Only archived reports are read. No model, GPU, live job, or holdout documents are accessed.
"""
from pathlib import Path
import csv, hashlib, io, json, os, subprocess, sys
root=Path(__file__).resolve().parents[1]
revision='7c6b2b2d3e8378a7e852e5db320d61c3a13af425'
repo=Path(sys.argv[1]).resolve()
base='osp_gpu/reports/'
folders={'B':'stress_b_150m','C':'stress_c_400m','D':'stress_d','E':'stress_e/150M'}
index={}
def get(name):
    data=subprocess.check_output(['git','-C',str(repo),'show',revision+':'+base+name],env={**os.environ,'GIT_OPTIONAL_LOCKS':'0'})
    index[base+name]=hashlib.sha256(data).hexdigest()
    return data
def load(name):
    return json.loads(get(name))
def readcsv(name):
    return list(csv.DictReader(io.StringIO(get(name).decode())))
def write(name,rows):
    with (root/'data'/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,obj):
    (root/'data'/name).write_text(json.dumps(obj,indent=2)+'\n')
for d in ('data','original'):
    (root/d).mkdir(exist_ok=True)
for stage,folder in folders.items():
    for plot in (('isoflops','isocommunication','isotokens') if stage in 'BC' else ('ratios','qualification','holdout') if stage=='D' else ()):
        (root/'original'/f'{stage}-{plot}.png').write_bytes(get(f'{folder}/plots/{plot}.png'))
    if stage=='E':
        (root/'data'/'E-diagnostics.csv').write_bytes(get(folder+'/diagnostics.csv'))
        figures=load(folder+'/figures.json')
        dump('E-figures.json',figures)
        for title,filename,checksum in figures:
            buf=get(f'{folder}/plots/{filename}')
            assert hashlib.sha256(buf).hexdigest()==checksum
            (root/'original'/('E-'+filename)).write_bytes(buf)
    else:
        for file in (('budgets','endpoints','to_q','reference_loss','diagnostics') if stage in 'BC' else ('endpoints','ratios','paired','holdout')):
            (root/'data'/f'{stage}-{file}.csv').write_bytes(get(f'{folder}/{file}.csv'))
    for item in ('manifest','data'):
        if stage in ('B','E'):
            dump(stage+'-'+item+'.json',load(folder+'/protocol/'+item+'.json'))
        else:
            assert load(folder+'/protocol/'+item+'.json')==json.loads((root/'data'/('B-'+item+'.json')).read_text())
(root/'original'/'BCD-isovalidation.png').write_bytes(get('stress_study/isovalidation.png'))
m=load(folders['B']+'/protocol/matrix.json')
profiles=m['screens']
frozen={s:load(folders[s]+'/protocol/'+s+'-Q.json') for s in 'BC'}
frozen['E']=load(folders['E']+'/protocol/150M-Q.json')
schedules={}
for scale in ['150M','400M']:
    e=load(f'stress_e/{scale}/protocol/matrix.json')
    profiles.update(e['screens'])
    schedules[scale]=e['protocol']['analysis']
dump('profiles.json',profiles)
dump('targets.json',frozen)
dump('rules.json',dict(screens=m['protocol']['analysis'],extension=schedules))
runs=[]
points=[]
for s,folder in folders.items():
    if s=='D':
        cases=[(v['name'],v['slot'],int(v['seed'])) for v in readcsv(folder+'/endpoints.csv')]
    elif s=='E':
        cases=[(f'E-150M-{i:02d}',f'E-150M-{i:02d}',101) for i in range(1,13)]
    else:
        cases=[(s+str(i),s+str(i),101) for i in range(1,12 if s=='B' else 10)]
    for name,slot,seed in cases:
        p=profiles[slot]
        prefix=f'{folder}/runs/{name}/'
        run=load(prefix+'run.json')
        attempt=load(prefix+'attempt.json')
        raw=get(prefix+'report.json')
        r=json.loads(raw)
        if s in 'BCE' and name in frozen[s]['reports']:
            assert hashlib.sha256(raw).hexdigest()==frozen[s]['reports'][name]
        assert run['training']['seed']==seed and not run['run']['allow_data_reuse']
        rows=readcsv(prefix+'monitor.csv')
        expected=list(range(0,r['steps']+1,400 if s=='E' else 200))
        assert [int(v['step']) for v in rows]==expected and len(rows)==len(r['evaluations'])
        if s!='D':assert r['steps']==p['steps']
        assert r['steps']<=p['steps']
        tags=dict(stage=s,scale=p['scale'],name=name,slot=slot,seed=seed,coverage=p['coverage'],H=p['H'])
        for idx,(v,q) in enumerate(zip(rows,r['evaluations']),1):
            n=int(v['step']);nr=n//p['H']
            assert n==q['step'] and float(v['loss'])==q['loss']
            assert n*65536==int(v['tokens'])==q['training_targets']
            assert nr*p['flops_per_round']==int(v['flops'])==q['estimated_training_flops']
            assert int(v['training'])==nr*p['modeled_per_sync']==q['modeled_training_transfer_bytes']
            assert int(v['operands_training'])==nr*p['operands_per_sync']==q['communication']['nccl_training_operand_bytes']
            assert int(v['monitoring'])==p['modeled_per_monitor']*idx
            assert q['target_count']==524288
            points.append(dict(**tags,**v))
        runs.append(dict(**tags,step=r['steps'],rounds=r['round'],loss=rows[-1]['loss'],training=rows[-1]['training'],
                         operands=rows[-1]['operands_training'],flops=rows[-1]['flops'],tokens=rows[-1]['tokens'],
                         seconds=attempt['elapsed'],peak_allocated=max(y['cuda_peak_allocated'] for y in r['resources'].values()),
                         supervision='incomplete' if name=='C6' else 'regular',report_sha256=hashlib.sha256(raw).hexdigest()))
write('runs.csv',runs)
write('observations.csv',points)
dump('provenance.json',dict(revision=revision,source_sha256=index))
print(len(runs),'trajectories,',len(points),'observations,',len(index),'source files')
