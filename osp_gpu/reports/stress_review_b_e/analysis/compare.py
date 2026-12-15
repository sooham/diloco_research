"""Recompute manuscript comparisons from the included data. Standard library only."""
from pathlib import Path
import csv, json, math
from collections import defaultdict
from statistics import median, mean, stdev
from fractions import Fraction
root=Path(__file__).resolve().parents[1]
data=root/'data'
def load(k):
    return json.loads((data/(k+'.json')).read_text())
def table(k):
    with (data/(k+'.csv')).open() as f:
        return list(csv.DictReader(f))
def save(k,rows):
    with (data/(k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
profiles=load('profiles'); targets=load('targets')
def number(x):
    try: return int(x)
    except ValueError:
        try: return float(x)
        except ValueError: return x
curves=defaultdict(list)
for row in table('observations'):
    curves[row['name']].append({k:number(v) for k,v in row.items()})
def pair(k,q,spacing=1):
    points=curves[k][::spacing]
    return next((b for a,b in zip(points,points[1:]) if max(a['loss'],b['loss'])<=q),None)
def best(rows):
    return min(rows,key=lambda v:(v['loss'],v['training'],v['flops'],v['tokens'],v['name']),default=None)
def price(p):
    return (p['training'],p['flops'],p['tokens'],p['name'])
def within(k,field,cap):
    ceiling=cap*Fraction(100001,100000) if field=='flops' else cap
    return next(v for v in reversed(curves[k]) if v[field]<=ceiling)
def saving(v,r):
    return 100*(1-v/r)
def rec(p):
    return p['training']+p['monitoring']
def check(x,y):
    assert abs(x-y)<1e-10,(x,y)
def refs(s):return [s+str(i) for i in (1,2,3)]
stages={'B':'150M','C':'400M'}
def screen():
    accounting=[];constraints=[];family=[]
    for s,scale in stages.items():
        q=targets[s]['q']
        check(q,median(curves[k][8]['loss'] for k in refs(s))+.02)
        for row in table(s+'-to_q'):
            p=pair(row['slot'],q,int(row['interval'])//200)
            assert (p['step'] if p else None)==(int(row['step']) if row['step'] else None)
        ref=min([pair(k,q) for k in refs(s)],key=price)
        assert ref['name']==s+'3'
        for i in (6,9):
            k=s+str(i)
            hit=pair(k,q)
            match=next(p for p in curves[k] if p['loss']<=ref['loss'])
            for name,p in [('threshold',hit),('single_match',match)]:
                v=dict(phase=s,slot=k,comparison=name,reference=ref['name'],ref_step=ref['step'],ref_loss=ref['loss'],ref_bytes=ref['training'],
                       step=p['step'],loss=p['loss'],loss_gap=p['loss']-ref['loss'],training=p['training'],monitoring=p['monitoring'],
                       transfer_saving_pct=saving(p['training'],ref['training']),with_reconstruction_saving_pct=saving(rec(p),rec(ref)),
                       operand_saving_pct=saving(p['operands_training'],ref['operands_training']),
                       flops_ratio=p['flops']/ref['flops'],tokens_ratio=p['tokens']/ref['tokens'])
                accounting.append(v)
        arms=[s+str(i) for i in range(4,10)]
        for a in curves[s+'3']:
            if a['step']<1200: continue
            eligible=[p for k in arms for p in curves[k] if 5*p['training']<=4*a['training'] and
                      10*p['flops']<=11*a['flops'] and 5*p['tokens']<=9*a['tokens'] and p['step']>0]
            for v in ('all','without_C6') if s=='C' else ('all',):
                w=best(p for p in eligible if v=='all' or p['name']!='C6')
                constraints.append(dict(phase=s,view=v,ref_step=a['step'],ref_loss=a['loss'],max_GB=.8*a['training']/1e9,
                     slot=w['name'],step=w['step'],loss=w['loss'],gap=w['loss']-a['loss'],training_ratio=w['training']/a['training'],
                     flops_ratio=w['flops']/a['flops'],token_ratio=w['tokens']/a['tokens']))
        grids=defaultdict(list)
        for row in table(s+'-budgets'):
            field=row['metric']; cap=Fraction(row['budget'])
            p=within(row['slot'],field,cap)
            assert int(row['step'])==p['step']
            check(float(row['loss']),p['loss'])
            if row['slot'] in arms+refs(s):grids[(field,int(row['index']),cap)].append(p)
        for (field,ix,cap),points in grids.items():
            full=best(p for p in points if p['coverage']==1)
            for c in (.75,.5):
                p=best(p for p in points if p['coverage']==c)
                family.append(dict(phase=s,metric=field,index=ix,budget=float(cap),coverage=c,ref=full['name'],ref_step=full['step'],
                      ref_loss=full['loss'],ref_consumed=full[field],slot=p['name'],step=p['step'],loss=p['loss'],
                      consumed=p[field],gap=p['loss']-full['loss']))
    save('BC-accounting',accounting);save('BC-joint',constraints);save('BC-family',family)
def confirmation():
    h={r['name']:float(r['loss']) for r in table('D-holdout')}
    assert len(h)==24
    rows=[]
    for a in table('D-paired'):
        ds=[]
        for seed in (202,303,404):
            names=['D-'+k[0]+'-'+str(seed)+'-'+k for k in [a['combined'],a['reference']]]
            k,d=names
            for label in names:
                assert pair(label,targets[label[2]]['q'])==curves[label][-1]
            p=curves[k][-1];ref=curves[d][-1]
            ds.append(h[k]-h[d]);check(ds[-1],float(a['seed_'+str(seed)]))
            rows.append(dict(scale=a['scale'],seed=seed,H=a['H'],slot=k,reference=d,
                    first_gap=curves[k][-2]['loss']-curves[d][-2]['loss'],second_gap=p['loss']-ref['loss'],
                    heldout_gap=ds[-1],transfer_saving_pct=saving(p['training'],ref['training']),
                    with_reconstruction_saving_pct=saving(rec(p),rec(ref)),operand_saving_pct=saving(p['operands_training'],ref['operands_training']),
                    flops_ratio=p['flops']/ref['flops'],tokens_ratio=p['tokens']/ref['tokens']))
        check(mean(ds),float(a['mean']));check(mean(ds)+1.8856*stdev(ds)/math.sqrt(3),float(a['upper']))
    for size in stages.values():
        t=[r for r in rows if r['scale']==size and int(r['H'])==200]
        print(size,'H200 median saving, incl reconstruction, operand',*[round(median(r[j] for r in t),4) for j in
                 ('transfer_saving_pct','with_reconstruction_saving_pct','operand_saving_pct')])
        print('Mean paired gaps',*[round(mean(r[j] for r in t),6) for j in ('first_gap','second_gap','heldout_gap')])
    save('D-contrasts',rows)
def extended():
    costs=[];budgets=[];plans=[];matches=[]
    for scale in ('150M','400M'):
        slots=[f'E-{scale}-{i:02d}' for i in range(1,13)]
        done=[k for k in slots if k in curves]
        if scale=='150M':
            assert done==slots[:8]
            for j,t in enumerate([2000,4000,6000,8000,9200],1):
                q=targets['E']['targets']['Q'+str(j)]
                check(q,median(curves[k][t//400]['loss'] for k in slots[:4])+.02)
                ref=min([pair(k,q) for k in slots[:4]],key=price)
                for k in done:
                    hit=pair(k,q)
                    row=dict(slot=k,target=f'Q{j}',threshold=q,ref=ref['name'],ref_step=ref['step'],ref_loss=ref['loss'],ref_bytes=ref['training'],
                      status='attained' if hit else 'unreached',step=None,loss=None,training=None,operands_training=None,flops=None,tokens=None,
                      ratio=None,gap=None)
                    if hit:
                        for key in ['step','loss','training','operands_training','flops','tokens']:row[key]=hit[key]
                        row.update(ratio=hit['training']/ref['training'],gap=hit['loss']-ref['loss'])
                    costs.append(row)
            for d in slots[:4]:
                for a in curves[d][1:]:
                    for k in done[4:]:
                        x=next((p for p in curves[k][1:] if p['loss']<=a['loss']),None)
                        matches.append(dict(reference=d,ref_step=a['step'],ref_loss=a['loss'],ref_training=a['training'],candidate=k,
                            step=x['step'] if x else None,loss=x['loss'] if x else None,training=x['training'] if x else None,
                            ratio=x['training']/a['training'] if x else None))
        for scope,allowed,field in [('all',slots,'flops'),('full_75',slots[:8],'flops'),('all',slots,'training'),('all',slots,'operands_training')]:
            if field=='flops':
                limit=min(profiles[k]['flops'] for k in allowed)
                seq=[(n,limit*n//100) for n in [25,50,75,100]]
                assert limit%4==0
            else:
                unit=profiles[slots[0]]['modeled_per_sync' if field=='training' else 'operands_per_sync']
                seq=[(n,unit*n) for n in (8,16,24,48,72,96)]
            for factor,cap in seq:
                info=dict(scale=scale,scope=scope,metric=field,factor=factor,budget=cap)
                plans.append(info)
                for k in done:
                    if k not in allowed:continue
                    p=within(k,field,cap)
                    budgets.append(dict(**info,slot=k,coverage=p['coverage'],H=p['H'],step=p['step'],loss=p['loss'],actual=p[field],
                                  usage=p[field]/cap,at_cap=p['step']==10000,reaches_budget=curves[k][-1][field]>=cap))
    save('E-planned-budgets',plans);save('E-observed-budgets',budgets);save('E-targets',costs);save('E-anchors',matches)
if __name__=='__main__':
    screen();confirmation();extended()
    for s in 'BCDE':
        seq=[r for r in table('runs') if r['stage']==s]
        print(s,'runs, steps, rounds, target count, monitor observations, PFLOPs, modeled GB')
        print(len(seq),*[sum(int(z[k]) for z in seq) for k in ('step','rounds','tokens')],sum(len(curves[z['name']]) for z in seq),
              round(sum(int(z['flops']) for z in seq)/1e15,3),round(sum(int(z['training']) for z in seq)/1e9,3))
