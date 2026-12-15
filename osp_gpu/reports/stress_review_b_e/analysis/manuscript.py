"""Fill the manuscript tables directly from the study evidence and recomputed comparisons."""
from compare import *
template=(root/'analysis'/'manuscript.md').read_text()
revision=load('provenance')['revision']
for flag in ('tree','blob'):
    template=template.replace('@'+flag.upper()+'@','https://github.com/sooham/diloco_research/'+flag+'/'+revision)
def fill(name,rows):
    global template
    rows=list(rows)
    assert rows and len(set(map(len,rows)))==1 and template.count('@@'+name+'@@')==1,name
    template=template.replace('@@'+name+'@@','\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows))
def fmt(value,d=2,u=1):
    return f'{float(value)/u:,.{d}f}'
def gap(x,d=4):
    return f'{float(x):+.{d}f}'.replace('-','−')
def pct(x,sgn=True):
    return (gap(x,1) if sgn else fmt(x,1))+'%'
def short(k):
    return 'E'+str(int(k[-2:])) if k.startswith('E-') else k
def arm(k):
    if k in ['B10','B11']:return 'DDP H1' if k=='B10' else 'SDP 50% H1'
    p=profiles[k]
    return ('Full' if p['coverage']==1 else str(int(p['coverage']*100))+'%')+' H'+str(p['H'])
def fullrow(k):
    p=profiles[k]
    return [p['scale'],f"{p['coverage']:.0%}",fmt(p['P_i'][0],0),fmt(p['flops_per_step'],4,1e12),fmt(p['modeled_per_sync'],6,1e9),fmt(p['operands_per_sync'],6,1e9),fmt(p['modeled_per_monitor'],6,1e9)]
fill('COSTS',[fullrow(s+k) for s in 'BC' for k in '258'])
allends=[]
for s in 'BC':
    rows=[]
    for r in table(s+'-endpoints'):
        k=r['slot'];v=pair(k,targets[s]['q'])
        rows.append([k,arm(k),fmt(v['step'],0),fmt(v['loss'],4),fmt(v['training'],2,1e9),fmt(v['flops'],2,1e15),fmt(v['tokens'],2,1e6),fmt(r['step'],0),fmt(r['loss'],4)])
        allends.append([k,fmt(r['step'],0),fmt(r['rounds'],0),fmt(r['loss'],4),fmt(r['training'],2,1e9),fmt(r['operands_training'],2,1e9),fmt(r['flops'],2,1e15),fmt(r['tokens'],2,1e6)])
    fill(s+'_SCREEN',rows)
fill('ENDPOINTS',allends)
fam=table('BC-family')
def winner(s,metric,i):
    return min([v for v in fam if v['phase']==s and v['metric']==metric and int(v['index'])==i],key=lambda v:float(v['loss']))
def result(v,ref=False,st=True):
    return (v['ref'] if ref else v['slot'])+(' @ '+fmt(v['ref_step' if ref else 'step'],0) if st else '')+' · '+fmt(v['ref_loss' if ref else 'loss'],4)
compute=[];payload=[];tokens=[];same=[]
for s,scale in stages.items():
    for i in range(3):
        v=winner(s,'flops',i)
        compute.append([scale,fmt(v['budget'],3,1e15),result(v,True),result(v),pct(100*float(v['consumed'])/float(v['budget']),False),gap(v['gap'])])
    for i in [0,1]:
        a=winner(s,'training',i);o=winner(s,'operands_training',i)
        payload.append([scale,fmt(a['budget'],3,1e9),result(a,True,False),result(a,False,False),fmt(o['budget'],3,1e9),result(o,True,False),result(o,False,False)])
    for offset,c in [(3,'75%'),(6,'50%')]:
        same.append([scale+' · '+c]+[gap(curves[s+str(h+offset)][12]['loss']-curves[s+str(h)][12]['loss']) for h in (1,2,3)])
for step in range(400,2401,400):
    names=['B1','B4','B10','B11','C1','C4']
    tokens.append([fmt(step,0),fmt(step*65536,4,1e6)]+[fmt(curves[k][step//200]['loss'],4) for k in names])
fill('COMPUTE',compute);fill('PAYLOADS',payload);fill('TOKENS',tokens);fill('SAMEH',same)
fill('MATCHES',([v['slot'],fmt(v['ref_loss'],6),fmt(v['step'],0),fmt(v['loss'],6),pct(v['transfer_saving_pct'],False),pct(v['with_reconstruction_saving_pct'],False),pct(-float(v['operand_saving_pct'])),pct((float(v['tokens_ratio'])-1)*100),pct((float(v['flops_ratio'])-1)*100)] for v in table('BC-accounting') if v['comparison']=='single_match'))
t=[v for v in table('D-contrasts') if v['H']=='200']
pairs=[];med=[];gaps=[]
for v in t:
    p=curves[v['slot']][-1];r=curves[v['reference']][-1]
    pairs.append([v['scale'],v['seed'],fmt(r['training'],2,1e9),fmt(p['training'],2,1e9)]+[fmt(p[k]/r[k],3) for k in ['training','operands_training','flops','tokens']]+[gap(v['second_gap']),gap(v['heldout_gap'])])
for s in ['150M','400M']:
    a=[r for r in t if r['scale']==s]
    def md(k):return median(float(r[k]) for r in a)
    med.append([s,pct(md('transfer_saving_pct'),False),pct(md('operand_saving_pct'),False),pct(100*(md('flops_ratio')-1)),pct(100*(md('tokens_ratio')-1)),pct(md('with_reconstruction_saving_pct'),False)])
    gaps.append([s]+[gap(mean(float(v[k]) for v in a)) for k in ('first_gap','second_gap','heldout_gap')])
fill('D_PAIRS',pairs);fill('D_MEDIANS',med);fill('D_GAPS',gaps)
fill('D_BOUND',([r['scale'],'H'+r['H']]+[gap(r['seed_'+s],5) for s in ['202','303','404']]+[gap(r['mean'],5),fmt(r['sd'],5),gap(r['upper'],5),gap(r['maximum'],5)] for r in table('D-paired')))
held={p['name']:p for p in table('D-holdout')}
fill('LEDGER',([r['name'],r['position'],fmt(r['step'],0),fmt(r['preceding_loss'],4),fmt(r['loss'],4),fmt(held[r['name']]['loss'],4),fmt(held[r['name']]['perplexity'],2),fmt(r['training'],2,1e9),fmt(r['flops'],2,1e15),fmt(r['tokens'],2,1e6)] for r in table('D-endpoints')))
et=table('E-targets')
qtab=[];ertab=[]
for i,step in enumerate((2000,4000,6000,8000,9200),1):
    group=[r for r in et if r['target']==f'Q{i}']
    assert set(v['ref'] for v in group)=={'E-150M-04'}
    w=min((r for r in group if profiles[r['slot']]['coverage']<1 and r['step']),key=lambda r:int(r['training']),default=None)
    assert w is None or w['slot']=='E-150M-08'
    a=group[0]
    qtab.append([a['target'] if i!=4 else '**Q4**',fmt(step,0),fmt(a['threshold'],6),fmt(a['ref_step'],0),fmt(a['ref_bytes'],3,1e9),fmt(w['step'],0) if w else 'Miss',fmt(w['training'],3,1e9) if w else '—',pct(100*(1-float(w['ratio'])),False) if w else '—'])
for k in curves:
    if not k.startswith('E-'):continue
    p=curves[k][-1]
    ertab.append([short(k),f"{p['coverage']:.0%}",p['H']]+[fmt(v['step'],0) if v['step'] else '—' for v in et if v['slot']==k]+[fmt(p['loss'],6),fmt(p['training'],2,1e9)])
fill('E_TARGETS',qtab);fill('E_RUNS',ertab)
fill('E_Q4',([short(v['slot'])+' · H'+str(profiles[v['slot']]['H']),fmt(v['step'],0),fmt(v['loss'],6),int(v['step'])//profiles[v['slot']]['H'],fmt(v['training'],3,1e9),fmt(v['operands_training'],3,1e9),fmt(v['flops'],3,1e15),fmt(v['tokens'],3,1e6)] for v in et if v['target']=='Q4' and v['step'] and profiles[v['slot']]['coverage']==1))
plans=table('E-planned-budgets')
ev=table('E-observed-budgets')
fp=[];cp=[];fl=[];cl=[];restricted_cl=[]
for size in stages.values():
    for scope,label in [('all','all'),('full_75','full + 75%')]:
        fp.append([size+' · '+label]+[fmt(r['budget'],3,1e15) for r in plans if r['scale']==size and r['metric']=='flops' and r['scope']==scope])
def options(meta,cov,restricted=False):
    return min((v for v in ev if v['metric']==meta['metric'] and v['scope']==meta['scope'] and v['factor']==meta['factor'] and float(v['coverage'])==cov and (not restricted or v['reaches_budget']=='True')),key=lambda v:float(v['loss']),default=None)
def ename(p,step=True):
    if p is None:return '—'
    return short(p['slot'])+(' @ '+fmt(p['step'],0) if step else '')+' · '+fmt(p['loss'],4)+('†' if not step and p['at_cap']=='True' else '')
for r in plans:
    if r['metric']=='flops' and r['scale']=='150M':
        a,b=[options(r,c) for c in [1,.75]]
        fl.append(['All' if r['scope']=='all' else 'Full + 75%',fmt(r['budget'],3,1e15),ename(a),ename(b),ename(options(r,.5)),gap(float(b['loss'])-float(a['loss']))])
for n in (8,16,24,48,72,96):
    seq=[r for r in plans if int(r['factor'])==n and r['metric']!='flops']
    cp.append([n]+[fmt(r['budget'],4,1e9) for r in seq])
    for flag,dest in ((False,cl),(True,restricted_cl)):
        row=[]
        for budget in seq[:2]:
            assert budget['scale']=='150M'
            row.append(fmt(budget['budget'],3,1e9))
            row.extend(ename(options(budget,c,flag),False) for c in (1,.75,.5))
        dest.append(row)
fill('E_FPLAN',fp);fill('E_CPLAN',cp);fill('E_FLOSS',fl);fill('E_CLOSS',cl);fill('E_RESTRICTED',restricted_cl)
full='E-150M-04'
partial=curves['E-150M-11'][-1]
direct=[]
for label,p in [('E11 · 50% H200 at cap',partial),
                ('E4 · within E11 compute',within(full,'flops',partial['flops'])),
                ('E4 · within E11 transfer',within(full,'training',partial['training'])),
                ('E4 · qualified at Q4',pair(full,targets['E']['targets']['Q4'])),
                ('E4 · same token count',curves[full][-1])]:
    direct.append([label,fmt(p['step'],0),fmt(p['loss'],6)]+[fmt(p[f],3,u) for f,u in
                   [('training',1e9),('operands_training',1e9),('flops',1e15),('tokens',1e6)]])
fill('E_DIRECT',direct)
e_slots=[k for k in curves if k.startswith('E-150M-')]
exposure=[]
for step in range(400,10001,400):
    winners=[best(v for k in e_slots if profiles[k]['coverage']==c for v in curves[k] if v['step']==step)
             for c in (1,.75,.5)]
    assert min(winners,key=lambda p:p['loss'])['coverage']==1
    assert len({p['tokens'] for p in winners})==1
    if step%2000==0:
        exposure.append([fmt(step,0),fmt(winners[0]['tokens'],3,1e6)]+
                        [short(p['slot'])+' · '+fmt(p['loss'],4) for p in winners]+
                        [gap(p['loss']-winners[0]['loss']) for p in winners[1:]])
fill('E_EXPOSURE',exposure)
# At each of two nearby budgets, take the latest score per run before ranking.
stress=[]
base=8*profiles[full]['modeled_per_sync']
shock=next(p for p in curves['E-150M-08'] if p['step']==4400)
for cap in [base,shock['training']]:
    row=[fmt(cap,6,1e9)]
    for c in (1,.75,.5):
        chosen=best(within(k,'training',cap) for k in e_slots if profiles[k]['coverage']==c)
        row.append(ename(chosen))
    stress.append(row)
fill('E_SENSITIVITY',stress)
tot=[];diag=[]
for s in ('B','C','D','E','Total'):
    a=[v for v in curves.values() if s=='Total' or v[0]['stage']==s]
    name='E (150M)' if s=='E' else s
    def total(field):return sum(v[-1][field] for v in a)
    tot.append([name,len(a),fmt(total('step'),0),fmt(total('rounds'),0),sum(map(len,a)),fmt(total('tokens'),4,1e6),fmt(total('flops'),2,1e15),fmt(total('training'),2,1e9)])
    diag.append([name]+[fmt(total(f),3,u) for f,u in [('evaluation_flops',1e15),('diagnostic_flops',1e15),('monitoring',1e9),('socket',1e6)]])
fill('TOTALS',tot);fill('DIAGNOSTICS',diag)
sourcelinks=[]
for s,folder in [('B','stress_b_150m'),('C','stress_c_400m'),('D','stress_d'),('BCD','stress_study')]:
    for p in sorted((root/'original').glob(s+'-*.png')):
        f=p.name.split('-',1)[1];kind={'isoflops':'IsoFLOPs','isocommunication':'IsoCommunication','isotokens':'IsoTokens','holdout':'Paired holdout differences','qualification':'Stopping checkpoints','ratios':'Paired costs','isovalidation':'IsoValidationLoss and endpoint gaps'}[f[:-4]]
        path=folder+'/'+('' if s=='BCD' else 'plots/')+f
        sourcelinks.append(['B–D' if s=='BCD' else s,kind,f'[PNG](original/{p.name})',f'[GitHub](https://github.com/sooham/diloco_research/blob/{revision}/osp_gpu/reports/{path})'])
for title,filename,checksum in load('E-figures'):
    sourcelinks.append(['E · 150M',title,f'[PNG](original/E-{filename})',f'[GitHub](https://github.com/sooham/diloco_research/blob/{revision}/osp_gpu/reports/stress_e/150M/plots/{filename})'])
fill('ORIGINALS',sourcelinks)
assert '@@' not in template and '@TREE' not in template and '@BLOB' not in template
(root/'REPORT.md').write_text(template)
print('Markdown words including tables',len(template.split()))
