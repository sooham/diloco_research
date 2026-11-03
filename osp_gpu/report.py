"""Local plots and tables; no target-quality or significance inference."""
from hashlib import sha256
import csv
import html
import json
from pathlib import Path
from .contract import write


def chart(path, series, xlabel):
    """Small standalone SVG, matching the repository's dependency-free plots."""
    values = [(x,y) for _, points in series for x,y in points]
    if not values: return
    xmax = max(x for x,y in values) or 1
    ymin, ymax = min(y for x,y in values), max(y for x,y in values)
    span = ymax-ymin or 1
    top, bottom = 55+20*len(series), 500
    colors = ['#1d4ed8','#d97706','#047857','#7c3aed','#db2777','#0891b2']
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="600" viewBox="0 0 900 600">',
            '<rect width="900" height="600" fill="white"/>',
            f'<path d="M80 {top}V{bottom}H850" fill="none" stroke="#333"/>',
            '<g font-family="sans-serif" font-size="14" fill="#222">',
            '<text x="15" y="590">Monitor loss (nats/target)</text>',
            f'<text x="320" y="560">{html.escape(xlabel)}</text>']
    for k in range(5):
        x = xmax*k/4; y = ymin+span*k/4
        body += [f'<text x="{80+770*k/4:.1f}" y="525">{x:.3g}</text>',
                 f'<text x="10" y="{bottom-(bottom-top)*k/4:.1f}">{y:.4f}</text>']
    for i,(name,points) in enumerate(series):
        color=colors[i%len(colors)]
        coords=' '.join(f'{80+770*x/xmax:.2f},{bottom-(bottom-top)*(y-ymin)/span:.2f}' for x,y in points)
        body += [f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>',
                 f'<text x="80" y="{25+i*20}" fill="{color}">{html.escape(name)}</text>']
    path.write_text('\n'.join(body+['</g></svg>']))


def analyze(root):
    root = Path(root); files = sorted(root.glob('*/report.json'))
    reports = [json.loads(p.read_text()) for p in files]
    ledger_path=root/'ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'attempts':{}}
    rows=[]
    for r in reports:
        entry=ledger['attempts'].get(r['id'],{})
        if r.get('stage') != 'fixture' and (entry.get('status') != 'complete' or
                                           not entry.get('sessions') or entry['sessions'][-1].get('exit_code') != 0):
            r['status']=entry.get('status','unverified'); r['accounting_complete']=False
        evaluations = r.get('evaluations',[])
        end = evaluations[-1] if evaluations else {}
        spec=r.get('spec',{}); budget=(spec.get('compute_schedule') or {}).get('budget')
        total=r.get('estimated_training_flops')
        rows.append({'id': r['id'], 'stage':r.get('stage','unknown'), 'status':r['status'], 'steps':r.get('steps'),
                     'monitor_loss':end.get('loss'), 'monitor_targets':end.get('target_count'),
                     'application_bytes':r.get('communication',{}).get('application_bytes'),
                     'training_tensor_payload_bytes':r.get('communication',{}).get('payload_by_category',{}).get('training_tensor'),
                     'estimated_training_flops':total, 'compute_budget_fraction':total/budget if total and budget else None,
                     'training_target_bytes':r.get('training_target_bytes'),
                     'elapsed_child_seconds':r.get('elapsed_child_seconds'),
                     'whole_job_seconds':ledger['attempts'].get(r['id'],{}).get('seconds'),
                     'estimated_monitor_flops':sum(e.get('estimated_evaluation_flops') or 0 for e in evaluations),
                     'accounting_complete':r.get('accounting_complete',False)})
    result={'designation':'Pilot curves only: one seed, no calibrated Q, no quality/savings pass claim.',
            'transport':'GPU compute with CPU-staged AF_UNIX peer application bytes; no wire/WAN/NCCL-bandwidth measurement.',
            'inputs':{str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in files}, 'rows':rows}
    write(root/'analysis.json',result)
    if rows:
        with (root/'summary.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    text=['# Pilot report', '', result['designation'], '', result['transport'], '',
          'Traffic is complete only for cleanly closed sessions. Failed reports retain lower bounds and cannot establish savings.', '',
          '| Run | Status | Steps | Monitor loss | Application bytes | Compute fraction |',
          '|---|---|---:|---:|---:|---:|']
    for r in rows:
        text.append('| '+' | '.join(str(r[k]) for k in ('id','status','steps','monitor_loss','application_bytes','compute_budget_fraction'))+' |')
    text += ['', 'Memory: per-process CUDA allocator peaks and RSS peaks are in each report; sampled aggregate RSS is in the supervisor ledger. RSS sums double-count shared pages and sampling misses transient peaks. CPU evaluator and monitoring time remain included.', '',
             'Peer tensor staging counts exclude hashing, checkpoint copies and validation synchronization. They are separate from application communication and must not be added to network bytes.']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
    axes=[('application_bytes','Application bytes sent'),('estimated_training_flops','Estimated training FLOPs'),
          ('training_target_bytes','Training target-byte exposures'),('elapsed_seconds','Elapsed child seconds')]
    # Keep fixture and pilot stages separate; never overlay unlike model sizes.
    for stage in sorted({r.get('stage','unknown') for r in reports}):
        for key,label in axes:
            series=[]
            for r in reports:
                if r.get('stage','unknown') != stage: continue
                points=[]
                for e in r.get('evaluations',[]):
                    x=e.get('communication',{}).get(key) if key=='application_bytes' else e.get(key)
                    if x is not None: points.append((x,e['loss']))
                if points:
                    state='complete bytes' if r.get('accounting_complete') else 'lower-bound bytes'
                    series.append((r['id']+' '+r['status']+'; '+state,points))
            chart(root/f'{stage}-loss-vs-{key}.svg',series,label)
    return result
