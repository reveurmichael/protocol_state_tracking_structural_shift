from pathlib import Path
import zipfile, json, hashlib, math, statistics, random
from collections import Counter, defaultdict
import numpy as np

import argparse
parser=argparse.ArgumentParser(description="Verify the real E2 archive and reproduce four primary bootstrap intervals.")
parser.add_argument("archive",type=Path,help="Original a5_e2_paper_materials.zip, with .zip.sha256 sidecar beside it")
parser.add_argument("--output-dir",type=Path,default=Path("e2_verification"),help="Destination for verified.json")
args=parser.parse_args()
ZIP=args.archive
OUT=args.output_dir
OUT.mkdir(parents=True,exist_ok=True)
def close(x,y):
    assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-11),(x,y)
def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def parse(s):
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate')
            d[k]=v
        return d
    try:
        p=json.loads(s,object_pairs_hook=unique,parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        return p if isinstance(p,dict) else {}
    except (ValueError,TypeError): return {}
def records_ok(r):
    return isinstance(r,list) and all(isinstance(i,dict) and set(i)=={'step','from','to'} and type(i['step']) is int and i['step']>0 and isinstance(i['from'],str) and i['from'] and isinstance(i['to'],str) and i['to'] for i in r)
def semantic(row,p):
    vals=[p[k] for k in ['is_valid','valid'] if k in p]
    guess=vals[0] if vals and all(type(v) is bool for v in vals) and len(set(vals))==1 else None
    rec=None
    if 'state_changes' in p:
        if records_ok(p['state_changes']): rec=p['state_changes']
    else:
        ts=[p[k] for k in ['trajectory','state_trajectory'] if k in p]
        if ts and all(isinstance(t,list) and len(t)>0 and all(isinstance(s,str) and s for s in t) for t in ts) and all(t==ts[0] for t in ts) and ts[0][0]==row['protocol']['initial_state']:
            rec=[{'step':i,'from':ts[0][i-1],'to':ts[0][i]} for i in range(1,len(ts[0]))]
    return guess,rec
def replay(row):
    protocol=row['protocol']; state=protocol['initial_state']; changes=[];invalid=None
    edges={(e['source'],e['event']):e['target'] for e in protocol['transitions']}
    assert len(edges)==len(protocol['transitions'])
    for i,event in enumerate(row['trace_events'],1):
        if (state,event) not in edges:
            invalid=i;break
        dest=edges[(state,event)];changes.append({'step':i,'from':state,'to':dest});state=dest
    assert canonical(row['label'])==canonical({'is_valid':invalid is None,'state_changes':changes,'first_invalid_step':invalid})

with zipfile.ZipFile(ZIP) as z:
    names=z.namelist(); ns=set(names); assert len(ns)==len(names)
    checksum=hashlib.sha256(ZIP.read_bytes()).hexdigest();assert checksum==ZIP.with_suffix('.zip.sha256').read_text().split()[0]
    manifest=z.read('SHA256SUMS.txt').decode().splitlines(); covered=set()
    for line in manifest:
        expected,name=line.split('  ',1);covered.add(name)
        assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
    assert covered==ns-{'SHA256SUMS.txt'}
    print('Integrity: all',len(manifest),'manifest members verified',flush=True)
    analysis=json.loads(z.read('sources/run/analysis.json'))
    config=json.loads(z.read('sources/run/run_config.json'))
    frozen=json.loads(z.read('sources/plan/plan.json'))
    plan=frozen['plan']
    assert analysis['config_hash']==config['config_hash']
    assert analysis['plan_hash']==config['configuration']['plan_hash']==frozen['plan_hash']
    assert hashlib.sha256(z.read('sources/plan/plan.json')).hexdigest()==config['configuration']['plan_file_sha256']
    assert hashlib.sha256(z.read('sources/plan/source_manifest.json')).hexdigest()==config['configuration']['source_manifest_sha256']
    assert analysis['bootstrap']==plan['primary_analysis']['bootstrap']
    assert len(analysis['protocol_order'])==192
    inputs={}
    for arm in ['lookup','history']:
        rows=[json.loads(l) for l in z.read(f'sources/data/confirmation/{arm}/inputs.jsonl').decode().splitlines()]
        inputs[arm]={r['trace_id']:r for r in rows}
        assert len(rows)==len(inputs[arm])==768
        assert sum(r['label']['is_valid'] for r in rows)==384
        for row in rows:replay(row)
        groups=defaultdict(list)
        for row in rows:groups[row['canonical_family_id']].append(row)
        assert set(groups)==set(analysis['protocol_order'])
        for group in groups.values():
            assert len(group)==4
            assert {r['rule_condition']+'_'+r['history_condition']:r['label']['is_valid'] for r in group}=={'A_h0':True,'A_h1':False,'B_h0':False,'B_h1':True}
        discovery=[json.loads(l) for l in z.read(f'sources/data/discovery/{arm}/inputs.jsonl').decode().splitlines()]
        assert len(discovery)==384
        assert set(r['canonical_family_id'] for r in discovery).isdisjoint(groups)
    samples=[n for n in names if n.startswith('sources/run/') and '/samples/' in n]
    assert len(samples)==18432
    conditions=[v['name'] for v in plan['conditions']]
    stats=[]; computed={}
    for seed in plan['models']:
        for arm in plan['arms']:
            for cond in conditions:
                prefix=f'sources/run/{seed}/{arm}/{cond}/'
                selected=[n for n in samples if n.startswith(prefix)]
                assert len(selected)==768
                rows=inputs[arm];counts=Counter();seen=set();groups=defaultdict(dict);bools=defaultdict(dict)
                for name in selected:
                    obj=json.loads(z.read(name));res=obj['result'];tid=obj['trace_id'];assert tid==res['trace_id'];assert tid not in seen;seen.add(tid)
                    assert obj['identity']=={'config_hash':config['config_hash'],'partition':'confirmation','model_id':seed,'arm':arm,'condition':cond}
                    row=rows[tid];p=parse(res['raw_prediction']);gold=row['label'];guess,rec=semantic(row,p)
                    counts['strict_EM']+=canonical(p)==canonical(gold)
                    counts['SemV']+=guess is not None and guess==gold['is_valid']
                    counts['SemR']+=rec is not None and canonical(rec)==canonical(gold['state_changes'])
                    counts['FR']+=gold['is_valid'] and guess is False
                    counts['FA']+=not gold['is_valid'] and guess is True
                    counts['unscored']+=guess is None
                    m=res['logp_true']-res['logp_false'];close(m,res['margin'])
                    cell=row['rule_condition']+'_'+row['history_condition'];family=row['canonical_family_id'];groups[family][cell]=m
                    t=res['candidate_details']['true,']['token_logps'];f=res['candidate_details']['false,']['token_logps']
                    assert math.isclose(sum(t),res['logp_true'],rel_tol=1e-6,abs_tol=1e-4)
                    assert math.isclose(sum(f),res['logp_false'],rel_tol=1e-6,abs_tol=1e-4)
                    bools[family][cell]=t[0]-f[0]
                assert seen==set(rows)
                D={g:(v['A_h0']-v['A_h1']+v['B_h1']-v['B_h0'])/2 for g,v in groups.items()}
                DB={g:(v['A_h0']-v['A_h1']+v['B_h1']-v['B_h0'])/2 for g,v in bools.items()}
                B=statistics.mean(sum(v.values())/4 for v in groups.values())
                m=analysis['metrics'][seed][arm][cond]
                close(counts['strict_EM']/768,m['strict_native']['complete_output_accuracy_all'])
                close(counts['SemV']/768,m['semantic_native']['validity_accuracy_all'])
                close(counts['SemR']/768,m['semantic_native']['state_record_accuracy_all'])
                for k,field in [('FR','false_rejection'),('FA','false_acceptance'),('unscored','validity_unscored')]:assert counts[k]==m['semantic_native']['counts'][field]
                close(statistics.mean(D.values()),m['diagnostic']['D_mean']);close(B,m['diagnostic']['B_mean'])
                computed[seed,arm,cond]=D
                stats.append({'seed':seed,'arm':arm,'condition':cond,**counts,'D':statistics.mean(D.values()),'B':B,'Boolean_D':statistics.mean(DB.values())})
                print(seed,arm,cond,dict(counts),flush=True)
    primary={}
    for seed in plan['models']:
        c=computed[seed,'lookup','clean'];t=computed[seed,'lookup','target_off']
        primary[seed+'_dependence']=[c[g]-t[g] for g in analysis['protocol_order']]
        primary[seed+'_excess_over_controls']=[c[g]-t[g]-statistics.mean(c[g]-computed[seed,'lookup',ctrl][g] for ctrl in conditions if ctrl.startswith('control')) for g in analysis['protocol_order']]
    # Frozen paired resampling, independently rebuilt from raw candidate margins.
    rng=random.Random(2026111102)
    draws=np.array([[rng.randrange(192) for j in range(192)] for b in range(20000)])
    for key,values in primary.items():
        close(statistics.mean(values),analysis['primary'][key]['mean'])
        boot=np.asarray(values)[draws].mean(axis=1)
        ci=np.quantile(boot,[.00625,.99375],method='linear')
        for actual,expected in zip(ci,analysis['primary'][key]['family_adjusted_interval_98_75']):close(actual,expected)
    report={'zip_sha256':checksum,'manifest_members_verified':len(manifest),'confirmation_samples':len(samples),'protocols':192,'input_rows_per_arm':768,'discovery_protocols':96,'raw_regenerated_metrics':stats,'primary_reproduced':analysis['primary'],'frozen_plan_created':frozen['created_at_utc'],'run_config_hash':config['config_hash'],'plan_hash':frozen['plan_hash'],'primary_bootstrap_rerun':True}
    (OUT/'verified.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ALL CHECKS PASSED; 24 conditions, 18432 raw predictions; four primary bootstrap intervals reproduced')
