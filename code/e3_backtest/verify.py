from pathlib import Path
import json, hashlib, importlib.util, sys, collections
import numpy as np
import argparse, tarfile
parser = argparse.ArgumentParser(description="CPU-only reproduction of the archived E3 scores, paired transitions and protocol-bootstrap intervals. No inference or training.")
parser.add_argument('--archive', type=Path, default=Path(__file__).with_name('a5_e3_results.tar.gz'))
parser.add_argument('--output-dir', type=Path, default=Path.cwd()/'e3_audit_output')
parser.add_argument('--extracted-dir', type=Path, help='Optional existing extraction of the same archive; all archived manifests are still checked.')
args = parser.parse_args()
archive = args.archive.resolve()
archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
expected_sha = '8c9022cd8454290871ea90fb5a46e4ffa86667c15687ad6a17ce378bb93cccb5'
assert archive_sha == expected_sha, 'Archive differs from the verified E3 release'
T = args.output_dir.resolve()
T.mkdir(parents=True, exist_ok=True)
R = args.extracted_dir.resolve() if args.extracted_dir else T/'extracted_archive'
if not args.extracted_dir:
    R.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(R, filter='data')
B=R/'e3_original_backtest_v1'; P=R/'e3_original_prepare_uabxiq4q'
def rd(p): return json.loads(p.read_text(encoding='utf-8'))
def jl(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(o): return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
def load(name):
 s=importlib.util.spec_from_file_location(name,R/(name+'.py')); m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
strict=load('A5_E0_2b_score_audit');semantic=load('A5_E1_run_pilot_v2')
a=rd(B/'analysis.json');cfg=rd(B/'run_config.json');plan=rd(P/'plan.json');assert digest(cfg['configuration'])==cfg['config_hash'];assert digest(plan['plan'])==plan['plan_hash']
assert sha(archive) == archive_sha
assert sha(R/'A5_E3_run_original_backtest.py')==cfg['configuration']['script_sha256']
pre=R/'e3_original_preflight_6brnct9u';prechecks=0
for k,v in cfg['configuration']['preflight_files_sha256'].items():
 assert sha(pre/k)==v,k;prechecks+=1
rows=jl(P/'inputs.jsonl'); refs={x['trace_id']:x for x in jl(P/'references.jsonl')};ids=[x['trace_id'] for x in rows];assert len(ids)==len(set(ids))==1560;assert set(refs)==set(ids)
length=set(rd(P/'length_slice_ids.json'));assert len(length)==220;assert length <= {x['trace_id'] for x in rows if x['split']=='test_family_ood'}
metrics=['StrictEM','SemV','SemR','FR','FA','unscored_validity','unusable_records','correct_records_wrong_judgment','correct_records_unscored_judgment','first_invalid_step_accuracy_on_invalid','pair_complete_accuracy']
models=['seed44','seed46'];conditions=['clean','target_off']; splits=['test_id','test_family_ood','test_length_ood'];data={};checks=0;scored=0
for m in models:
 data[m]={}
 for c in conditions:
  d={};folder=B/m/c;complete=rd(folder/'complete.json'); assert complete['count']==1560
  assert complete['config_hash']==cfg['config_hash']
  for fname,expected in complete['files_sha256'].items():
   f=folder/'samples'/fname;assert sha(f)==expected;checks+=1;obj=rd(f);tid=obj['identity']['trace_id'];gold=refs[tid]['label'];raw=obj['result']['raw_prediction']
   assert obj['identity']['model_id']==m and obj['identity']['condition']==c and obj['identity']['config_hash']==cfg['config_hash']
   assert tid not in d
   first=gold['state_changes'][0]['from'] if gold['state_changes'] else 'S0'
   new={'strict':strict.score_one(gold,raw),'semantic':semantic.semantic_fields({'label':gold,'protocol':{'initial_state':first}},raw,strict)}
   assert new==obj['scores'],(m,c,tid,'scoring mismatch');scored+=1;d[tid]=obj
  assert set(d)==set(ids);data[m][c]=d
def flags(obj,gold):
 s=obj['scores']['strict'];v=obj['scores']['semantic'];g=gold['is_valid'];return [(s['complete_correct'],1),(v['validity_correct'],1),(v['records_correct'],1),(v['false_rejection'],g),(v['false_acceptance'],not g),(v['validity_unscored'],1),(v['records_unusable'],1),(v['records_correct'] and not v['validity_unscored'] and not v['validity_correct'],1),(v['records_correct'] and v['validity_unscored'],1),(s['invalid_step_correct'] and not g,not g)]
def arr(sub,d,complete=True):
 protocols=sorted(set(x['protocol_id'] for x in sub));index={p:i for i,p in enumerate(protocols)};z=np.zeros((len(protocols),11,2),dtype=np.int64);pairs=collections.defaultdict(list)
 for row in sub:
  tid=row['trace_id'];z[index[row['protocol_id']],:10]+=np.asarray(flags(d[tid],refs[tid]['label']),dtype=np.int64);pairs[(row['protocol_id'],row['pair_id'])].append(tid)
 for (proto,pair),tids in pairs.items():
  ok=len(tids)==2 and {refs[t]['label']['is_valid'] for t in tids}=={True,False}
  if complete: assert ok,(proto,pair)
  if ok:z[index[proto],10]+=(int(all(d[t]['scores']['strict']['complete_correct'] for t in tids)),1)
 return protocols,z
def points(z):
 s=z.sum(axis=0);return {m:{'numerator':int(s[j,0]),'denominator':int(s[j,1]),'percent':float(100*s[j,0]/s[j,1]) if s[j,1] else None} for j,m in enumerate(metrics)}
def state(o,m):
 s=o['scores'];return ('C' if s['strict']['complete_correct'] else 'U' if not s['strict']['typed_schema_valid'] else 'W') if m=='StrictEM' else ('C' if s['semantic']['validity_correct'] else 'U' if s['semantic']['validity_unscored'] else 'W') if m=='SemV' else ('C' if s['semantic']['records_correct'] else 'U' if s['semantic']['records_unusable'] else 'W')
maxerr=0;newresults={};slicechecks=0
for m in models:
 newresults[m]={}
 for si,split in enumerate(splits):
  sub=[r for r in rows if r['trace_id'] in length] if split=='test_length_ood' else [r for r in rows if r['split']==split];old=a['results'][m][split];protocols,c=arr(sub,data[m]['clean']);protocols2,o=arr(sub,data[m]['target_off']);assert protocols==protocols2;assert len(protocols)==old['protocols'];assert len(sub)==old['count']
  cp=points(c);op=points(o);assert cp==old['clean'];assert op==old['target_off']
  rng=np.random.default_rng(2026111203+si);draws=[]
  for i in range(0,20000,256):
   ix=rng.integers(0,len(protocols),size=(min(256,20000-i),len(protocols)));cs=c[ix].sum(axis=1);os=o[ix].sum(axis=1);assert np.all(cs[:,:,1]>0) and np.all(os[:,:,1]>0);draws.append(100*(os[:,:,0]/os[:,:,1]-cs[:,:,0]/cs[:,:,1]))
  ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0);delta={}
  for j,metric in enumerate(metrics):
   delta[metric]={'delta_pp':op[metric]['percent']-cp[metric]['percent'],'interval_95_pp':ci[:,j].tolist()};err=max(abs(x-y) for x,y in zip(ci[:,j],old['deltas'][metric]['interval_95_pp']));maxerr=max(maxerr,float(err));assert err<1e-10
  trans={}
  for metric in metrics[:3]:
   ct=collections.Counter(state(data[m]['clean'][r['trace_id']],metric)+'->'+state(data[m]['target_off'][r['trace_id']],metric) for r in sub);assert dict(ct)==old['transitions'][metric]['all_transitions'];trans[metric]=dict(ct)
  historical={r['trace_id']:r for r in jl(P/(m+'_'+split+'_historical_audit.jsonl'))};matches=sum(data[m]['clean'][r['trace_id']]['result']['raw_prediction']==historical[r['trace_id']]['raw_prediction'] for r in sub);assert matches==len(sub)==old['historical_clean_raw_matches']
  for condition in conditions:assert sum(data[m][condition][r['trace_id']]['result']['hit_max_new_tokens'] for r in sub)==0
  newresults[m][split]={'count':len(sub),'protocols':len(protocols),'clean':cp,'target_off':op,'deltas':delta,'transitions':trans,'historical_clean_raw_matches':matches}
  if split!='test_length_ood':
   groups=collections.defaultdict(list)
   for row in sub:
    ref=refs[row['trace_id']];meta=cfg['configuration']['metadata'][row['trace_id']];assert ref['trace_length']==meta['trace_length'] and ref['contains_ACK']==meta['contains_ACK'];groups['trace_length='+str(meta['trace_length'])].append(row)
    if ref['label']['is_valid']:
     groups['gold_valid_ACK='+str(meta['contains_ACK'])].append(row);groups['gold_valid_self_loops='+str(meta['valid_self_loops'])].append(row)
   for key,group in groups.items():
    saved=a['descriptive_slices'][m][split][key];assert saved['count']==len(group)
    for condition in conditions:assert points(arr(group,data[m][condition],False)[1])==saved[condition];slicechecks+=1
  print(m,split,'verified',len(sub),'protocols',len(protocols),flush=True)
candidates={}
for m,split in [('seed44','test_family_ood'),('seed46','test_length_ood')]:
 sub=[r for r in rows if r['trace_id'] in length] if split=='test_length_ood' else [r for r in rows if r['split']==split and refs[r['trace_id']]['label']['is_valid']]
 sel=[]
 for row in sub:
  tid=row['trace_id'];c=data[m]['clean'][tid]['scores']['semantic'];o=data[m]['target_off'][tid]['scores']['semantic']
  ok=c['records_correct'] and o['records_correct'] and c['validity_correct'] and not o['validity_correct'] if m=='seed44' else c['validity_correct'] and o['validity_correct'] and c['records_correct'] and not o['records_correct']
  if ok:sel.append(tid)
 candidates[m]={'count':len(sel),'first':sorted(sel)[0]}
assert candidates['seed44']=={'count':76,'first':'v2_p_0006_pair_002_valid'};assert candidates['seed46']=={'count':21,'first':'v2_p_0027_pair_004_invalid'}
report={'status':'PASS','archive_sha256':archive_sha,'config_hash':cfg['config_hash'],'plan_hash':plan['plan_hash'],'raw_outputs_rescored':scored,'sample_file_hashes_verified':checks,'preflight_file_hashes_verified':prechecks,'bootstrap_replicates_per_model_split':20000,'bootstrapped_metrics':66,'maximum_interval_reproduction_error_pp':maxerr,'descriptive_condition_slice_checks':slicechecks,'selected_cases':candidates,'source_metric_mismatch':False,'caveats':['Length is nested in Family and derived without inference.','Definitions.slices metadata describes Length as point only, but frozen analyzer actually computes its reproducible exploratory protocol-paired 95 percent intervals.','No E3 module controls; only two fixed checkpoints; previously studied inputs; not independent confirmation.','E2 D clean-minus-off and E3 percentage point off-minus-clean have opposite direction and distinct units.','Cannot infer checkpoint/split differences from significance versus non-significance.','SemR uses frozen compatibility scoring; do not call it internal field consistency.']}
(T/'verified.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(T/'e3_verified_data.json').write_text(json.dumps({'verification':report,'results':newresults,'descriptive_slices':a['descriptive_slices']},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
