"""Frozen N1 native-output analysis. CPU only; never performs model generation.

Imported by the bound N1 controller. Every output is rescored from raw text.
All 7680 outputs must exist before analysis; malformed output remains a failure.
Primary StrictEM inference uses the exact N1.4 kernel; secondary 95% intervals
are descriptive, use identical protocol-stratified resamples, and remain separate.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import time

MODELS=('seed44','seed46')
CONDITIONS=('clean','target_off','control_L12_off','control_L15_off','control_L16_off')
OFF=CONDITIONS[1:]
PRIMARY_IDS={m+'_'+k for m in MODELS for k in ('target_minus_clean','target_minus_control_mean')}
SLICES=('all','length4','length8')
STATES=('C','W','U')
PLAN_HASH='afd79325c9d79fe3420ff782508d8216fd19652d3ff24321e0a07dfacef0fd73'
METRICS=('StrictEM','SemV','SemR','SemJ','FR','FA','first_invalid_step_accuracy_on_invalid',
         'json_syntax','typed_schema','internal_consistency','unscored_validity','unusable_records',
         'correct_records_wrong_judgment','correct_records_unscored_judgment',
         'wrong_records_correct_judgment','unusable_records_correct_judgment',
         'token_limit_hits','pair_complete_accuracy')

def need(ok,message):
    if not ok: raise ValueError(message)

def stable(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()
def write_json(p,x):
    p=Path(p); tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); tmp.replace(p)
def write_jsonl(p,x):
    p=Path(p); tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for row in x: f.write(stable(row)+'\n')
    tmp.replace(p)

def rate(n,d):
    return {'numerator':int(n),'denominator':int(d),'percent':100*int(n)/int(d) if d else None}

def score_raw(ref,raw,helpers):
    need(isinstance(raw,str),'Raw prediction must be text, including empty malformed text')
    strict=helpers['strict'].score_one(ref['gold'],raw)
    semantic=helpers['old'].semantic_fields({'label':ref['gold'],'protocol':{'initial_state':ref['initial_state']}},raw,helpers['strict'])
    return {'strict':strict,'semantic':semantic}

def state(scores,metric):
    s,t=scores['strict'],scores['semantic']
    if metric=='StrictEM': return 'C' if s['complete_correct'] else 'U' if not s['typed_schema_valid'] else 'W'
    if metric=='SemV': return 'C' if t['validity_correct'] else 'U' if t['validity_unscored'] else 'W'
    if metric=='SemR': return 'C' if t['records_correct'] else 'U' if t['records_unusable'] else 'W'
    raise ValueError('Unknown transition metric '+metric)

def flags(scores,gold,hit):
    s,t=scores['strict'],scores['semantic']; valid=gold['is_valid']
    rc=state(scores,'SemR'); jc=state(scores,'SemV')
    return {'StrictEM':(s['complete_correct'],1),'SemV':(t['validity_correct'],1),
            'SemR':(t['records_correct'],1),'SemJ':(t['joint_correct'],1),
            'FR':(t['false_rejection'],int(valid)),'FA':(t['false_acceptance'],int(not valid)),
            'first_invalid_step_accuracy_on_invalid':(s['invalid_step_correct'] and not valid,int(not valid)),
            'json_syntax':(s['json_syntax_valid'],1),'typed_schema':(s['typed_schema_valid'],1),
            'internal_consistency':(s['internally_consistent'],1),
            'unscored_validity':(t['validity_unscored'],1),'unusable_records':(t['records_unusable'],1),
            'correct_records_wrong_judgment':(rc=='C' and jc=='W',1),
            'correct_records_unscored_judgment':(rc=='C' and jc=='U',1),
            'wrong_records_correct_judgment':(rc=='W' and jc=='C',1),
            'unusable_records_correct_judgment':(rc=='U' and jc=='C',1),'token_limit_hits':(hit,1)}

def generation_checked(result,config_hash=None):
    need(isinstance(result,dict) and isinstance(result.get('raw_prediction'),str),'Missing raw prediction')
    if config_hash is not None and 'config_hash' in result:
        need(result['config_hash']==config_hash,'Result config hash differs')
    g=result.get('generation'); need(isinstance(g,dict),'Missing generation metadata')
    need(g.get('raw_prediction')==result['raw_prediction'],'Raw/generation text disagreement')
    ids=g.get('new_tokens'); need(isinstance(ids,list) and 0<len(ids)<=256 and all(type(x) is int and x>=0 for x in ids),'Invalid generated token IDs')
    need(type(g.get('token_count')) is int and g['token_count']==len(ids),'Token count mismatch')
    need(type(g.get('hit_max_new_tokens')) is bool and g['hit_max_new_tokens']==(len(ids)>=256),'Budget-hit mismatch')
    need(type(g.get('seconds')) in (int,float) and math.isfinite(g['seconds']) and g['seconds']>=0,'Invalid generation time')
    return g

def validate_coverage(ctx,result_map):
    p=ctx['plan']; need(digest(p)==PLAN_HASH,'Analyzer requires the exact frozen N1.4 plan')
    need(p['models']==list(MODELS) and [c['name'] for c in p['conditions']]==list(CONDITIONS),'Checkpoint/condition plan drift')
    need(p['statistics']['draws']==50000 and p['statistics']['seed']==2026111904,'Bootstrap plan drift')
    need({c['id'] for c in p['primary']['contrasts']}==PRIMARY_IDS,'Primary family changed')
    need(set(result_map)==set(MODELS),'Missing or extra model outputs')
    inputs=ctx['inputs']; refs=ctx['refs']; groups=ctx['groups']; tids=[r['trace_id'] for r in inputs]
    need(len(tids)==len(set(tids))==768 and set(refs)==set(tids),'Input/reference coverage mismatch')
    need(len(groups)==96 and len({g['protocol_id'] for g in groups})==96,'Expected 96 unique protocols')
    need(Counter(g['stratum'] for g in groups).values() and sorted(Counter(g['stratum'] for g in groups).values())==[32,32,32],'Expected three fixed strata')
    covered=[]; pair_groups=defaultdict(list)
    for group in groups:
        gi=group['trace_ids']; pid=group['protocol_id']; need(len(gi)==8 and len(set(gi))==8,'Incomplete protocol group')
        need(all(t in refs and refs[t]['protocol_id']==pid for t in gi),'Cross-protocol group mapping')
        covered+=gi
        for length in (4,8):
            rr=[refs[t] for t in gi if refs[t]['actual_length']==length]
            need(len(rr)==4 and sum(r['gold']['is_valid'] for r in rr)==2,'Unbalanced protocol length cells')
    need(len(covered)==len(set(covered))==768 and set(covered)==set(tids),'Group coverage duplicated or missing')
    for r in inputs:
        ref=refs[r['trace_id']]
        need([m['role'] for m in r['messages']]==['system','user'],'Reference leaked into input messages')
        for k in ('trace_id','protocol_id','pair_id','actual_length','source_group'):
            need(r[k]==ref[k],'Input/reference metadata mismatch '+k)
        need(type(ref['gold']['is_valid']) is bool,'Nonboolean gold')
        pair_groups[ref['pair_id']].append(ref)
    need(len(pair_groups)==384,'Expected 384 pairs')
    for pair in pair_groups.values():
        need(len(pair)==2 and {r['gold']['is_valid'] for r in pair}=={True,False},'Pair validity members incomplete')
        need(len({(r['protocol_id'],r['actual_length']) for r in pair})==1,'Pair crosses protocol or length')
    for m in MODELS:
        need(set(result_map[m])==set(CONDITIONS),'Missing/extra conditions for '+m)
        for c in CONDITIONS:
            need(set(result_map[m][c])==set(tids),'Missing/extra outputs for '+m+'/'+c)
            for tid,result in result_map[m][c].items():
                if 'trace_id' in result: need(result['trace_id']==tid,'Saved trace identity differs')
                generation_checked(result,ctx['config_hash'])
    return sorted(groups,key=lambda g:g['protocol_id'])

def aggregate_group(refs,scores,results):
    """Group fixed denominators; returns sufficient statistics, not rounded rates."""
    need(refs,'Empty group')
    totals={k:[0,0] for k in METRICS}; pairs=defaultdict(list)
    for r in refs:
        tid=r['trace_id']; f=flags(scores[tid],r['gold'],results[tid]['generation']['hit_max_new_tokens'])
        for k,(n,d) in f.items(): totals[k][0]+=int(n); totals[k][1]+=int(d)
        pairs[r['pair_id']].append(tid)
    for ts in pairs.values():
        need(len(ts)==2,'Incomplete pair in group aggregation')
        totals['pair_complete_accuracy'][0]+=int(all(scores[t]['strict']['complete_correct'] for t in ts))
        totals['pair_complete_accuracy'][1]+=1
    need(all(d>0 and 0<=n<=d for n,d in totals.values()),'Invalid fixed denominator')
    return totals

def condition_summary(refs,scores,results,groups,slice_name):
    import numpy as np
    selected={tid:r for tid,r in refs.items() if slice_name=='all' or r['actual_length']==int(slice_name[-1])}
    vectors={k:[] for k in METRICS}; totals={k:[0,0] for k in METRICS}; group_counts={}
    for group in groups:
        rr=[selected[t] for t in group['trace_ids'] if t in selected]
        counts=aggregate_group(rr,scores,results); group_counts[group['protocol_id']]=counts
        for k,(n,d) in counts.items(): vectors[k].append(n/d); totals[k][0]+=n; totals[k][1]+=d
    # N1 is exactly balanced within every protocol and slice. Assert rather than
    # silently confuse mean protocol rates with pooled sample rates.
    for k in METRICS:
        need(len({c[k][1] for c in group_counts.values()})==1,'Unequal protocol denominator for '+k)
        need(abs(float(np.mean(vectors[k]))-totals[k][0]/totals[k][1])<1e-12,'Protocol/pooled estimator mismatch')
    joint={}; gold_split={}
    for subset in ('all','valid','invalid'):
        rr=[r for r in selected.values() if subset=='all' or r['gold']['is_valid']==(subset=='valid')]
        cc=Counter(state(scores[r['trace_id']],'SemR')+'/'+state(scores[r['trace_id']],'SemV') for r in rr)
        table={a+'/'+b:rate(cc[a+'/'+b],len(rr)) for a in STATES for b in STATES}
        if subset=='all': joint=table
        else: gold_split[subset]=table
    conditional={}
    for record_state in STATES:
        den=sum(v['numerator'] for k,v in joint.items() if k.startswith(record_state+'/'))
        conditional[record_state]={j:rate(joint[record_state+'/'+j]['numerator'],den) for j in STATES}
    return {'count':len(selected),'protocols':len(groups),'metrics':{k:rate(*v) for k,v in totals.items()},
            'record_judgment_joint_all_denominator':joint,'joint_by_gold':gold_split,
            'judgment_conditional_on_record_state':conditional,
            'mean_generated_tokens':sum(results[t]['generation']['token_count'] for t in selected)/len(selected),
            'mean_generation_seconds':sum(results[t]['generation']['seconds'] for t in selected)/len(selected),
            'protocol_sufficient_statistics':group_counts},vectors

def transition_summary(refs,clean,off,slice_name):
    tids=[t for t,r in refs.items() if slice_name=='all' or r['actual_length']==int(slice_name[-1])]
    out={}
    for metric in ('StrictEM','SemV','SemR'):
        counts=Counter(state(clean[t],metric)+'->'+state(off[t],metric) for t in tids)
        out[metric]={'count':len(tids),'all_transitions':{a+'->'+b:counts[a+'->'+b] for a in STATES for b in STATES},
                     'correct_to_wrong':counts['C->W'],'wrong_to_correct':counts['W->C'],
                     'unscored_to_correct':counts['U->C'],'correct_to_unscored':counts['C->U'],
                     'definition':'C=correct, W=usable wrong, U=unusable/unscored; strict U uses typed-schema failure'}
    return out

def secondary_vectors(vectors):
    """Every feature is protocol-paired. No outcome-based feature selection."""
    import numpy as np
    out={}; meanings={}; deltas={}
    def add(name,value,definition):
        need(name not in out,'Duplicate contrast'); out[name]=np.asarray(value,dtype=np.float64); meanings[name]=definition
    for m in MODELS:
        deltas[m]={}
        for c in OFF:
            deltas[m][c]={}
            for sl in SLICES:
                d={k:np.asarray(vectors[m][c][sl][k])-np.asarray(vectors[m]['clean'][sl][k]) for k in METRICS}
                deltas[m][c][sl]=d
                for k in METRICS: add('/'.join((m,c,sl,k)),d[k],c+' minus clean, '+k+', '+sl)
                add('/'.join((m,c,sl,'record_minus_validity_gap')),d['SemR']-d['SemV'],'Delta SemR minus delta SemV; '+c+' versus clean; '+sl)
            for k in METRICS:
                add('/'.join((m,c,'length_interaction',k)),deltas[m][c]['length8'][k]-deltas[m][c]['length4'][k],
                    'Intervention effect length8 minus length4; paired protocol, not pure length causation')
        for sl in SLICES:
            for k in METRICS:
                ex=np.asarray(vectors[m]['target_off'][sl][k])-sum(np.asarray(vectors[m][c][sl][k]) for c in CONDITIONS[2:])/3
                add('/'.join((m,'target_minus_control_mean',sl,k)),ex,'Target minus fixed equal-weight three-control mean; '+sl)
    for c in OFF:
        for sl in SLICES:
            for k in METRICS:
                add('/'.join(('fixed_checkpoint_difference',c,sl,k)),deltas['seed46'][c][sl][k]-deltas['seed44'][c][sl][k],
                    'seed46 effect minus seed44 effect on identical protocols; fixed checkpoints only')
            add('/'.join(('fixed_checkpoint_difference',c,sl,'record_minus_validity_gap')),
                (deltas['seed46'][c][sl]['SemR']-deltas['seed46'][c][sl]['SemV'])-(deltas['seed44'][c][sl]['SemR']-deltas['seed44'][c][sl]['SemV']),
                'Difference between fixed checkpoints in the record-validity intervention gap')
    # Fixed-checkpoint difference in target specificity is also prespecified.
    for sl in SLICES:
        for k in METRICS:
            a=out['seed46/target_minus_control_mean/'+sl+'/'+k]; b=out['seed44/target_minus_control_mean/'+sl+'/'+k]
            add('/'.join(('fixed_checkpoint_difference','target_minus_control_mean',sl,k)),a-b,
                'seed46 excess over controls minus seed44 excess over controls')
    return out,meanings

def secondary_intervals(vectors,strata,draws,seed):
    """Reuse exactly N1.4's sequence of protocol draws; 95% descriptive only.
    Multiplicity is NOT corrected for these secondary features. Count-weight
    matrix multiplication avoids allocating draws x protocols x all metrics.
    """
    import numpy as np
    names=sorted(vectors); n=len(strata)
    need(names and n and all(len(vectors[k])==n for k in names),'Secondary vector pairing failure')
    x=np.asarray([vectors[k] for k in names],dtype=np.float64).T; need(np.isfinite(x).all(),'Nonfinite secondary values')
    members=[np.asarray([i for i,s in enumerate(strata) if s==name]) for name in sorted(set(strata))]
    rng=np.random.default_rng(seed); boot=np.empty((draws,len(names)),dtype=np.float64)
    for start in range(0,draws,500):
        size=min(500,draws-start)
        ids=np.concatenate([g[rng.integers(0,len(g),size=(size,len(g)))] for g in members],axis=1)
        weights=np.asarray([np.bincount(row,minlength=n) for row in ids],dtype=np.float64)/n
        boot[start:start+size]=weights@x
    q=np.quantile(boot,[.025,.975],axis=0,method='linear')
    return {k:{'delta_pp':float(100*x[:,j].mean()),'interval_95_pp':[float(100*q[0,j]),float(100*q[1,j])],
               'descriptive_only':True} for j,k in enumerate(names)}

def analyze(ctx,result_map):
    started=time.monotonic(); groups=validate_coverage(ctx,result_map)
    helpers=ctx['helpers']; freeze=helpers['freeze']; refs=ctx['refs']; out=Path(ctx['out'])
    tests=self_tests(helpers); print(f"N1 analyzer self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    scores={}; scored=[]; cases=[]; vectors={}; summaries={}; transitions={}
    for m in MODELS:
        scores[m]={}; summaries[m]={}; vectors[m]={}; transitions[m]={}
        for c in CONDITIONS:
            scores[m][c]={}; summaries[m][c]={}; vectors[m][c]={}
            for tid in sorted(refs):
                result=result_map[m][c][tid]; s=score_raw(refs[tid],result['raw_prediction'],helpers); scores[m][c][tid]=s
                scored.append({'model':m,'condition':c,'trace_id':tid,'protocol_id':refs[tid]['protocol_id'],
                               'pair_id':refs[tid]['pair_id'],'actual_length':refs[tid]['actual_length'],
                               'raw_prediction':result['raw_prediction'],'scores':s,
                               'token_limit_hit':result['generation']['hit_max_new_tokens'],
                               'token_count':result['generation']['token_count']})
            for sl in SLICES:
                summaries[m][c][sl],vectors[m][c][sl]=condition_summary(refs,scores[m][c],result_map[m][c],groups,sl)
            print('Rescored '+m+'/'+c+': 768/768',flush=True)
        for c in OFF:
            transitions[m][c]={sl:transition_summary(refs,scores[m]['clean'],scores[m][c],sl) for sl in SLICES}
        for tid in sorted(refs):
            raw={c:result_map[m][c][tid]['raw_prediction'] for c in CONDITIONS}
            error=any(not scores[m][c][tid]['strict']['complete_correct'] for c in CONDITIONS)
            changed=len(set(raw.values()))>1
            if error or changed:
                cases.append({'model':m,'trace_id':tid,'protocol_id':refs[tid]['protocol_id'],'pair_id':refs[tid]['pair_id'],
                              'actual_length':refs[tid]['actual_length'],'reference':refs[tid],
                              'any_incomplete_output':error,'raw_output_changed':changed,
                              'conditions':{c:{'raw_prediction':raw[c],'scores':scores[m][c][tid]} for c in CONDITIONS}})
    primary_scores={m:{c:vectors[m][c]['all']['StrictEM'] for c in CONDITIONS} for m in MODELS}
    primary_vec=freeze.primary_vectors(primary_scores); need(set(primary_vec)==PRIMARY_IDS,'Primary vector ID mismatch')
    strata=[g['stratum'] for g in groups]; stats=ctx['plan']['statistics']
    print('Computing four frozen primary protocol-stratified intervals ...',flush=True)
    native=freeze.paired_intervals(primary_vec,strata,draws=stats['draws'],seed=stats['seed'])
    primary={k:{'delta_pp':100*v['mean'],'interval_98_75_pp':[100*v['lower'],100*v['upper']],
                'negative_interval':v['upper']<0,'positive_interval':v['lower']>0,
                'protocol_effects_fraction':primary_vec[k],'interval_level':.9875,'family_size':4} for k,v in native.items()}
    print('Computing descriptive secondary intervals with the same protocol draws ...',flush=True)
    secvec,meanings=secondary_vectors(vectors); secondary=secondary_intervals(secvec,strata,stats['draws'],stats['seed'])
    for k,v in secondary.items(): v['definition']=meanings[k]
    synthetic=ctx.get('config',{}).get('synthetic_only',False) is True
    report={'status':'SYNTHETIC_TEST_ONLY' if synthetic else 'N1_FORMAL_GENERATION_ANALYZED',
            'synthetic_only':synthetic,'plan_hash':PLAN_HASH,'config_hash':ctx['config_hash'],
            'self_tests':tests,'complete_outputs':7680,'independent_protocol_units':96,
            'checkpoint_count':2,'scope':'Two fixed checkpoints; audited structural-extension distribution; declared source pool only',
            'primary':primary,'primary_direction_consistency':{
                'target_harms_both_fixed_checkpoints':all(primary[m+'_target_minus_clean']['negative_interval'] for m in MODELS),
                'target_more_harmful_than_control_mean_in_both':all(primary[m+'_target_minus_control_mean']['negative_interval'] for m in MODELS)},
            'conditions':summaries,'secondary_paired_intervals':secondary,'paired_transitions':transitions,
            'groups_in_bootstrap_order':groups,'statistics':stats,
            'scoring_definitions':{'StrictEM':'strict.complete_correct','SemV':'semantic.validity_correct','SemR':'semantic.records_correct',
                 'SemJ':'semantic.joint_correct; not necessarily StrictEM','pair_complete_accuracy':'Both valid-invalid members StrictEM correct',
                 'FR_FA':'All gold-valid / gold-invalid denominators; unscored predictions reported separately',
                 'invalid_step':'strict.invalid_step_correct on ALL gold-invalid inputs',
                 'record_judgment':'Semantic C/W/U; record correct plus judgment wrong excludes U',
                 'StrictEM_transition_U':'typed_schema_valid=False; a usable wrong output remains W',
                 'condition_direction':'off minus clean; target specificity = target minus fixed equal-weight three-control mean'},
            'limitations':['Four primary 98.75% percentile intervals, approximate Bonferroni coverage; secondary 95% intervals descriptive only',
                 'Length paths/events/mutation positions differ; not pure length causation',
                 'Both checkpoints are fixed; no training-run population claim',
                 'No effect estimate is withheld based on its sign; no post-result expansion',
                 'No nonsignificance-as-equivalence claim; zero-width intervals not population guarantees',
                 'D and Q4 are not defined for N1 valid-invalid pairs; not computed'],
            'files':{'scored_outputs':'scored_outputs.jsonl','cases':'changed_and_error_cases.jsonl'},
            'elapsed_cpu_seconds':round(time.monotonic()-started,3)}
    out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'scored_outputs.jsonl',scored); write_jsonl(out/'changed_and_error_cases.jsonl',cases)
    write_json(out/'analysis.json',report)
    lines=['=== SYNTHETIC TEST ONLY: NOT MODEL RESULTS ===' if synthetic else '=== N1 STRUCTURAL-EXTENSION CONFIRMATION ===',
           'Complete: 2 fixed checkpoints x 5 conditions x 768 inputs = 7680 outputs.',
           '96 protocol units; 3 fixed allocation strata x 32; paired lengths 4/8.',
           'Primary: off-clean and target-minus-fixed-control-mean, StrictEM in percentage points.',
           'Four adjusted 98.75% protocol-stratified percentile intervals; approximate coverage.']
    for k,v in primary.items():
        a,b=v['interval_98_75_pp']; lines.append(f"{k}: {v['delta_pp']:+.4f} [{a:+.4f}, {b:+.4f}] pp")
    lines+=['--- All conditions (percent; FR/FA counts retain own denominators) ---','model condition StrictEM SemV SemR FR FA']
    for m in MODELS:
        for c in CONDITIONS:
            z=summaries[m][c]['all']['metrics']; a=z['FR']; b=z['FA']
            lines.append(f"{m} {c} {z['StrictEM']['percent']:.2f} {z['SemV']['percent']:.2f} {z['SemR']['percent']:.2f} {a['numerator']}/{a['denominator']} {b['numerator']}/{b['denominator']}")
    lines+=['--- Secondary direct record-validity gap, target_off-clean (descriptive 95%) ---']
    for m in MODELS:
        q=secondary[m+'/target_off/all/record_minus_validity_gap']; a,b=q['interval_95_pp']
        lines.append(f"{m}: delta_SemR - delta_SemV = {q['delta_pp']:+.4f} [{a:+.4f}, {b:+.4f}] pp")
    lines+=['Malformed/unscorable outputs and budget hits retained. No D/Q4.',
            'Full joint errors, length conditions, transitions and descriptive comparisons: analysis.json',
            'Scope: two fixed checkpoints; structural-extension distribution; no universal mechanism or pure-length claim.',
            report['status'],'Saved: '+str(out/'analysis.json')]
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'+'\n'.join(lines),flush=True)
    return report

def self_tests(helpers):
    names=[]
    def check(name,ok): need(ok,'Analyzer self-test failed: '+name); names.append(name)
    def reject(name,fn):
        try: fn()
        except (ValueError,KeyError,TypeError): check(name,True)
        else: check(name,False)
    valid={'is_valid':True,'state_changes':[{'step':1,'from':'A','to':'B'}],'first_invalid_step':None}
    invalid={'is_valid':False,'state_changes':[],'first_invalid_step':1}
    refs={'v':{'trace_id':'v','protocol_id':'p','pair_id':'pair','actual_length':4,'initial_state':'A','gold':valid},
          'i':{'trace_id':'i','protocol_id':'p','pair_id':'pair','actual_length':4,'initial_state':'A','gold':invalid}}
    def score(raw,which='v'): return score_raw(refs[which],raw,helpers)
    exact=score(stable(valid)); empty=score('broken JSON')
    wrong=copy.deepcopy(valid); wrong['is_valid']=False; wrong['first_invalid_step']=2
    rw=score(stable(wrong)); ju=score(stable({'state_changes':valid['state_changes']}))
    bad_records=copy.deepcopy(valid); bad_records['state_changes']=[]; rwrong=score(stable(bad_records))
    check('correct_complete',exact['strict']['complete_correct'])
    check('malformed_is_U',state(empty,'StrictEM')==state(empty,'SemV')==state(empty,'SemR')=='U')
    check('correct_record_wrong_judgment',flags(rw,valid,False)['correct_records_wrong_judgment']==(True,1))
    check('correct_record_unscored_separate',flags(ju,valid,False)['correct_records_unscored_judgment']==(True,1) and not flags(ju,valid,False)['correct_records_wrong_judgment'][0])
    check('wrong_records_correct_judgment',flags(rwrong,valid,False)['wrong_records_correct_judgment']==(True,1))
    first=score(stable(invalid),'i'); check('empty_invalid_prefix_correct',first['strict']['complete_correct'] and first['semantic']['records_correct'])
    alias=score(stable({'valid':True,'trajectory':['A','B']}))
    check('semantic_alias_not_strict',alias['semantic']['joint_correct'] and not alias['strict']['complete_correct'])
    conflicting=score(stable({'valid':False,'is_valid':True,'state_changes':valid['state_changes']}))
    check('conflicting_alias_unscored',conflicting['semantic']['validity_unscored'])
    duplicate=score('{"is_valid":true,"is_valid":false}')
    check('duplicate_keys_no_credit',duplicate['semantic']['validity_unscored'] and not duplicate['strict']['complete_correct'])
    first_wrong=copy.deepcopy(invalid); first_wrong['first_invalid_step']=2; both=score(stable(first_wrong),'i')
    check('SemJ_does_not_replace_StrictEM',both['semantic']['joint_correct'] and not both['strict']['complete_correct'])
    def result(raw,hit=False):
        ids=[1]*256 if hit else [1]
        return {'raw_prediction':raw,'generation':{'raw_prediction':raw,'new_tokens':ids,'token_count':len(ids),'hit_max_new_tokens':hit,'seconds':0.1}}
    outputs={'v':result('broken JSON'),'i':result(stable(invalid))}; ss={'v':empty,'i':first}
    totals=aggregate_group(list(refs.values()),ss,outputs)
    check('all_input_failure_denominator',totals['StrictEM']==[1,2] and totals['SemV']==[1,2])
    check('unscored_not_false_rejection',totals['FR']==[0,1] and totals['unscored_validity']==[1,2])
    check('pair_requires_both_members',totals['pair_complete_accuracy']==[0,1])
    check('invalid_step_denominator',totals['first_invalid_step_accuracy_on_invalid']==[1,1])
    reject('incomplete_pair_rejected',lambda:aggregate_group([refs['v']],ss,outputs))
    tr=transition_summary(refs,{'v':exact,'i':first},ss,'all')
    check('C_to_U_not_C_to_W',tr['SemV']['correct_to_unscored']==1 and tr['SemV']['correct_to_wrong']==0)
    check('transition_fixed_nine_cells',len(tr['SemV']['all_transitions'])==9 and sum(tr['SemV']['all_transitions'].values())==2)
    generation_checked(result('')); check('empty_raw_is_generation_not_missing',True)
    generation_checked(result('x',True)); check('budget_hit_retained',True)
    for case in ('missing_generation','wrong_raw','wrong_count','wrong_hit','empty_ids','negative_seconds'):
        bad=result('x')
        if case=='missing_generation': del bad['generation']
        elif case=='wrong_raw': bad['generation']['raw_prediction']='y'
        elif case=='wrong_count': bad['generation']['token_count']=9
        elif case=='wrong_hit': bad['generation']['hit_max_new_tokens']=True
        elif case=='empty_ids': bad['generation']['new_tokens']=[]
        else: bad['generation']['seconds']=-1
        reject('reject_'+case,lambda bad=bad:generation_checked(bad))
    import numpy as np
    vals={'a':[.5,0,0,.5,.5,1],'b':[-.5,0,0,-.5,-.5,-1]}; strata=['a','a','b','b','c','c']
    ci=secondary_intervals(vals,strata,200,2026111904)
    check('secondary_pair_direction',abs(ci['a']['delta_pp']+ci['b']['delta_pp'])<1e-12)
    check('same_draw_opposite_intervals',np.allclose(ci['a']['interval_95_pp'],[-ci['b']['interval_95_pp'][1],-ci['b']['interval_95_pp'][0]]))
    check('secondary_deterministic',ci==secondary_intervals(vals,strata,200,2026111904))
    zero=secondary_intervals({'z':[-1,-1,0,0,1,1]},strata,200,2026111904)
    check('stratum_sizes_preserved',zero['z']['interval_95_pp']==[0.,0.])
    # Independent replay of the N1.4 sample indices confirms shared draws.
    rng=np.random.default_rng(2026111904); ids=np.concatenate([np.array(g)[rng.integers(0,2,size=(200,2))] for g in ([0,1],[2,3],[4,5])],axis=1)
    manual=100*np.asarray(vals['a'])[ids].mean(axis=1)
    check('secondary_same_frozen_draw_indices',np.allclose(ci['a']['interval_95_pp'],np.quantile(manual,[.025,.975],method='linear')))
    vv={m:{c:{sl:{k:[.5,.5] for k in METRICS} for sl in SLICES} for c in CONDITIONS} for m in MODELS}
    vv['seed44']['target_off']['all']['SemR']=[.25,.25]; vv['seed44']['target_off']['all']['SemV']=[.5,.5]
    features,_=secondary_vectors(vv)
    check('direct_metric_gap',np.allclose(features['seed44/target_off/all/record_minus_validity_gap'],[-.25,-.25]))
    check('fixed_checkpoint_gap',np.allclose(features['fixed_checkpoint_difference/target_off/all/record_minus_validity_gap'],[.25,.25]))
    check('equal_control_specificity',np.allclose(features['seed44/target_minus_control_mean/all/SemR'],[-.25,-.25]))
    return {'passed':len(names),'total':len(names),'cases':names,'scope':'Constructed cases only; no model results'}
