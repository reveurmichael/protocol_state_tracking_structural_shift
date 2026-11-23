"""N1.4 CPU-only data and analysis-plan freeze. No model inference.

Reads an actually PASS N1.3 v5 report, verifies bound bytes, preserves every
candidate, separates inference inputs from references, freezes four primary
contrasts and a protocol-stratified bootstrap. Runtime/analyzer binding pending.
"""
from __future__ import annotations
import argparse
import copy
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import NormalDist
import sys
import tempfile
import time

SOURCE_CHECK_SHA = 'd8f48a950e699aff70385c84bdb2113cc25c03507f1256269bedbd4d86060cca'
FEASIBILITY_SHA = '102be065671f908b67aacd736152bff1a16eff1af0320088b50203fa9d5a32f3'
E3_PLAN_HASH = '9639a355bce819bf05e701fca3744ca6fbb83beca778bf5ec04c229735faed08'
MODELS = ['seed44', 'seed46']
CONDITIONS = ['clean', 'target_off', 'control_L12_off', 'control_L15_off', 'control_L16_off']
CONTROLS = CONDITIONS[2:]
PRIMARY_IDS = {s+'_'+c for s in MODELS for c in ('target_minus_clean','target_minus_control_mean')}
BOOTSTRAP_SEED = 2026111904
BOOTSTRAP_DRAWS = 50000
ALPHA = 0.05
H = S = None

def need(ok, message):
    if not ok: raise ValueError(message)

def stable(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
def digest(x): return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def info(p):
    p=Path(p).resolve(); need(p.is_file(),'Missing file: '+str(p))
    return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
def loads(t):
    def uniq(pairs):
        x={}
        for k,v in pairs:
            need(k not in x,'Duplicate JSON key: '+k); x[k]=v
        return x
    def fail(x): raise ValueError('Nonfinite JSON '+x)
    return json.loads(t,object_pairs_hook=uniq,parse_constant=fail)
def read(p): return loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p): return [loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write_rows(p,x): Path(p).write_text(''.join(stable(r)+'\n' for r in x),encoding='utf-8')

def load_helpers():
    global H,S
    for name,expected in [('A5_N1_build_feasibility',FEASIBILITY_SHA),('A5_N1_check_sources_and_tokens_v5',SOURCE_CHECK_SHA)]:
        p=Path(__file__).with_name(name+'.py')
        need(p.is_file() and sha(p)==expected,'Frozen helper missing or changed: '+str(p))
        spec=importlib.util.spec_from_file_location(name+'_n1_4',p); m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        if name=='A5_N1_build_feasibility': H=m
        else: S=m
    S.H=H

def check_pass_report(r):
    need(r['stage']=='N1_3_declared_corpus_and_token_budget','Unexpected source stage')
    need(r['status']=='DECLARED_POOL_AND_TOKEN_CHECKS_PASS_NOT_FROZEN','N1.3 is not PASS')
    need(r['declared_source_coverage_complete'] is True and r['source_bytes_rechecked'] is True,'Incomplete source coverage')
    for k in ('source_issues','source_errors','prior_graph_collisions','candidate_root_agnostic_collisions'):
        need(r[k]==[],'Nonempty blocker '+k)
    need(r['prior_input_key_matches']==0,'Prior input matches')
    need(r['candidate_groups']==96 and r['candidate_inputs']==768,'This plan is specifically 96 groups / 768 inputs')
    need(r['source_files_scanned']==len(r['file_audits']) and r['source_files_scanned']>0,'Source audit counts differ')
    need(r['unique_prior_named_graphs']>0,'Empty prior graph pool')
    for k in ('model_inference_run','gpu_inference_run','old_sources_modified','ready_for_inference'):
        need(r[k] is False,'Unexpected N1.3 state: '+k)
    t=r['tokenizer']
    need(t['status']=='PASS' and t['candidate_checks']==768 and t['historical_exact_replays']==1560,'Incomplete tokenizer checks')
    need(t['assistant_reference_passed_to_template'] is False and t['prompt_truncation'] is False,'Unsafe input handling')
    need(t['eos_token_id']==151645 and t['is_fast'] is True,'Tokenizer identity changed')
    need(0<t['max_prompt_tokens']<=1024,'Prompt over budget')
    for k in ('max_reference_tokens_plus_eos','max_continuation_tokens_plus_eos'):
        need(0<t[k]<=256,'Reference over budget')

def manifest(folder,bind):
    p=bind(Path(folder)/'sha256sums.txt'); out={}
    for line in p.read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1)
        need(n and '/' not in n and '\\' not in n and n not in ('.','..'),'Unsafe manifest path')
        need(n not in out,'Repeated manifest filename')
        out[n]=bind(p.parent/n,h)
    return out

def validate_data(protocols,candidates,expected_system_sha=None):
    need(len(protocols)==96 and len(candidates)==768,'Wrong data size')
    registry={p['protocol_id']:p for p in protocols}
    need(len(registry)==96,'Duplicate protocol IDs')
    need(len({S.root_agnostic_certificate(p) for p in protocols})==96,'Duplicate conservative graph signature')
    by_group=defaultdict(list); by_pair=defaultdict(list); seen=set(); tasks=set(); systems=set()
    inputs=[]; references=[]; source_map=[]
    for row in candidates:
        tid=row['trace_id']; pid=row['protocol_id']; pair=row['pair_id']; msgs=row['messages']
        need(tid not in seen and pid in registry,'Duplicate/unknown trace or protocol'); seen.add(tid)
        need(row['candidate_only'] is True and row['split']=='N1_2_FEASIBILITY_ONLY','Candidate marker changed')
        need(row['source_group']==pid and row['supervision']=='compact_delta','Candidate grouping/semantics changed')
        need([m['role'] for m in msgs]==['system','user','assistant'],'Wrong roles')
        need(all(isinstance(m['content'],str) for m in msgs),'Nontext messages')
        systems.add(hashlib.sha256(msgs[0]['content'].encode('utf-8')).hexdigest())
        parsed=S.parse_rendered(msgs[1]['content']); need(len(parsed)==1,'Expected one rendered task')
        p,events,start=parsed[0]; actual=row['actual_length']; gold=loads(msgs[2]['content'])
        need(type(actual) is int and actual in (4,8) and len(events)==actual,'Actual length mismatch')
        need(p['protocol_id']==pid and S.named_key(p)==S.named_key(registry[pid]),'Rendered protocol mismatch')
        need(start==p['initial_state'],'Unexpected trace initial state')
        need(stable(H.independent_reference(p,events))==stable(gold),'Reference execution mismatch')
        task=digest([S.named_key(p),start,events]); need(task not in tasks,'Duplicate input task'); tasks.add(task)
        need(type(gold['is_valid']) is bool,'Nonboolean gold validity')
        meta={'trace_id':tid,'protocol_id':pid,'pair_id':pair,'actual_length':actual,'source_group':pid}
        inputs.append({**meta,'split':'N1_STRUCTURAL_CONFIRMATION','messages':copy.deepcopy(msgs[:2])})
        ref={**meta,'initial_state':start,'events':events,'gold':gold}
        references.append(ref); by_group[pid].append(ref); by_pair[pair].append(ref)
        source_map.append({'trace_id':tid,'candidate_row_sha256':digest(row),'input_row_sha256':digest(inputs[-1]),
                           'reference_row_sha256':digest(ref),'source_candidate_only':True})
    need(len(systems)==1,'Changed system prompts')
    if expected_system_sha is not None: need(systems=={expected_system_sha},'Original system text drift')
    need(len(by_pair)==384 and len(by_group)==96,'Pair/group counts differ')
    for pair,rs in by_pair.items():
        need(len(rs)==2 and {r['gold']['is_valid'] for r in rs}=={True,False},'Incomplete valid-invalid pair')
        valid=next(r for r in rs if r['gold']['is_valid']); invalid=next(r for r in rs if not r['gold']['is_valid'])
        need(valid['protocol_id']==invalid['protocol_id'] and valid['actual_length']==invalid['actual_length'],'Cross-group or cross-length pair')
        diffs=[i+1 for i,(a,b) in enumerate(zip(valid['events'],invalid['events'])) if a!=b]
        need(diffs==[invalid['gold']['first_invalid_step']],'Not a one-event mutation at first invalid position')
        H.validate_pair(registry[valid['protocol_id']],valid['events'],invalid['events'],diffs[0])
    groups=[]; strata=Counter(); positions={4:Counter(),8:Counter()}
    allowed={((1,2),(1,4)),((2,4),(4,8)),((1,4),(1,8))}
    for pid in sorted(by_group):
        rs=by_group[pid]; need(len(rs)==8,'Each protocol must retain all eight inputs')
        pattern=[]
        for length in (4,8):
            rr=[r for r in rs if r['actual_length']==length]
            need(len(rr)==4 and sum(r['gold']['is_valid'] for r in rr)==2,'Unbalanced within-length cells')
            need(len({r['pair_id'] for r in rr})==2,'Wrong within-length pair count')
            pos=tuple(sorted(r['gold']['first_invalid_step'] for r in rr if not r['gold']['is_valid']))
            pattern.append(pos); positions[length].update(pos)
        pattern=tuple(pattern); need(pattern in allowed,'Unexpected position allocation')
        stratum='L4_'+('-'.join(map(str,pattern[0])))+'__L8_'+('-'.join(map(str,pattern[1])))
        strata[stratum]+=1
        groups.append({'protocol_id':pid,'stratum':stratum,'trace_ids':sorted(r['trace_id'] for r in rs),
                       'pair_ids':sorted({r['pair_id'] for r in rs})})
    need(len(strata)==3 and set(strata.values())=={32},'Expected three preexisting mutation-position strata of 32 groups')
    need(positions=={4:Counter({1:64,2:64,4:64}),8:Counter({1:64,4:64,8:64})},'Mutation position balance changed')
    return inputs,references,groups,source_map

def validate_token_rows(token_rows,inputs,summary):
    need(len(token_rows)==len(inputs)==768,'Token record coverage mismatch')
    tm={r['trace_id']:r for r in token_rows}; need(len(tm)==768,'Duplicate token trace')
    need(set(tm)=={r['trace_id'] for r in inputs},'Missing/extra token record')
    for r in token_rows:
        for k in ('prompt_sha256','input_ids_sha256'):
            need(isinstance(r[k],str) and len(r[k])==64 and all(c in '0123456789abcdef' for c in r[k]),'Malformed token hash')
        for k,cap in [('prompt_tokens',1024),('reference_tokens_plus_eos',256),('continuation_tokens_plus_eos',256)]:
            need(type(r[k]) is int and 0<r[k]<=cap,'Invalid saved token count')
    for summary_key,row_key in [('max_prompt_tokens','prompt_tokens'),('max_reference_tokens_plus_eos','reference_tokens_plus_eos'),('max_continuation_tokens_plus_eos','continuation_tokens_plus_eos')]:
        need(max(r[row_key] for r in token_rows)==summary[summary_key],'Token summary mismatch')

def validate_capacity(capacity,references):
    need(len(capacity)==96 and len({g['protocol_id'] for g in capacity})==96,'Capacity protocol coverage mismatch')
    actual={r['trace_id']:r for r in references}; covered=set()
    for g in capacity:
        need(len(g['pairs'])==4,'Capacity pair count mismatch')
        for p in g['pairs']:
            pair=f"{g['protocol_id']}_len{p['length']}_pair{p['pair_number']}"
            for kind in ('valid','invalid'):
                tid=pair+'_'+kind; need(tid in actual and tid not in covered,'Capacity trace missing or duplicated')
                covered.add(tid); r=actual[tid]
                need(r['protocol_id']==g['protocol_id'] and r['pair_id']==pair and r['actual_length']==p['length'],'Capacity metadata mismatch')
                need(stable(r['gold'])==stable(p[kind+'_reference']) and r['events']==p[kind+'_events'],'Capacity events/reference mismatch')
                if kind=='invalid': need(r['gold']['first_invalid_step']==p['invalid_step'],'Capacity invalid position mismatch')
    need(covered==set(actual),'Incomplete capacity mapping')

def primary_vectors(scores):
    """Input: checkpoint -> condition -> protocol-level StrictEM fractions.
    All lists share protocol order. Returns four paired off-minus-clean effects.
    This function never pools checkpoints or picks a control by its result.
    """
    need(set(scores)==set(MODELS),'Missing/extra checkpoint')
    out={}; n=None
    for model in MODELS:
        c=scores[model]; need(set(c)==set(CONDITIONS),'Incomplete five-condition coverage')
        lengths={len(x) for x in c.values()}; need(len(lengths)==1 and next(iter(lengths))>0,'Unequal group coverage')
        n=next(iter(lengths)) if n is None else n; need(lengths=={n},'Checkpoint group coverage mismatch')
        need(all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for a in c.values() for v in a),'Invalid protocol accuracy')
        out[model+'_target_minus_clean']=[a-b for a,b in zip(c['target_off'],c['clean'])]
        out[model+'_target_minus_control_mean']=[c['target_off'][i]-sum(c[k][i] for k in CONTROLS)/3 for i in range(n)]
    return out

def paired_intervals(vectors,strata,draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED):
    """Shared stratified protocol draws; fractions in/out. NumPy needed only here.
    Complete native-output scoring/coverage checks must precede this kernel.
    """
    import numpy as np
    need(set(vectors)==PRIMARY_IDS,'Expected exactly the four frozen primary contrast IDs')
    names=sorted(vectors); need(names and strata,'No vectors/strata')
    n=len(strata); need(all(len(vectors[k])==n for k in names),'Unpaired vectors')
    x=np.asarray([vectors[k] for k in names],dtype=np.float64).T
    need(np.isfinite(x).all(),'Nonfinite vectors'); need(type(draws) is int and draws>=1,'Invalid draws')
    indices=[np.asarray([i for i,s in enumerate(strata) if s==name]) for name in sorted(set(strata))]
    rng=np.random.default_rng(seed); boot=[]
    for start in range(0,draws,500):
        m=min(500,draws-start)
        ids=np.concatenate([g[rng.integers(0,len(g),size=(m,len(g)))] for g in indices],axis=1)
        boot.append(x[ids].mean(axis=1))
    all_boot=np.concatenate(boot,axis=0); q=[ALPHA/(2*4),1-ALPHA/(2*4)]
    limits=np.quantile(all_boot,q,axis=0,method='linear')
    return {k:{'mean':float(x[:,j].mean()),'lower':float(limits[0,j]),'upper':float(limits[1,j]),
               'interval_level':0.9875,'family_size':4} for j,k in enumerate(names)}

def precision_scenarios():
    z=NormalDist().inv_cdf(1-ALPHA/8)
    return {'method':'Normal approximation z * assumed protocol-contrast SD / sqrt(N). Equal stratum SD assumed; not a power or coverage guarantee.',
            'no_model_results_read':True,'z':z,'selected_groups':96,'reason':'Fixed 96-group budget; full audited candidate pool. No outcome-based enlargement.',
            'scenarios':[{'groups':n,'assumed_group_contrast_sd_pp':sd,'approx_half_width_pp':z*sd/math.sqrt(n)}
                         for n in (96,192,384) for sd in (10,20,30,50)],
            'limits':'SD is unknown for this new distribution. 192/384 are ungenerated sensitivity scenarios. No minimum effect or stability/equivalence claim is guaranteed.'}

def make_plan(e3,data_files,source_binding,groups):
    contrasts=[]
    for model in MODELS:
        contrasts.extend([{'id':model+'_target_minus_clean','checkpoint':model,'metric':'StrictEM','definition':'target_off - clean'},
                          {'id':model+'_target_minus_control_mean','checkpoint':model,'metric':'StrictEM','definition':'target_off - (control_L12_off + control_L15_off + control_L16_off)/3'}])
    return {'stage':'N1_structural_extension_confirmation','version':1,'status':'DATA_AND_ANALYSIS_PLAN_FROZEN_RUNNER_PENDING',
        'data_files':data_files,'source_binding':source_binding,'models':MODELS,
        'model_identity':{k:e3['runtime_identity_from_E2'][k] for k in ('model_path','base_weights','adapters','small_model_files','quantization','expected_attention_backend','packages','generation_config')},
        'conditions':[{'name':name,'targets':[] if layer is None else [{'layer':layer,'projection':'o_proj'}],
                       'scale_factor':0.0 if layer is not None else 1.0}
                      for name,layer in zip(CONDITIONS,(None,18,12,15,16))],
        'intervention':{'object':'Only selected LoRA update; original base projection retained','positions':'All prefill and cached generation positions',
                        'other_adapters_and_projections':'Unchanged','target_selected_from':'Prior E2 discovery; no N1 reselection'},
        'generation':{'prompt_max_tokens':1024,'max_new_tokens':256,'do_sample':False,'enable_thinking':False,'add_generation_prompt':True,
                      'tokenizer_add_special_tokens':'Historical default, audited equal to False','pad_token_id':151645,
                      'pad_policy':'Explicit eos_token_id as historical generation; tokenizer default pad=151643 is not generation pad',
                      'truncation':False,'use_cache':True,'runtime_seed':0,'input_policy':'Only two messages from inputs.jsonl; references.jsonl never enters model template'},
        'counts':{'protocols':96,'input_rows':768,'valid':384,'invalid':384,'pairs':384,'per_length_rows':384,
                  'model_condition_jobs':10,'native_outputs':7680,'engineering_outputs_excluded':True},
        'primary':{'metric':'Frozen E0.2b complete_correct (StrictEM), all inputs','contrasts':contrasts,'family_size':4,
                   'direction':'Off minus clean; negative = worse. Target minus fixed control mean negative = more harmful than fixed controls.',
                   'estimand':'Equal-weight mean of 96 protocol means; 8 inputs per group with length and validity balanced',
                   'interpretation':'Report all four estimates and two-sided intervals. Direction is supported only if the interval excludes zero in that direction. No selection by sign.',
                   'cross_checkpoint':'Both per-checkpoint contrasts must support the named direction to call it observed in both fixed checkpoints; never generalize to training-run population'},
        'statistics':{'unit':'protocol_id, all eight traces and paired conditions retained','strata':dict(Counter(g['stratum'] for g in groups)),
                      'strata_definition':'Three preexisting mutation-position allocation patterns; not protocol-family strata',
                      'resampling':'Within each stratum sample 32 protocols with replacement. Identical sampled IDs for both checkpoints, every condition, metric and length.',
                      'draws':BOOTSTRAP_DRAWS,'seed':BOOTSTRAP_SEED,'rng':'numpy.default_rng PCG64','quantile_method':'linear',
                      'primary_intervals':'Two-sided percentile 98.75%; Bonferroni family of four at nominal 5%; bootstrap coverage approximate',
                      'secondary_intervals':'Paired protocol-stratified 95%, descriptive; no confirmatory claims or unplanned multiplicity-free testing',
                      'degenerate':'A zero-width interval is conditional on these groups, not proof of population invariance'},
        'secondary':{'metrics':['SemV','SemR','SemJ','StrictEM pair-complete accuracy','FR','FA','invalid-step accuracy on all gold-invalid inputs',
                                'JSON syntax','typed schema','internal consistency','unscored validity','unusable records','token-limit hits',
                                'record/judgment C-W-U joint table','correct-to-wrong','wrong-to-correct','unscored transitions'],
                     'metric_gap':'(SemR_off - SemR_clean) - (SemV_off - SemV_clean), paired per protocol, for each fixed intervention and checkpoint',
                     'length_effect':'Difference of intervention effects at length8 minus length4 within same protocol, exploratory; events/paths/mutation positions differ, not pure length causation',
                     'heterogeneity':'seed46 contrast minus seed44 contrast using shared protocol samples; fixed-checkpoint difference only',
                     'not_defined':['D','Q4','state-history quartet margins'],'equivalence':'No validity-stability claim based on nonsignificance; no equivalence margin specified'},
        'denominators':{'overall':768,'per_length':384,'FR':384,'FA':384,'pairs':384,
                        'per_length_FR_FA':192,'failure_policy':'Malformed/unscorable outputs stay in all-input accuracy denominators as failures; U separate from usable wrong. FR/FA use all gold-valid/gold-invalid, with U separately counted.',
                        'missing_jobs':'Do not analyze or drop missing outputs. Resume exact configuration; unrecoverable generation failure is reported as incomplete, not an invented prediction.',
                        'retries':'Engineering/runtime failures only; never retry to select a better semantic answer'},
        'reporting':['Main table: two checkpoints x five conditions, StrictEM/SemV/SemR/FR/FA with counts',
                     'Main forest plot: four primary StrictEM effects and 98.75% intervals',
                     'Secondary joint errors, metric gaps, lengths and changed cases; include null/adverse/control-dominant results',
                     'E2 remains its original confirmation; E3 remains retrospective exploratory; N1 reported separately'],
        'scope':['Structural-extension distribution: 8 states, 11 transitions, branch/self-loop/backward/extra-edge motif; not three old families',
                 'No whole-graph signatures or named task matches in declared source pool; not proof of absent pretraining/tuning exposure or shared subgraphs',
                 'Connectivity, rule count, event assignment and prompt size differ; not a single-factor topology test',
                 'Two selected fixed checkpoints; no claim of independent training draws or five-checkpoint replication'],
        'stopping':'Generate exactly 7680 formal outputs. No interim hypothesis decisions, outcome-based protocol filtering, control reselection, or post-result sample expansion.',
        'precision':precision_scenarios(),
        'runtime_pending':['Bind executable runner and full raw-output scorer/analyzer hashes to this immutable plan',
                           'Fresh base-shard and adapter hashes, same-checkpoint layer identity, actual effective LoRA scaling',
                           'Fresh input token IDs must match frozen hashes; no references passed to model',
                           'Separate predeclared original engineering pairs, not N1 confirmation rows; clean/repeat/noop, three controls/target off-repeat, restore, cached positions, base projection retained',
                           'No N1 outcome reviewed before all bindings and engineering checks pass'],
        'full_analyzer_implementation_bound':False,'runner_bound':False,'runtime_preflight_passed':False,'ready_for_inference':False}

def self_tests():
    names=[]
    def check(name,value): need(value,'Self-test failed: '+name); names.append(name)
    def reject(name,fn):
        try: fn()
        except (ValueError,KeyError,TypeError): check(name,True)
        else: check(name,False)
    base={m:{c:[0.75,0.5] for c in CONDITIONS} for m in MODELS}
    base['seed44']['target_off']=[0.5,0.25]
    base['seed44']['control_L12_off']=[0.625,0.375]
    v=primary_vectors(base)
    check('four_primary',len(v)==4)
    check('target_minus_clean_direction',v['seed44_target_minus_clean']==[-.25,-.25])
    check('equal_control_mean',all(abs(x-(-.2083333333333333))<1e-12 for x in v['seed44_target_minus_control_mean']))
    check('second_checkpoint_not_pooled',v['seed46_target_minus_clean']==[0.,0.])
    for case in ('missing_control','missing_checkpoint','mispaired','nan','invalid_range'):
        b=copy.deepcopy(base)
        if case=='missing_control': del b['seed44']['control_L16_off']
        elif case=='missing_checkpoint': del b['seed46']
        elif case=='mispaired': b['seed46']['clean'].pop()
        elif case=='nan': b['seed44']['target_off'][0]=float('nan')
        else: b['seed44']['target_off'][0]=2
        reject(case,lambda b=b:primary_vectors(b))
    p=precision_scenarios(); check('precision_96_sd20',abs(p['scenarios'][1]['approx_half_width_pp']-5.0984)<.002)
    check('double_size_not_double_precision',abs(p['scenarios'][1]['approx_half_width_pp']/p['scenarios'][5]['approx_half_width_pp']-math.sqrt(2))<1e-12)
    reject('duplicate_json',lambda:loads('{"x":1,"x":2}'))
    reject('nonfinite_json',lambda:loads('{"x":NaN}'))
    try: import numpy as np
    except ImportError as e: raise ValueError('NumPy is needed for bootstrap kernel self-tests; use existing experiment environment') from e
    vv={k:[-.5,-.5,0,0,.5,.5] for k in v}; strata=['a','a','b','b','c','c']
    b=paired_intervals(vv,strata,draws=200)
    check('balanced_strata_preserved',all(x['mean']==x['lower']==x['upper']==0 for x in b.values()))
    vv={k:[-.5,0,0,.5,.5,1] for k in v}; a=paired_intervals(vv,strata,draws=200)
    check('deterministic_draws',a==paired_intervals(vv,strata,draws=200))
    check('shared_indices',len({(x['lower'],x['upper']) for x in a.values()})==1)
    check('family_interval',all(x['interval_level']==.9875 and x['family_size']==4 for x in a.values()))
    unpaired=copy.deepcopy(vv); unpaired[next(iter(unpaired))].pop()
    reject('unpaired_interval',lambda:paired_intervals(unpaired,strata,draws=10))
    reject('secondary_cannot_enter_primary_family',lambda:paired_intervals({'secondary':[0,1]},['a','a'],draws=10))
    missing=copy.deepcopy(vv); del missing[next(iter(missing))]
    reject('missing_primary_contrast',lambda:paired_intervals(missing,strata,draws=10))
    # Zero outputs or unverified source reports must not create a freeze.
    reject('nonpass_report',lambda:check_pass_report({'stage':'N1_3_declared_corpus_and_token_budget','status':'CHECKS_INCOMPLETE_DO_NOT_INFER'}))
    good={'stage':'N1_3_declared_corpus_and_token_budget','status':'DECLARED_POOL_AND_TOKEN_CHECKS_PASS_NOT_FROZEN',
          'declared_source_coverage_complete':True,'source_bytes_rechecked':True,'source_issues':[],'source_errors':[],
          'prior_graph_collisions':[],'candidate_root_agnostic_collisions':[],'prior_input_key_matches':0,
          'candidate_groups':96,'candidate_inputs':768,'source_files_scanned':1,'file_audits':[{}],'unique_prior_named_graphs':1,
          'model_inference_run':False,'gpu_inference_run':False,'old_sources_modified':False,'ready_for_inference':False,
          'tokenizer':{'status':'PASS','candidate_checks':768,'historical_exact_replays':1560,'is_fast':True,'eos_token_id':151645,
                       'assistant_reference_passed_to_template':False,'prompt_truncation':False,'max_prompt_tokens':328,
                       'max_reference_tokens_plus_eos':129,'max_continuation_tokens_plus_eos':129}}
    check_pass_report(good); check('constructed_report_shape_accepted',True)
    for key,value in [('source_issues',['missing']),('source_errors',[{}]),('prior_graph_collisions',[{}]),
                      ('prior_input_key_matches',1),('candidate_inputs',767),('declared_source_coverage_complete',False),
                      ('model_inference_run',True),('source_bytes_rechecked',False)]:
        bad=copy.deepcopy(good); bad[key]=value
        reject('report_reject_'+key,lambda bad=bad:check_pass_report(bad))
    for key,value in [('status','FAILED'),('historical_exact_replays',1559),('candidate_checks',767),
                      ('assistant_reference_passed_to_template',True),('prompt_truncation',True),('max_prompt_tokens',1025),
                      ('max_continuation_tokens_plus_eos',257)]:
        bad=copy.deepcopy(good); bad['tokenizer'][key]=value
        reject('token_report_reject_'+key,lambda bad=bad:check_pass_report(bad))
    return {'passed':len(names),'total':len(names),'cases':names,'scope':'Constructed cases; no model inference'}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-report',type=Path); ap.add_argument('--output-parent',type=Path)
    ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    sys.dont_write_bytecode=True; load_helpers(); tests=self_tests()
    print(f"N1.4 self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    if args.self_test: return
    need(args.source_report is not None,'--source-report is required')
    started=time.monotonic(); bound={}
    def bind(p,expected=None):
        item=info(p); need(expected is None or item['sha256']==expected,'Bound file changed: '+str(p))
        key=item['path']
        if key in bound: need(bound[key]['sha256']==item['sha256'],'File changed during freeze: '+key)
        bound[key]=item; return Path(key)
    source_path=bind(args.source_report); report=read(source_path); check_pass_report(report)
    print('Checking PASS report, manifests and all declared source bytes ...',flush=True)
    m=manifest(source_path.parent,bind)
    need(m.get('report.json')==source_path and 'tokenization_checks.json' in m,'Unbound report/token table')
    for item in report['sources']: bind(item['path'],item['sha256'])
    known={Path(item['path']).resolve():item['sha256'] for item in report['sources']}
    source_checker=Path(__file__).with_name('A5_N1_check_sources_and_tokens_v5.py').resolve()
    need(known.get(source_checker)==SOURCE_CHECK_SHA,'Source report was not made by bound v5')
    f=report['feasibility_report']; fp=bind(f['path'],f['sha256']); need(fp in known,'Unbound feasibility report')
    feas=read(fp); need(feas['status']=='FEASIBILITY_PASS_NOT_FROZEN_NOT_FOR_INFERENCE','Unexpected N1.2 report')
    fm=manifest(fp.parent,bind)
    candidate_path=fm['candidate_inputs.jsonl']; protocol_path=fm['candidate_protocols.jsonl']
    for p in (candidate_path,protocol_path): need(known.get(p)==sha(p),'Candidates differ from checked N1.3 bytes')
    print('Replaying all 768 references and verifying 384 pairs / 96 groups ...',flush=True)
    inputs,refs,groups,mapping=validate_data(rows(protocol_path),rows(candidate_path),feas['source_system_prompt_sha256'])
    validate_capacity(read(fm['capacity_and_pairs.json']),refs)
    tok_rows=read(m['tokenization_checks.json']); validate_token_rows(tok_rows,inputs,report['tokenizer'])
    e3_candidates=[]
    for p,h in known.items():
        if p.name=='plan.json':
            obj=read(p)
            if obj.get('plan_hash')==E3_PLAN_HASH: e3_candidates.append((p,obj))
    need(len(e3_candidates)==1,'Cannot uniquely find bound E3 model/scorer identity')
    ep,ew=e3_candidates[0]; need(digest(ew['plan'])==E3_PLAN_HASH,'E3 plan hash invalid'); e3=ew['plan']
    helper_keys=['helper/A5_E0_2b_score_audit.py','helper/A5_E1_run_pilot_v2.py','helper/A5_E0_3_runtime_check_v2.py']
    for k in helper_keys+[f'{s}/{k}' for s in MODELS for k in ('weights','config')]:
        item=e3['source_files'][k]; bind(item['path'],item['sha256'])
    bind(__file__); bind(Path(__file__).with_name('A5_N1_build_feasibility.py'),FEASIBILITY_SHA)
    need(not any(k in sys.modules for k in ('torch','transformers','peft')),'ML runtime unexpectedly loaded')
    parent=args.output_parent or source_path.parent.parent; parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='n1_frozen_',dir=str(parent)))
    print('Output directory:',out,flush=True)
    try:
        # Preserve candidate bytes and reference token evidence separately.
        (out/'audited_candidates.jsonl').write_bytes(candidate_path.read_bytes())
        (out/'protocols.jsonl').write_bytes(protocol_path.read_bytes())
        (out/'tokenization_checks.json').write_bytes(m['tokenization_checks.json'].read_bytes())
        write_rows(out/'inputs.jsonl',inputs); write_rows(out/'references.jsonl',refs)
        write(out/'protocol_groups.json',groups); write(out/'source_row_map.json',mapping)
        write(out/'precision_scenarios.json',precision_scenarios())
        data={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()}
        source_binding={'n1_3_report':info(source_path),'n1_3_manifest':info(source_path.parent/'sha256sums.txt'),
                        'e3_model_scorer_identity':info(ep),'all_bound_files':list(bound.values()),'empty_unavailable_directories':report['empty_or_no_supported_data_directories'],
                        'model_outcomes_used_for_selection':False,'new_base_weight_content_hash':'Pending runtime preflight; identity recorded, no base load/hash in N1.4',
                        'adapters_rehashed_this_stage':True}
        plan=make_plan(e3,data,source_binding,groups); ph=digest(plan)
        write(out/'plan.json',{'plan_hash':ph,'plan':plan})
        for item in bound.values(): need(sha(item['path'])==item['sha256'],'Source changed during freeze: '+item['path'])
        for name,item in data.items(): need(sha(out/name)==item['sha256'],'Frozen artifact changed: '+name)
        summary={'status':plan['status'],'plan_hash':ph,'self_tests':tests,'source_bytes_rechecked':True,
                 'inputs':768,'protocols':96,'pairs':384,'primary_contrasts':4,'native_outputs_planned':7680,
                 'input_references_separated':True,'original_candidates_unchanged':True,'model_inference_run':False,
                 'runner_and_full_analyzer_bound':False,'ready_for_inference':False,'elapsed_seconds':round(time.monotonic()-started,3)}
        write(out/'report.json',summary)
        lines=['=== N1.4 DATA AND ANALYSIS PLAN FREEZE ===','status: '+summary['status'],
            'All 96 audited groups retained; 768 inputs / 384 pairs; valid-invalid=384/384.',
            'Lengths 4/8: 384 inputs each; three fixed allocation strata: 32 protocols each.',
            'Inputs contain system/user ONLY; gold/reference file separate; original candidates unchanged.',
            'Models: seed44, seed46; conditions: '+', '.join(CONDITIONS),
            'Full plan: 2 x 5 x 768 = 7680 native outputs; no N1 inference performed.',
            'Primary: four StrictEM paired contrasts; off-clean and target-minus-fixed-control-mean per checkpoint.',
            'Bootstrap: 50000 shared, protocol-stratified draws; four 98.75% percentile intervals (approximate).',
            '96-group precision scenario: SD=20pp -> approximate half-width 5.10pp; NOT guaranteed power.',
            'No outcome-based enlargement; null/reverse/control-dominant outcomes retained.',
            'Runtime preflight and executable runner/full analyzer binding: PENDING.',
            'plan_hash: '+ph,'Saved: '+str(out/'plan.json')]
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
        print('\n'+'\n'.join(lines),flush=True)
    except Exception as exc:
        write(out/'error.json',{'status':'FREEZE_FAILED_DO_NOT_INFER','error':type(exc).__name__+': '+str(exc)})
        raise

if __name__=='__main__': main()
