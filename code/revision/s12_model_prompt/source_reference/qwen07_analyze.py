"""Frozen strict/semantic scoring and protocol-paired descriptive intervals."""
import ast
from collections import Counter,defaultdict
import math
import os
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import qwen07_common as C


def scorers(data,pins):
    strict=C.module(Path(data)/'A5_E0_2b_score_audit.py','qwen07_strict',pins['A5_E0_2b_score_audit.py'])
    path=Path(data)/'A5_E1_run_pilot_v2.py'
    C.need(C.sha(path)==pins[path.name],'Semantic scorer source differs')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='semantic_fields')
    namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),namespace)
    return strict,namespace['semantic_fields']


def rate(n,d):return {'numerator':int(n),'denominator':int(d),'percent':100*n/d if d else None}


def score(ref,text,strict,semantic):
    return {'strict':strict.score_one(ref['gold'],text),
        'semantic':semantic({'label':ref['gold'],'protocol':{'initial_state':ref['initial_state']}},text,strict)}


def flags(ref,raw,result):
    s,m=result['strict'],result['semantic']
    return {'StrictEM':s['complete_correct'],'SemV':m['validity_correct'],'SemR':m['records_correct'],'SemJ':m['joint_correct'],
        'json_syntax':s['json_syntax_valid'],'typed_schema':s['typed_schema_valid'],'internal_consistency':s['internally_consistent'],
        'strict_unscored_validity':s['unscored_validity'],'semantic_unscored_validity':m['validity_unscored'],
        'semantic_unusable_records':m['records_unusable'],'internally_consistent_but_not_StrictEM':s['internally_consistent'] and not s['complete_correct'],
        'correct_records_wrong_judgment':m['records_correct'] and m['prediction_is_valid'] is not None and not m['validity_correct'],
        'correct_records_unscored_judgment':m['records_correct'] and m['validity_unscored'],
        'wrong_records_correct_judgment':not m['records_correct'] and not m['records_unusable'] and m['validity_correct'],
        'unusable_records_correct_judgment':m['records_unusable'] and m['validity_correct'],
        'token_limit_hits':raw['budget_hit'],'technical_errors':raw['status']=='generation_error',
        'native_boundary_errors':raw['status']=='generated' and raw['native_boundary']['status']!='answer_span'}


def aggregate(records):
    C.need(records,'Empty scoring slice')
    total=len(records);metrics={k:rate(sum(bool(r['flags'][k]) for r in records),total) for k in records[0]['flags']}
    valid=sum(r['gold_is_valid'] for r in records)
    metrics['FR']=rate(sum(bool(r['semantic']['false_rejection']) for r in records),valid)
    metrics['FA']=rate(sum(bool(r['semantic']['false_acceptance']) for r in records),total-valid)
    metrics['first_invalid_step_accuracy_on_invalid']=rate(sum(not r['gold_is_valid'] and r['strict']['invalid_step_correct'] for r in records),total-valid)
    pairs=defaultdict(list)
    for r in records:pairs[r['pair_id']].append(r['strict']['complete_correct'])
    C.need(all(len(v)==2 for v in pairs.values()),'Incomplete valid-invalid pairs in slice')
    metrics['pair_complete_accuracy']=rate(sum(all(v) for v in pairs.values()),len(pairs))
    def stats(values):
        return {'denominator':len(values),'mean':statistics.fmean(values) if values else None,
                'sum':sum(values),'median':statistics.median(values) if values else None,'maximum':max(values) if values else None}
    cost={'generated_tokens':stats([r['generated_tokens'] for r in records]),
          'latency_seconds':stats([r['latency_seconds'] for r in records]),
          'scope':'All recorded outcomes; a failed call has zero captured tokens, not proof of zero actual work.'}
    joint=Counter(('U' if r['semantic']['records_unusable'] else 'C' if r['semantic']['records_correct'] else 'W')+'/'+
                  ('U' if r['semantic']['validity_unscored'] else 'C' if r['semantic']['validity_correct'] else 'W') for r in records)
    return {'metrics':metrics,'cost':cost,'semantic_records_judgment_CWU':dict(joint)}


def paired_intervals(details,groups,draws=50000,seed=2026121006):
    import numpy as np
    ids=sorted(g['protocol_id'] for g in groups)
    C.need(len(ids)==len(set(ids))==96,'Protocol bootstrap coverage differs')
    index={p:i for i,p in enumerate(ids)};strata=defaultdict(list)
    for g in groups:strata[g['stratum']].append(index[g['protocol_id']])
    C.need(sorted(map(len,strata.values()))==[32,32,32],'Bootstrap strata differ')
    rng=np.random.default_rng(seed)
    selected=np.concatenate([rng.choice(sorted(strata[k]),size=(draws,32),replace=True) for k in sorted(strata)],axis=1)
    vectors={}
    for condition in C.CONDITIONS:
        for split in ('n1_structural','n1_schema_explicit'):
            source=details[(condition,split)]
            for length in (None,4,8):
                vector=[]
                for pid in ids:
                    rs=[r for r in source if r['protocol_id']==pid and (length is None or r['actual_length']==length)]
                    C.need(len(rs)==(8 if length is None else 4),'Bootstrap protocol rows differ')
                    vector.append(sum(r['strict']['complete_correct'] for r in rs)/len(rs))
                vectors[(condition,split,length)]=np.asarray(vector,dtype=np.float64)
    result={}
    def add(name,v,primary=False):
        samples=v[selected].mean(axis=1)*100
        interval=np.percentile(samples,[2.5,97.5],method='linear')
        result[name]={'delta_pp':float(v.mean()*100),'interval_95_pp':interval.tolist(),
                      'primary':primary,'descriptive_only':True,'protocol_units':96}
    for length in (None,4,8):
        label='all' if length is None else 'length'+str(length)
        for split in ('n1_structural','n1_schema_explicit'):
            adapted=np.mean([vectors[(c,split,length)] for c in C.CONDITIONS[1:]],axis=0)
            add(split+'/'+label+'/mean_three_sft_minus_base',adapted-vectors[(C.CONDITIONS[0],split,length)],
                split=='n1_structural' and length is None)
        for condition in C.CONDITIONS:
            add(condition+'/'+label+'/schema_minus_original',vectors[(condition,'n1_schema_explicit',length)]-vectors[(condition,'n1_structural',length)])
    return result


def transitions(old,new):
    C.need([r['trace_id'] for r in old]==[r['trace_id'] for r in new],'Prompt contrast row order differs')
    result={}
    for metric,section,correct,unscored in (
        ('StrictEM','strict','complete_correct',None),('SemV','semantic','validity_correct','validity_unscored'),
        ('SemR','semantic','records_correct','records_unusable'),('SemJ','semantic','joint_correct',None)):
        def state(r):
            value=r[section]
            return 'U' if unscored and value[unscored] else 'C' if value[correct] else 'W'
        result[metric]=dict(Counter(state(a)+'->'+state(b) for a,b in zip(old,new)))
    return result


def verify_outputs(ctx,bhash):
    tokens=C.read(C.BIND/'evaluation_tokens.json');data={};manifest={}
    for condition in C.CONDITIONS:
        adapter_hash=None
        if condition!=C.CONDITIONS[0]:
            folder,_=C.seed_complete(int(condition[-3:]),bhash)
            adapter_hash=C.sha(folder/'adapter/adapter_model.safetensors')
        for split in C.SPLITS:
            expected=[r for r in tokens if r['split']==split]
            folder=C.RUN/'raw'/condition/split
            data[(condition,split)]=C.verify_job(folder,expected,condition,bhash,adapter_hash)
            manifest[condition+'/'+split]={'rows':len(expected),'receipt_sha256':C.sha(folder/'job_complete.json'),
                'raw_sha256':C.sha(folder/'raw_outputs.jsonl'),'adapter_sha256':adapter_hash}
    C.need(sum(map(len,data.values()))==12384,'Formal output count differs')
    return data,manifest


def analyze():
    ctx,b,bhash=C.binding(require_ready=True)
    raw,manifest=verify_outputs(ctx,bhash)
    out=C.RUN/'analysis'
    if (out/'analysis_complete.json').exists():
        verify();return
    # Interrupted analysis is preserved in an attempt folder; a completed report is immutable.
    import tempfile
    staging=Path(tempfile.mkdtemp(prefix='analysis_attempt_',dir=C.RUN))
    tok,_=C.tokenizer(ctx);strict,semantic=scorers(ctx.p04.DATA,ctx.p06.SCORERS)
    refs=C.read(C.BIND/'scoring_references.json');details={};conditions={}
    length_ids=set(C.read(C.PLAN/'length_derived_ids.json'))
    for condition in C.CONDITIONS:
        conditions[condition]={}
        for split in C.SPLITS:
            references=[r for r in refs if r['split']==split];scored=[]
            for ref,row in zip(references,raw[(condition,split)]):
                text=None
                if row['status']=='generated':
                    boundary=ctx.p05.native_boundary(row['generated_token_ids'])
                    C.need(boundary==row['native_boundary'],'Native boundary changed')
                    C.need(tok.decode(row['generated_token_ids'])==row['raw_prediction'],'Raw token/text mismatch')
                    text=tok.decode(boundary['scoring_ids']) if boundary['scoring_ids'] is not None else None
                C.need(text==row['scoring_text'],'Scoring boundary/text mismatch')
                result=score(ref,text,strict,semantic)
                record={k:ref[k] for k in ('trace_id','protocol_id','pair_id','actual_length')}
                record.update(result);record.update(gold_is_valid=ref['gold']['is_valid'],
                    flags=flags(ref,row,result),native_boundary=row['native_boundary'],scoring_text=text,
                    generated_tokens=len(row['generated_token_ids']),latency_seconds=row['latency_seconds'])
                scored.append(record)
            C.need(len(scored)==C.SPLITS[split],'Score coverage differs')
            details[(condition,split)]=scored
            with (staging/(condition+'__'+split+'.jsonl')).open('x',encoding='utf-8',newline='\n') as f:
                for r in scored:f.write(C.stable(r)+'\n')
            conditions[condition][split]=aggregate(scored)
            if split=='test_family_ood':
                subset=[r for r in scored if r['trace_id'] in length_ids]
                C.need(len(subset)==220,'Derived Length coverage differs')
                conditions[condition]['test_length_ood_derived']=aggregate(subset)
            if split.startswith('n1_'):
                for length in (4,8):conditions[condition][split+'/length'+str(length)]=aggregate([r for r in scored if r['actual_length']==length])
            print('[scored]',condition,split,len(scored),flush=True)
    intervals=paired_intervals(details,C.read(C.PLAN/'n1_protocol_groups.json'))
    result={'status':'QWEN07_FORMAL_ANALYSIS_COMPLETE','plan_hash':C.PLAN_HASH,'binding_sha256':bhash,
        'formal_outputs':12384,'formal_jobs':16,'conditions':conditions,'paired_intervals':intervals,
        'primary':intervals['n1_structural/all/mean_three_sft_minus_base'],
        'schema_transitions':{c:transitions(details[(c,'n1_structural')],details[(c,'n1_schema_explicit')]) for c in C.CONDITIONS},
        'overlap_disclosure':ctx.plan['overlap_disclosure'],'limitations':ctx.plan['limits'],
        'bootstrap':ctx.plan['analysis']['bootstrap'],
        'budget_note':'budget_hits counts outputs with512 generated IDs, including an EOS at the last position; it is not proof of truncation.',
        'failure_note':'All errors/unscorable rows retained in denominators; FR/FA exclude unscorable from numerator, reported separately.'}
    C.save(staging/'analysis.json',result);C.save(staging/'outputs_manifest.json',manifest)
    lines=['=== QWEN GGUF FORMAL SUPPLEMENT ANALYSIS ===','QWEN07_FORMAL_ANALYSIS_COMPLETE',
        'plan_hash: '+C.PLAN_HASH,'16 jobs /12384 recorded outcomes; Length220 derived from Family.',
        'UD-IQ4_XS; native OFF; frozen original and schema-explicit prompts.',
        'Primary N1 original mean-three-SFT minus base (pp): '+C.stable(result['primary']),
        'Intervals are descriptive protocol intervals, not new-seed uncertainty.',
        'condition / split / StrictEM / SemV / SemR / SemJ / schema / FR / FA / Uvalid / budget_hits']
    for condition,splits in conditions.items():
        for split,item in splits.items():
            m=item['metrics']
            values=[f"{m[k]['percent']:.4f}" for k in ('StrictEM','SemV','SemR','SemJ','typed_schema')]
            counts=[f"{m[k]['numerator']}/{m[k]['denominator']}" for k in ('FR','FA','semantic_unscored_validity','token_limit_hits')]
            lines.append(condition+' / '+split+' / '+' / '.join(values+counts))
    lines.extend(ctx.plan['limits'])
    with (staging/'summary.txt').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    C.save(staging/'analysis_complete.json',{'status':result['status'],'binding_sha256':bhash,'formal_outputs':12384,
        'files_sha256':C.files(staging)})
    C.need(not out.exists(),'Analysis destination already exists; preserved attempt at '+str(staging))
    staging.rename(out)
    print('\n'.join(lines[:7]),flush=True);print('Saved:',out/'summary.txt',flush=True)


def verify():
    ctx,b,bhash=C.binding(require_ready=True)
    raw,manifest=verify_outputs(ctx,bhash)
    out=C.RUN/'analysis';receipt=C.read(out/'analysis_complete.json')
    C.need(receipt['status']=='QWEN07_FORMAL_ANALYSIS_COMPLETE' and receipt['binding_sha256']==bhash
         and receipt['formal_outputs']==12384,'Analysis receipt differs')
    C.verify_map(out,receipt['files_sha256'])
    C.need(C.read(out/'outputs_manifest.json')==manifest,'Analyzed outputs changed')
    print('QWEN07_ALL_16_JOBS_12384_OUTCOMES_AND_ANALYSIS_VERIFIED',flush=True)
    print('Primary:',C.stable(C.read(out/'analysis.json')['primary']),flush=True)


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if sys.argv[1:]==['--verify']:verify()
    else:
        C.need(sys.argv[1:]==['--analyze'],'Use --analyze or --verify');analyze()
