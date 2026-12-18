"""Unchanged recorded scoring/aggregation functions, with a portable need helper."""
from collections import Counter,defaultdict
import statistics
from types import SimpleNamespace

def need(ok,message):
    if not ok: raise RuntimeError(message)

C=SimpleNamespace(need=need)

def native(ids,mode,controls):
    """Only score tokens after native </think> in ON; never search thought for JSON."""
    need(mode in ('off','on'),'Unknown thinking mode')
    need(isinstance(ids,list) and all(type(x)is int and 0<=x<controls['vocab_size'] for x in ids),'Invalid token IDs')
    stops=set(controls['stop_ids']);start=controls['think_start'];end=controls['think_end']
    terminal=[i for i,x in enumerate(ids) if x in stops]
    base={'status':'invalid_boundary','scoring_ids':None,'thought_tokens':None,'final_tokens':0,'terminal_stop':None}
    if terminal and terminal!=[len(ids)-1]:return dict(base,error='internal_or_multiple_stop')
    body=ids[:-1] if terminal else ids[:]
    base['terminal_stop']=ids[-1] if terminal else None
    if mode=='on':
        positions=[i for i,x in enumerate(body) if x==end]
        if len(positions)!=1:
            return dict(base,error='missing_think_end' if not positions else 'multiple_think_end')
        boundary=positions[0]
        if any(x>=controls['base_tokens'] for x in body[:boundary]):return dict(base,error='unexpected_control_in_thought')
        base['thought_tokens']=boundary
        answer=body[boundary+1:]
    else:
        base['thought_tokens']=0;answer=body
    if any(x>=controls['base_tokens'] for x in answer):return dict(base,error='unexpected_control_in_answer')
    if not answer:return dict(base,error='empty_final')
    return dict(base,status='answer_span',error=None,scoring_ids=answer,final_tokens=len(answer))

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
