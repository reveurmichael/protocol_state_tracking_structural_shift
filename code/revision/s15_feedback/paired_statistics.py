"""Exact recorded R5 analysis functions; portable helper import only."""
from collections import Counter,defaultdict
import statistics
from recorded_scoring import need
CONDITIONS=("direct","self_review","rule_feedback")

def stats(xs):return {'denominator':len(xs),'sum':sum(xs),'mean':statistics.fmean(xs) if xs else None,'maximum':max(xs) if xs else None}


def aggregate(sm,records):
    agg=sm.aggregate(records);agg['cost']['input_tokens']=stats([r['input_tokens'] for r in records]);agg['cost']['final_answer_tokens']=stats([r['final_tokens'] for r in records])
    agg['cost']['note']='Direct cost is original call; revision cost is additional call. Token IDs include control/EOS; missing-final zero does not mean concise reasoning.'
    return agg


def statistics_report(details,groups,draws=50000):
    import numpy as np
    ids=sorted(g['protocol_id'] for g in groups);need(len(ids)==len(set(ids))==24,'Expected24 protocols')
    index={p:i for i,p in enumerate(ids)};strata=defaultdict(list)
    for g in groups:strata[g['stratum']].append(index[g['protocol_id']])
    need(sorted(map(len,strata.values()))==[8,8,8],'Expected3x8 strata')
    expected=details['direct'];need(len(expected)==192 and len({r['trace_id'] for r in expected})==192,'Direct IDs differ')
    for c in CONDITIONS:need([r['trace_id'] for r in details[c]]==[r['trace_id'] for r in expected],'Paired row order differs')
    rng=np.random.default_rng(2026121305)
    sample=np.concatenate([rng.choice(sorted(strata[k]),(draws,8),replace=True) for k in sorted(strata)],axis=1)
    comparisons={'feedback_minus_self':('rule_feedback','self_review'),'self_minus_direct':('self_review','direct'),'feedback_minus_direct':('rule_feedback','direct')}
    intervals={};transition_by_slice={}
    for length in (None,4,8):
        label='all' if length is None else 'length'+str(length);vectors={}
        ds={c:[r for r in details[c] if length is None or r['actual_length']==length] for c in CONDITIONS}
        for c in CONDITIONS:
            v=[]
            for pid in ids:
                rs=[r for r in ds[c] if r['protocol_id']==pid];need(len(rs)==(8 if length is None else 4),'Protocol size differs')
                v.append(sum(bool(r['strict']['complete_correct']) for r in rs)/len(rs))
            vectors[c]=np.asarray(v,dtype=float)
        for name,(new,old) in comparisons.items():
            delta=vectors[new]-vectors[old]
            intervals[label+'/'+name]={'delta_pp':float(delta.mean()*100),
                'interval_95_pp':np.percentile(delta[sample].mean(axis=1)*100,[2.5,97.5],method='linear').tolist(),
                'primary':length is None and name=='feedback_minus_self','descriptive_only':True,'protocols':24}
        transition_by_slice[label]={}
        for arm in CONDITIONS[1:]:
            counts=Counter(('C' if a['strict']['complete_correct'] else 'W')+'->'+('C' if b['strict']['complete_correct'] else 'W') for a,b in zip(ds['direct'],ds[arm]))
            old_good=sum(r['strict']['complete_correct'] for r in ds['direct']);old_bad=len(ds['direct'])-old_good
            transition_by_slice[label][arm]={'StrictEM':dict(counts),'initial_correct':old_good,'initial_not_strict':old_bad,
                'repairs':counts['W->C'],'regressions':counts['C->W'],
                'repair_percent_of_initial_not_strict':100*counts['W->C']/old_bad if old_bad else None,
                'regression_percent_of_initial_correct':100*counts['C->W']/old_good if old_good else None,
                'note':'Strict W includes wrong/unscorable/no-output; semantic C/W/U transitions reported separately.'}
    return {'paired_intervals':intervals,'direct_repair_regression':transition_by_slice,
        'primary':intervals['all/feedback_minus_self'],'bootstrap':{'draws':draws,'seed':2026121305,'unit':'whole protocol','strata':3,'protocols':24,'descriptive_only':True}}


def compute_report(details,groups,sm,draws=50000):
    results={c:{} for c in CONDITIONS}
    for c in CONDITIONS:
        for length in (None,4,8):
            label='all' if length is None else 'length'+str(length)
            rs=[r for r in details[c] if length is None or r['actual_length']==length]
            agg=aggregate(sm,rs)
            if c!='direct':
                initial=[r for r in details['direct'] if length is None or r['actual_length']==length]
                need([r['trace_id'] for r in rs]==[r['trace_id'] for r in initial],'Cost alignment differs')
                agg['cost']['initial_plus_revision_generated_tokens']=stats([a['generated_tokens']+b['generated_tokens'] for a,b in zip(initial,rs)])
                agg['cost']['initial_plus_revision_generation_seconds']=stats([a['latency_seconds']+b['latency_seconds'] for a,b in zip(initial,rs)])
                agg['cost']['total_note']='Sum of original and revision generation times only; excludes CPU verifier/tokenization/setup. Arms have different input-token counts; no equal-compute claim.'
            results[c][label]=agg
    transitions={name:sm.transitions(details[a],details[b]) for name,a,b in (
        ('direct_to_self','direct','self_review'),('direct_to_feedback','direct','rule_feedback'),('self_to_feedback','self_review','rule_feedback'))}
    return {'results':results,'paired_transitions':transitions,**statistics_report(details,groups,draws)}
