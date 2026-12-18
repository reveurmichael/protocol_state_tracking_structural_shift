"""Descriptive paired protocol intervals for three fixed trained seeds."""
from collections import defaultdict

def intervals(details,groups,draws=50000):
    import numpy as np
    jobs=['base_off','base_on']+[f'sft{s}_{m}' for s in (101,102,103) for m in ('off','on')]
    ids=sorted(g['protocol_id'] for g in groups);index={p:i for i,p in enumerate(ids)};strata=defaultdict(list)
    for g in groups:strata[g['stratum']].append(index[g['protocol_id']])
    if len(ids)!=24 or sorted(map(len,strata.values()))!=[8,8,8]:raise RuntimeError('Expected24 protocols in3x8 strata')
    rng=np.random.default_rng(2026121309)
    samples=np.concatenate([rng.choice(sorted(strata[k]),(draws,8),replace=True) for k in sorted(strata)],axis=1)
    result={}
    for length in (None,4,8):
        vectors={}
        for job in jobs:
            v=[]
            for pid in ids:
                rs=[r for r in details[job] if r['protocol_id']==pid and (length is None or r['actual_length']==length)]
                if len(rs)!=(8 if length is None else 4):raise RuntimeError('Incomplete paired protocol')
                v.append(sum(r['strict']['complete_correct'] for r in rs)/len(rs))
            vectors[job]=np.asarray(v,dtype=float)
        means={m:np.mean([vectors[f'sft{s}_{m}'] for s in (101,102,103)],axis=0) for m in ('off','on')}
        comparisons={'mean3_on_minus_off':means['on']-means['off'],
            'base_on_minus_off':vectors['base_on']-vectors['base_off'],
            'on_mean3_minus_base':means['on']-vectors['base_on'],
            'off_mean3_minus_base':means['off']-vectors['base_off']}
        comparisons['interaction_mean3_minus_base']=comparisons['mean3_on_minus_off']-comparisons['base_on_minus_off']
        for s in (101,102,103):
            comparisons[f'sft{s}_on_minus_off']=vectors[f'sft{s}_on']-vectors[f'sft{s}_off']
            comparisons[f'on_sft{s}_minus_base']=vectors[f'sft{s}_on']-vectors['base_on']
        for name,v in comparisons.items():
            key=('all' if length is None else f'length{length}')+'/'+name
            result[key]={'delta_pp':float(v.mean()*100),
                'interval_95_pp':np.percentile(v[samples].mean(axis=1)*100,[2.5,97.5],method='linear').tolist(),
                'primary':length is None and name=='mean3_on_minus_off','descriptive_only':True}
    return result
