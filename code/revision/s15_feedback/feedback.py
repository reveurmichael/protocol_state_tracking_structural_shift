"""Exact bounded feedback and revision-message functions used in the recorded study."""
import json
ARMS=("self_review","rule_feedback")
def need(ok,message):
    if not ok: raise RuntimeError(message)
def stable(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def unique_json(text):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    return json.loads(text,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))


def feedback(text,computed):
    """Only an error category and optional first record index; never gold values.
    computed must be derived by replaying the presented protocol, not looked up labels.
    """
    try: pred=unique_json(text)
    except (ValueError,TypeError): return {'code':'JSON_PARSE_ERROR'}
    if not isinstance(pred,dict) or set(pred)!={'is_valid','state_changes','first_invalid_step'}:
        return {'code':'SCHEMA_ERROR'}
    changes=pred['state_changes'];invalid=pred['first_invalid_step']
    if type(pred['is_valid'])is not bool or not isinstance(changes,list) or not (invalid is None or type(invalid)is int and invalid>=1):
        return {'code':'SCHEMA_ERROR'}
    for c in changes:
        if not isinstance(c,dict) or set(c)!={'step','from','to'} or type(c['step'])is not int or c['step']<1 or type(c['from'])is not str or type(c['to'])is not str:
            return {'code':'SCHEMA_ERROR'}
    gold_changes=computed['state_changes']
    for i,(a,b) in enumerate(zip(changes,gold_changes),1):
        if a!=b: return {'code':'STATE_RECORD_MISMATCH','first_record_index':i}
    if len(changes)!=len(gold_changes):
        return {'code':'STATE_RECORD_COUNT_MISMATCH','first_record_index':min(len(changes),len(gold_changes))+1}
    if pred['is_valid']!=computed['is_valid']: return {'code':'VALIDITY_MISMATCH'}
    if invalid!=computed['first_invalid_step']: return {'code':'INVALID_STEP_MISMATCH'}
    return {'code':'PASS'}


def revision_messages(original,y0,arm,fb):
    need(arm in ARMS,'Unknown arm')
    need([m['role'] for m in original]==['system','user'],'Original task must have no reference')
    suffix=('External verification: not provided.' if arm=='self_review' else
            'External rule-verifier report: '+stable(fb))
    instruction=('Review your previous answer once against the protocol and ordered events. '
        'Check every state record, the validity judgment, and first_invalid_step. '
        'Return exactly one complete JSON object in the originally requested schema. '
        'If the answer is correct, preserve it; otherwise revise it. '
        'Do not include markdown, an explanation, or a separate review report.\n'+suffix)
    return [dict(m) for m in original]+[{'role':'assistant','content':y0},{'role':'user','content':instruction}]


def self_test():
    gold={'is_valid':False,'first_invalid_step':2,'state_changes':[{'step':1,'from':'S0','to':'S1'}]}
    cases=[(stable(gold),'PASS'),('bad','JSON_PARSE_ERROR'),('[]','SCHEMA_ERROR'),
      ('{"is_valid":true,"is_valid":false}','JSON_PARSE_ERROR'),
      (stable(dict(gold,is_valid=1)),'SCHEMA_ERROR'),
      (stable(dict(gold,is_valid=True)),'VALIDITY_MISMATCH'),
      (stable(dict(gold,first_invalid_step=3)),'INVALID_STEP_MISMATCH'),
      (stable(dict(gold,state_changes=[])),'STATE_RECORD_COUNT_MISMATCH'),
      (stable(dict(gold,state_changes=[{'step':1,'from':'S0','to':'S2'}])),'STATE_RECORD_MISMATCH'),
      (stable(dict(gold,state_changes=[{'step':True,'from':'S0','to':'S1'}])),'SCHEMA_ERROR')]
    for text,code in cases:
        result=feedback(text,gold);need(result['code']==code,'Feedback category mismatch')
        need(set(result)<={'code','first_record_index'},'Answer leakage in feedback')
    task=[{'role':'system','content':'S'},{'role':'user','content':'TASK'}]
    a=revision_messages(task,stable(gold),ARMS[0],{'code':'PASS'})
    b=revision_messages(task,stable(gold),ARMS[1],{'code':'PASS'})
    need(a[:3]==b[:3] and a[-1]!=b[-1] and len(a)==4,'Paired initial history differs')
    try: revision_messages(task,stable(gold),'bad',{})
    except RuntimeError: pass
    else: raise AssertionError('Unknown arm accepted')
    print('R5_01_CPU_SELF_TEST_PASS (12 constructed checks; no model/GPU)')

if __name__=="__main__":self_test()
