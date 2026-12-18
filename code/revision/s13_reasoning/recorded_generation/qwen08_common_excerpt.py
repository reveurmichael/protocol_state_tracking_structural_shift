"""Reference excerpt, not a standalone runner. Exact function bodies from qwen08_common.py.
Requires the original bound runtime and module globals; see ../README.md.
"""
import time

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
