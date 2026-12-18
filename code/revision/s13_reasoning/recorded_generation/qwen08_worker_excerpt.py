"""Reference excerpt, not a standalone runner. Exact function bodies from qwen08_worker.py.
Requires the original bound runtime and module globals; see ../README.md.
"""
import time

def capture(runtime,inp,job,ph,controls):
    mode=job.rsplit('_',1)[1];start=time.monotonic()
    row={k:inp[k] for k in ('trace_id','protocol_id','pair_id','actual_length')}
    row.update(job=job,plan_hash=ph,adapter_sha256=Q.ADAPTER if job.startswith('sft') else None,prompt_ids=inp[mode+'_ids'])
    ids=[]
    try:
        ids,seconds=runtime.generate_ids(row['prompt_ids'],Q.CAP,True,False)
        boundary=Q.native(ids,mode,controls)
        text=runtime.tokenizer.decode(boundary['scoring_ids']) if boundary['scoring_ids'] is not None else None
        raw=runtime.tokenizer.decode(ids)
    except Exception as exc:
        row.update(status='generation_error',error={'type':type(exc).__name__,'message':str(exc)[:2000]},
                   generated_token_ids=ids,raw_prediction=None,scoring_text=None,native_boundary=None,
                   budget_hit=len(ids)==Q.CAP,latency_seconds=time.monotonic()-start)
        return row,exc
    row.update(status='generated',error=None,generated_token_ids=ids,raw_prediction=raw,scoring_text=text,
               native_boundary=boundary,budget_hit=len(ids)==Q.CAP,latency_seconds=seconds)
    Q.validate(row,inp,job,ph,controls)
    return row,None


def adapter_guard(runtime):
    return {n:(id(p),p._version) for n,p in runtime.model.named_parameters() if 'lora_' in n}


def check_guard(runtime,guard):
    runtime.frozen_check()
    Q.need(adapter_guard(runtime)==guard,'Inference changed adapter parameter versions')
    Q.need(all(p.grad is None for p in runtime.model.parameters()),'Inference accumulated gradients')
