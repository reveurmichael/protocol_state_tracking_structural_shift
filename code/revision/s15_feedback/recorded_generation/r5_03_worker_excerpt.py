"""Reference excerpt, not a standalone runner. Exact function bodies from r5_03_worker.py.
Requires the original bound runtime and module globals; see ../README.md.
"""
import time

def capture(runtime,request,ordinal,bhash,controls,native,generate):
    start=time.monotonic();ids=[]
    row={k:request[k] for k in F.IDENTITY_KEYS}|{'schema':'R5_03_REVISION_V1','ordinal':ordinal,'binding_sha256':bhash,
        'request_sha256':F.digest(request),'adapter_sha256':None}
    try:
        ids,seconds=generate(runtime,request['prompt_ids'],F.CAP,True,False)
        boundary=native(ids,'off',controls)
        text=runtime.tokenizer.decode(boundary['scoring_ids']) if boundary['scoring_ids'] is not None else None
        raw=runtime.tokenizer.decode(ids)
    except Exception as exc:
        row.update(status='generation_error',error={'type':type(exc).__name__,'message':str(exc)[:2000]},generated_token_ids=ids,
            scoring_text=None,raw_prediction=None,native_boundary=None,budget_hit=len(ids)==F.CAP,latency_seconds=time.monotonic()-start)
        F.validate(row,request,ordinal,bhash,controls,native)
        return row,exc
    row.update(status='generated',error=None,generated_token_ids=ids,scoring_text=text,raw_prediction=raw,native_boundary=boundary,
        budget_hit=len(ids)==F.CAP,latency_seconds=seconds)
    F.validate(row,request,ordinal,bhash,controls,native);return row,None
