"""Reference excerpt, not a standalone runner. Exact function bodies from r5_02_runtime.py.
Requires the original bound runtime and module globals; see ../README.md.
"""
import time

def generate_ids(self,prompt,max_new=512,cache=True,force=False):
    from transformers import GenerationConfig
    t=self.torch
    need(0<len(prompt)<=1536,'Generation prompt cap violated')
    cfg=GenerationConfig(do_sample=False,num_beams=1,use_cache=cache,max_new_tokens=max_new,
        min_new_tokens=max_new if force else 0,eos_token_id=None if force else [248046,248044],
        pad_token_id=248044,bos_token_id=None)
    ids=t.tensor([prompt],device='cuda')
    t.cuda.synchronize();start=time.monotonic()
    with t.no_grad():
        sequence=self.model.generate(input_ids=ids,attention_mask=t.ones_like(ids),generation_config=cfg,
                                     logits_to_keep=1,disable_compile=True)
    t.cuda.synchronize()
    need(sequence[0,:len(prompt)].tolist()==prompt,'Generation altered input prefix')
    new=sequence[0,len(prompt):].cpu().tolist()
    need(len(new)<=max_new and (not force or len(new)==max_new),'Generation budget mismatch')
    return new,time.monotonic()-start
