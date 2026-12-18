"""Formal training and native evaluation; same packed loader/math policy as passed step05."""
import argparse
import gc
import os
from pathlib import Path
import random
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import qwen07_common as C


def environment():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_HUB_KERNELS='0',
        UNSLOTH_BNB_SHIM='0',UNSLOTH_COMPILE_DISABLE='1',UNSLOTH_RETURN_LOGITS='1',
        UNSLOTH_GGUF_RECOMPUTE_REUSE='0',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')


def runtime_class(ctx):
    # Reuse tested RNG, finite/base guards, train/eval modes and native generation exactly.
    class Runtime(ctx.p05.Runtime):
        def __init__(self,seed,scope):
            import unsloth
            import torch
            import numpy as np
            import peft
            from transformers import AutoModelForCausalLM,get_cosine_schedule_with_warmup
            from unsloth.models import gguf_packed as gp
            from unsloth_zoo.frozen_table_store import UnslothFrozenTableEmbedding
            self.torch,self.np,self.peft=torch,np,peft
            self.p03,self.p04=ctx.p03,ctx.p04
            self.seed,self.scope=seed,scope
            self.binding_hash=C.sha(C.BIND/'binding.json')
            C.need(scope in ('formal','engineering') and seed in (101,102,103),'Bad runtime identity')
            C.need(torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]/1024**3>=29,'Need one GPU with29GiB free')
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            torch.use_deterministic_algorithms(True,warn_only=False)
            torch.cuda.reset_peak_memory_stats()
            print(f'[load] seed{seed}; scope={scope}; fixed packed GGUF/MATH',flush=True)
            with gp.gguf_packed_load(str(ctx.p03.GGUF)):
                model=AutoModelForCausalLM.from_pretrained(str(ctx.p03.GGUF.parent),gguf_file=ctx.p03.GGUF.name,
                    dtype=torch.bfloat16,quantization_config=gp.gguf_packed_quantization_config(),
                    device_map={'':0},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
            C.need(type(model).__name__=='Qwen4ExpForCausalLM' and model.config.num_hidden_layers==40,'Architecture differs')
            C.need(gp.is_gguf_packed_model(model),'Packed GGUF not retained')
            experts=[p for n,p in model.named_parameters() if '.mlp.experts.' in n and n.endswith(('gate_up_proj','down_proj'))]
            C.need(len(experts)==80 and all(getattr(p,'packed_format',None)=='gguf' for p in experts),'Expert representation differs')
            tables=[m for m in model.modules() if isinstance(m,UnslothFrozenTableEmbedding)]
            C.need(len(tables)==1 and tables[0].is_bound and not list(tables[0].parameters()),'Frozen ngram mapping differs')
            C.need(all(p.device.type=='cuda' for p in model.parameters()),'Unexpected CPU/meta parameters')
            for p in model.parameters():p.requires_grad_(False)
            targets=[n for n,_ in model.named_modules() if ctx.p03.attention_target(n)]
            C.need(len(targets)==190,'Attention target coverage differs')
            self.model=peft.get_peft_model(model,peft.LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,bias='none',
                target_modules=targets,task_type='CAUSAL_LM',init_lora_weights=True))
            self.trainable={n:p for n,p in self.model.named_parameters() if p.requires_grad}
            C.need(len(self.trainable)==380 and all('lora_' in n for n in self.trainable),'Trainable tensor coverage differs')
            C.need(all(torch.count_nonzero(p).item()==0 for n,p in self.trainable.items() if 'lora_B' in n),'Fresh LoRA B not zero')
            self.frozen={n:(id(p),p._version) for n,p in self.model.named_parameters() if not p.requires_grad}
            cfg=ctx.plan['training']['optimizer']
            self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=cfg['lr'],betas=tuple(cfg['betas']),
                eps=cfg['eps'],weight_decay=cfg['weight_decay'],foreach=False,fused=False)
            self.scheduler=get_cosine_schedule_with_warmup(self.optimizer,20,612,num_cycles=0.5)
            C.need(self.scheduler.last_epoch==0 and self.optimizer.param_groups[0]['lr']==0,'Scheduler initial state differs')
            self.completed=0;self.consumed=0;self.history=[];self.diagnostics={}
            self.model.config.use_cache=False;self.model.config.output_router_logits=False
            self.rows={s:C.read(C.BIND/(s+'_tokens.json')) for s in ('train','dev')}
            self.train_by={r['trace_id']:r for r in self.rows['train']}
            self.source_rows={r['trace_id']:{'prompt_ids':r['prompt_ids'],'row':r}
                              for split in self.rows.values() for r in split}
            self.tokenizer,_=C.tokenizer(ctx)
            self.initial_base_probe()
            self.set_training()
            ctx.p03.memory(torch,'loaded_'+scope+'_seed'+str(seed))

        def initial_base_probe(self):
            t=self.torch;before=self.rng();self.set_eval()
            prompt=self.rows['train'][0]['prompt_ids'][:32]
            ids=t.tensor([prompt],device='cuda')
            with t.no_grad(),t.autocast('cuda',dtype=t.bfloat16):
                a=self.model(input_ids=ids,attention_mask=t.ones_like(ids),use_cache=False,logits_to_keep=1).logits.detach().cpu()
                with self.model.disable_adapter():
                    b=self.model(input_ids=ids,attention_mask=t.ones_like(ids),use_cache=False,logits_to_keep=1).logits.detach().cpu()
            C.need(t.isfinite(a).all().item() and t.equal(a,b),'Fresh zero adapter does not exactly recover base probe')
            self.restore_rng(before)
            print('[initialization] fresh adapter zero-B and base-logit equivalence PASS',flush=True)

        def capture(self):
            t=self.torch;t.cuda.synchronize()
            C.need(all(p.grad is None for p in self.trainable.values()),'Checkpoint with uncleared gradients')
            return {'adapter':self.cpu_tree(self.peft.get_peft_model_state_dict(self.model)),
                'optimizer':self.cpu_tree(self.optimizer.state_dict()),'scheduler':self.cpu_tree(self.scheduler.state_dict()),
                'rng':self.rng(),'completed':self.completed,'consumed_rows':self.consumed,
                'trainable_names':list(self.trainable),'binding_sha256':self.binding_hash,'plan_hash':C.PLAN_HASH,
                'seed':self.seed,'scope':self.scope,'history':list(self.history),'diagnostics':dict(self.diagnostics)}

        def checkpoint(self,folder):
            folder=Path(folder);folder.mkdir()
            state=self.capture()
            self.torch.save(state,folder/'state.pt')
            self.model.save_pretrained(str(folder/'adapter'),safe_serialization=True,save_embedding_layers=False)
            from safetensors.torch import load_file
            ctx.p05.tree_equal(state['adapter'],load_file(str(folder/'adapter/adapter_model.safetensors')),self.torch,'saved_adapter')
            self.restore_rng(state['rng'])
            C.save(folder/'checkpoint_complete.json',{'status':'QWEN07_CHECKPOINT_COMPLETE','seed':self.seed,'scope':self.scope,
                'binding_sha256':self.binding_hash,'plan_hash':C.PLAN_HASH,'completed':self.completed,'consumed_rows':self.consumed,
                'files_sha256':C.files(folder)})
            print('[checkpoint]',folder,'update',self.completed,flush=True)
            return state

        def restore_checkpoint(self,folder):
            folder=Path(folder);receipt=C.read(folder/'checkpoint_complete.json')
            C.need(receipt['status']=='QWEN07_CHECKPOINT_COMPLETE' and receipt['binding_sha256']==self.binding_hash
                 and receipt['seed']==self.seed and receipt['scope']==self.scope,'Checkpoint scope/seed/binding differs')
            C.verify_map(folder,receipt['files_sha256'])
            state=self.torch.load(folder/'state.pt',map_location='cpu',weights_only=True)
            C.need(state['binding_sha256']==self.binding_hash and state['plan_hash']==C.PLAN_HASH
                 and state['scope']==self.scope and state['seed']==self.seed and state['trainable_names']==list(self.trainable),
                 'Checkpoint internal identity differs')
            C.need(state['completed']==receipt['completed'] and state['consumed_rows']==receipt['consumed_rows'],'Checkpoint cursor differs')
            self.peft.set_peft_model_state_dict(self.model,state['adapter'])
            self.optimizer.load_state_dict(state['optimizer']);self.scheduler.load_state_dict(state['scheduler'])
            self.completed=state['completed'];self.consumed=state['consumed_rows']
            self.history=state['history'];self.diagnostics=state['diagnostics']
            self.optimizer.zero_grad(set_to_none=True);self.restore_rng(state['rng'])
            ctx.p05.tree_equal(state,self.capture(),self.torch,'formal_exact_restore')
            self.restore_rng(state['rng']);self.set_training()
            print('QWEN07_EXACT_CHECKPOINT_RESTORE_PASS',flush=True)

        def update_window(self,window,gradient_path=None,compare_gradients=False):
            t=self.torch
            C.need(window['optimizer_update']==self.completed+1,'Update cursor differs')
            ids=window['trace_ids'];size=window['microbatch_count']
            C.need(len(ids)==size==window['per_example_loss_divisor'] and size in (2,8),'Loss divisor/window differs')
            self.set_training();self.optimizer.zero_grad(set_to_none=True)
            t.cuda.reset_peak_memory_stats();t.cuda.synchronize();start=time.monotonic()
            losses=[];lr=[g['lr'] for g in self.optimizer.param_groups]
            for tid in ids:
                row=self.train_by[tid]
                x=t.tensor([row['input_ids']],device='cuda');y=t.tensor([row['labels']],device='cuda')
                with t.autocast('cuda',dtype=t.bfloat16):
                    out=self.model(input_ids=x,attention_mask=t.ones_like(x),labels=y,use_cache=False)
                    loss=out.loss
                C.need(loss is not None and t.isfinite(loss).item(),'Nonfinite training loss')
                if self.completed==0 and not losses:
                    mask=y[:,1:]!=-100
                    explicit=t.nn.functional.cross_entropy(out.logits[:,:-1][mask].float(),y[:,1:][mask])
                    C.need(t.allclose(loss.detach().float(),explicit.detach(),atol=1e-5,rtol=1e-5),'Answer-only CE differs')
                    del explicit,mask
                losses.append(float(loss.detach()));(loss/size).backward();del x,y,out,loss
            C.need(all(p.grad is not None and t.isfinite(p.grad).all().item() for p in self.trainable.values()),'Missing/nonfinite gradients')
            C.need(any(t.count_nonzero(p.grad).item() for p in self.trainable.values()),'All gradients zero')
            if gradient_path:
                from safetensors.torch import load_file,save_file
                grads={n:p.grad.detach().cpu().clone() for n,p in self.trainable.items()}
                if compare_gradients:ctx.p05.tree_equal(grads,load_file(str(gradient_path)),t,'tail_gradients')
                else:save_file(grads,str(gradient_path))
            norm=t.nn.utils.clip_grad_norm_(list(self.trainable.values()),1.0)
            C.need(t.isfinite(norm).item(),'Nonfinite gradient norm')
            self.optimizer.step();self.scheduler.step();self.optimizer.zero_grad(set_to_none=True)
            self.completed+=1;self.consumed+=size
            C.need(self.scheduler.last_epoch==self.completed,'Scheduler update count differs')
            C.need(all(t.isfinite(p).all().item() for p in self.trainable.values()),'Nonfinite adapter weights')
            self.frozen_check();t.cuda.synchronize()
            result={'update':self.completed,'epoch':window['epoch'],'microbatches':size,'loss_divisor':size,'trace_ids':ids,
                'example_losses':losses,'mean_loss':sum(losses)/size,'gradient_norm':float(norm),'lr_used':lr,
                'lr_next':[g['lr'] for g in self.optimizer.param_groups],'seconds':time.monotonic()-start}
            self.history.append(result)
            print('[train] '+C.stable(result),flush=True)
            if self.completed%20==0 or size==2:ctx.p03.memory(t,'update_'+str(self.completed))
            return result

        def diagnostic(self,label,selected=None):
            t=self.torch;self.set_eval();before=self.rng();losses=[]
            records=selected or self.rows['dev']
            with t.no_grad():
                for row in records:
                    x=t.tensor([row['input_ids']],device='cuda');y=t.tensor([row['labels']],device='cuda')
                    with t.autocast('cuda',dtype=t.bfloat16):out=self.model(input_ids=x,attention_mask=t.ones_like(x),labels=y,use_cache=False)
                    C.need(t.isfinite(out.loss).item(),'Nonfinite diagnostic loss')
                    losses.append(float(out.loss));del x,y,out
            self.restore_rng(before)
            result={'rows':len(records),'trace_ids':[r['trace_id'] for r in records],
                    'per_example_loss':losses,'mean':sum(losses)/len(losses),'selection_use':False}
            self.diagnostics[label]=result;print(f'[dev] {label}: {len(records)} finite losses; diagnostic only',flush=True)
            return result

        def load_adapter(self,folder):
            from safetensors.torch import load_file
            receipt=C.read(Path(folder)/'checkpoint_complete.json')
            C.verify_map(folder,receipt['files_sha256'])
            C.need(receipt['binding_sha256']==self.binding_hash and receipt['seed']==self.seed
                 and receipt['scope']==self.scope,'Evaluation adapter scope/seed differs')
            wanted=load_file(str(Path(folder)/'adapter/adapter_model.safetensors'))
            C.need(wanted and all('lora_' in k for k in wanted),'Not an adapter-only file')
            self.peft.set_peft_model_state_dict(self.model,wanted)
            ctx.p05.tree_equal(wanted,self.cpu_tree(self.peft.get_peft_model_state_dict(self.model)),self.torch,'evaluation_adapter')
            for p in self.model.parameters():p.requires_grad_(False)
            self.set_eval()

        def output(self,expected,condition,adapter_hash):
            self.set_eval();start=time.monotonic()
            header={'schema':'QWEN07_NATIVE_OUTPUT_V1','condition_id':condition,'binding_sha256':self.binding_hash,
                    'adapter_sha256':adapter_hash,**expected}
            ids=[]
            try:
                ids,seconds=self.generate_ids(expected['prompt_ids'])
                boundary=ctx.p05.native_boundary(ids)
                text=self.tokenizer.decode(boundary['scoring_ids']) if boundary['scoring_ids'] is not None else None
                raw_text=self.tokenizer.decode(ids)
            except Exception as exc:
                # Record the failure once and stop this process; resumption skips this ID.
                result=header|{'status':'generation_error','error':{'type':type(exc).__name__,'message':str(exc)[:3000]},
                    'generated_token_ids':ids,'raw_prediction':None,'scoring_text':None,
                    'native_boundary':None,'latency_seconds':time.monotonic()-start,'budget_hit':len(ids)==512}
                return result,exc
            result=header|{'status':'generated','error':None,'generated_token_ids':ids,
                'raw_prediction':raw_text,'scoring_text':text,'native_boundary':boundary,
                'latency_seconds':seconds,'budget_hit':len(ids)==512}
            C.validate_raw(result,expected,condition,self.binding_hash,adapter_hash)
            return result,None
    return Runtime


def engineering(ctx,mode):
    folder=C.PREFLIGHT
    receipt=C.read(folder/'preflight_binding.json')
    C.need(receipt['binding_sha256']==C.sha(C.BIND/'binding.json'),'Engineering source changed')
    selected=C.read(ctx.p06.REAL/'selected_rows.json')
    runtime=runtime_class(ctx)(101,'engineering')
    ids=[r['trace_id'] for r in selected['train']]
    windows=[];offset=0
    for i,n in enumerate((8,8,2),1):
        windows.append({'optimizer_update':i,'epoch':1,'microbatch_count':n,'per_example_loss_divisor':n,'trace_ids':ids[offset:offset+n]});offset+=n
    outputs=[]
    if mode=='continuous':
        runtime.update_window(windows[0]);runtime.update_window(windows[1])
        runtime.checkpoint(folder/'checkpoint2')
        runtime.update_window(windows[2],folder/'tail_gradients.safetensors')
        runtime.diagnostic('engineering_dev12',selected['dev'])
        runtime.checkpoint(folder/'checkpoint3')
    elif mode=='resume':
        C.verify_map(folder,C.read(folder/'continuous_complete.json')['files_sha256'])
        runtime.restore_checkpoint(folder/'checkpoint2')
        runtime.update_window(windows[2],folder/'tail_gradients.safetensors',True)
        runtime.diagnostic('engineering_dev12',selected['dev'])
        old=runtime.torch.load(folder/'checkpoint3/state.pt',map_location='cpu',weights_only=True)
        now=runtime.capture()
        for key in ('adapter','optimizer','scheduler','rng','completed','consumed_rows','trainable_names','seed','scope','diagnostics'):
            ctx.p05.tree_equal(old[key],now[key],runtime.torch,'resumed_'+key)
        for key in ('example_losses','gradient_norm','lr_used','lr_next','trace_ids'):
            C.need(old['history'][-1][key]==now['history'][-1][key],'Next update log differs: '+key)
        print('QWEN07_EXACT_NEXT_UPDATE_STATE_AND_TAIL_GRADIENT_PASS',flush=True)
    else:
        C.verify_map(folder,C.read(folder/'continuous_complete.json')['files_sha256'])
        runtime.load_adapter(folder/'checkpoint3')
    # Original engineering dev prompts, no formal test predictions.
    dev={r['trace_id']:r for r in runtime.rows['dev']}
    for tid in selected['generation_ids']:
        row=dev[tid]
        expected={'split':'engineering_dev','trace_id':tid,'protocol_id':row['protocol_id'],
                  'pair_id':tid.rsplit('_',1)[0],'actual_length':0,'prompt_ids':row['prompt_ids']}
        result,error=runtime.output(expected,'engineering',None)
        C.need(error is None,'Engineering generation failed')
        outputs.append(result)
        print(f'[engineering/{mode}] generated {len(outputs)}/4',flush=True)
    if mode!='continuous':
        expected=C.read(folder/'continuous_generation.json')
        C.need([(r['generated_token_ids'],r['scoring_text']) for r in outputs]==
               [(r['generated_token_ids'],r['scoring_text']) for r in expected],'Fresh process native outputs differ')
    C.save(folder/(mode+'_generation.json'),outputs)
    runtime.frozen_check()
    C.save(folder/(mode+'_complete.json'),{'status':'QWEN07_ENGINEERING_'+mode.upper()+'_PASS',
        'binding_sha256':runtime.binding_hash,'files_sha256':C.files(folder),
        'scope':'engineering_only','formal_outputs':0,'executed_updates':3 if mode=='continuous' else 1 if mode=='resume' else 0})
    print('QWEN07_ENGINEERING_'+mode.upper()+'_PASS',flush=True)


def train(ctx,seed,bhash):
    import shutil
    folder=C.seed_dir(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'seed_complete.json').exists():
        C.seed_complete(seed,bhash);print('Seed already complete:',seed,flush=True);return
    checkpoint_bytes=sum(p.stat().st_size for p in (C.PREFLIGHT/'checkpoint3').rglob('*') if p.is_file())
    C.need(shutil.disk_usage(C.BASE).free>6*checkpoint_bytes+1024**3,'Not enough disk for retained checkpoints of this seed')
    before=ctx.p03.verify_download(True,'seed'+str(seed)+'_before')
    schedule=[r for r in C.rows(C.PLAN/'training_order.jsonl') if r['seed']==seed]
    C.need(len(schedule)==612,'Formal schedule count differs')
    complete=[]
    for path in folder.glob('attempt_*/checkpoint_*/checkpoint_complete.json'):
        rec=C.read(path);C.verify_map(path.parent,rec['files_sha256'])
        C.need(rec['seed']==seed and rec['scope']=='formal' and rec['binding_sha256']==bhash,'Old checkpoint binding differs')
        complete.append((rec['completed'],str(path.parent)))
    C.need(len({n for n,_ in complete})==len(complete),'Duplicate completed checkpoint steps')
    attempt=Path(tempfile.mkdtemp(prefix='attempt_',dir=folder))
    C.save(attempt/'attempt_binding.json',{'binding_sha256':bhash,'seed':seed,'scope':'formal','gguf_before':before})
    runtime=runtime_class(ctx)(seed,'formal')
    if complete:
        n,path=max(complete);runtime.restore_checkpoint(path)
        C.need(runtime.consumed==sum(w['microbatch_count'] for w in schedule[:n]),'Resume schedule cursor differs')
        C.need([r['trace_ids'] for r in runtime.history]==[w['trace_ids'] for w in schedule[:n]],'Resume data history differs')
    else:runtime.diagnostic('epoch0')
    for window in schedule[runtime.completed:]:
        record=runtime.update_window(window);C.append(attempt/'updates.jsonl',record)
        if window['epoch_end']:runtime.diagnostic('epoch'+str(window['epoch']))
        if runtime.completed in ctx.plan['training']['checkpoints_at_updates']:
            runtime.checkpoint(attempt/f'checkpoint_{runtime.completed:06d}')
    C.need(runtime.completed==612 and runtime.consumed==4878,'Formal completion counts differ')
    C.need(any(runtime.torch.count_nonzero(p).item() for n,p in runtime.trainable.items() if 'lora_B' in n),
           'Final adapter remained at zero initialization')
    C.need(set(runtime.diagnostics)=={'epoch0','epoch1','epoch2','epoch3'}
         and all(r['rows']==360 for r in runtime.diagnostics.values()),'Dev diagnostic coverage differs')
    runtime.frozen_check()
    C.save(attempt/'training_history.json',{'updates':runtime.history,'dev':runtime.diagnostics})
    finals=list(folder.glob('attempt_*/checkpoint_000612/checkpoint_complete.json'))
    C.need(len(finals)==1,'Final checkpoint ambiguous')
    del runtime;gc.collect()
    C.need(ctx.p03.verify_download(True,'seed'+str(seed)+'_after')==before,'Base files changed')
    C.context();C.package()
    C.save(folder/'seed_complete.json',{'status':'QWEN07_FORMAL_SEED_TRAINED_FINAL_EPOCH3','seed':seed,
        'binding_sha256':bhash,'completed_updates':612,'consumed_microbatches':4878,
        'final_checkpoint_receipt':finals[0].relative_to(folder).as_posix(),'files_sha256':C.files(folder)})
    print('QWEN07_FORMAL_SEED_TRAINED_FINAL_EPOCH3',seed,flush=True)


def evaluate(ctx,condition,split,bhash):
    C.need(condition in C.CONDITIONS and split in C.SPLITS,'Unplanned evaluation job')
    expected=[r for r in C.read(C.BIND/'evaluation_tokens.json') if r['split']==split]
    C.need(len(expected)==C.SPLITS[split],'Evaluation inputs incomplete')
    seed=101 if condition==C.CONDITIONS[0] else int(condition[-3:])
    adapter_folder=None;adapter_hash=None
    if condition!=C.CONDITIONS[0]:
        adapter_folder,_=C.seed_complete(seed,bhash)
        adapter_hash=C.sha(adapter_folder/'adapter/adapter_model.safetensors')
    folder=C.RUN/'raw'/condition/split;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'job_complete.json').exists():
        C.verify_job(folder,expected,condition,bhash,adapter_hash);return
    before=ctx.p03.verify_download(True,'eval_before')
    recorded=C.rows(folder/'raw_outputs.jsonl',repair=True)
    C.need(len(recorded)<=len(expected),'Too many outcomes')
    for row,inp in zip(recorded,expected):C.validate_raw(row,inp,condition,bhash,adapter_hash)
    if len(recorded)<len(expected):
        runtime=runtime_class(ctx)(seed,'formal')
        if adapter_folder:runtime.load_adapter(adapter_folder)
        runtime.set_eval()
        for inp in expected[len(recorded):]:
            result,error=runtime.output(inp,condition,adapter_hash)
            C.append(folder/'raw_outputs.jsonl',result);recorded.append(result)
            if error:raise RuntimeError('Generation error retained once; worker stopped: '+str(error))
            n=len(recorded)
            if n==1 or n%16==0 or n==len(expected):
                recent=recorded[-16:];avg=sum(r['latency_seconds'] for r in recent)/len(recent)
                print(f'[{condition}/{split}] {n}/{len(expected)} recent_seconds_per_row={avg:.2f} remaining_this_job_minutes={(len(expected)-n)*avg/60:.1f}',flush=True)
        runtime.frozen_check();del runtime;gc.collect()
    C.need(ctx.p03.verify_download(True,'eval_after')==before,'Base files changed during evaluation')
    C.context();C.package()
    C.save(folder/'job_complete.json',{'status':'QWEN07_GENERATION_JOB_COMPLETE','binding_sha256':bhash,
        'rows':len(recorded),'technical_errors':sum(r['status']!='generated' for r in recorded),
        'condition_id':condition,'split':split,'adapter_sha256':adapter_hash,'gguf_before':before,
        'files_sha256':C.files(folder)})
    print('QWEN07_GENERATION_JOB_COMPLETE',condition,split,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',required=True,choices=['continuous','resume','reload','train','evaluate'])
    parser.add_argument('--seed',type=int);parser.add_argument('--condition');parser.add_argument('--split')
    args=parser.parse_args();environment()
    ctx,b,bhash=C.binding(require_ready=args.worker in ('train','evaluate'))
    import unsloth
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.MATH):
        if args.worker in ('continuous','resume','reload'):engineering(ctx,args.worker)
        elif args.worker=='train':train(ctx,args.seed,bhash)
        else:evaluate(ctx,args.condition,args.split,bhash)


if __name__=='__main__':main()
