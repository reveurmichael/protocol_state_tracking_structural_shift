"""Independent N2 clean-only extension. CPU freeze -> GPU preflight -> formal run.

New seeds42/43/45 x768; old seeds44/46 clean reused read-only. No interventions,
training or old-result modification. Run/analyzer identities bound before GPU.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from importlib import metadata
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

NEW_MODELS=('seed42','seed43','seed45')
OLD_MODELS=('seed44','seed46')
HASHES={
 'inventory':('A5_N2_N3_inventory.py','084aca3f22f69f10837501a37e2796b672a2bd2234e71bb0dd1ef9e494dafc35'),
 'joint':('A5_S1_analyze_joint_errors.py','8f06d585c4c3849d669632fa48ceb3a4b932886761d93f5e018164eb4b297e41'),
 'strict':('A5_E0_2b_score_audit.py','d162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060'),
 'semantic':('A5_E1_run_pilot_v2.py','bc880a17bcef153bae777292244e8702a91eb292e0b9ceb0b3cb13749e596473'),
 'runtime':('A5_E0_3_runtime_check_v2.py','029d6fddc706f13a40ea89b46c60c7b5ec4e32392e7d819bb6c9e81ea2e99f12'),
 'scan':('A5_E2_scan_layer_groups.py','d416ad17b9713128cd296b30f312c2a3957e73875b172b11af0c4e4603d794c5'),
 'confirm':('A5_E2_run_confirmation.py','6d2784cd30b7c55ed2f305c1b7191202a79ae6d12790848daf3dbb82ef9d17f9'),
 'preflight':('A5_E3_runtime_preflight.py','5e31010a6954bd772ed779a8cde0c5df1370bce886ccddcb5cdca1d39df2e840'),
 'native':('A5_N1_runtime.py','a9bf6e44a290fb5cfa9bb979c4a16deb8347de837cdb7f3f2195e56b7be038a9'),
}
# N1 native helper is also checked against its archived implementation binding.
# No N1 load()/worker entry is called.


def need(ok,msg):
    if not ok:raise ValueError(msg)


def stable(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value):
    return hashlib.sha256(stable(value).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        d={}
        for k,v in pairs:need(k not in d,'Duplicate JSON key');d[k]=v
        return d
    def bad(x):raise ValueError('Nonfinite JSON '+x)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=unique,parse_constant=bad)


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def load_module(path,expected):
    path=Path(path);need(sha(path)==expected,'Implementation hash mismatch: '+str(path))
    name='n2_bound_'+path.stem
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def info(path):
    p=Path(path).resolve();return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}


def select_bridge(groups,inputs,refs):
    chosen=[]
    for stratum in sorted({g['stratum'] for g in groups}):
        tids={t for g in groups if g['stratum']==stratum for t in g['trace_ids']}
        for length in (4,8):
            pair=min(inputs[t]['pair_id'] for t in tids if inputs[t]['actual_length']==length)
            members=sorted(t for t in tids if inputs[t]['pair_id']==pair)
            need(len(members)==2 and {refs[t]['gold']['is_valid'] for t in members}=={True,False},'Bridge pair not complete')
            chosen.extend(members)
    need(len(chosen)==len(set(chosen))==12,'Bridge selection mismatch')
    return chosen


def source_context(invpath,n3path,audit):
    I=load_module(Path(__file__).parent/HASHES['inventory'][0],HASHES['inventory'][1])
    I.manifest(invpath.parent,audit)
    inv=read(audit.check(invpath))
    need(inv['status']=='N2_N3_SOURCES_AND_COVERAGE_PASS_NOT_FROZEN' and not inv['source_issues'],'Inventory not PASS')
    for item in inv['inspected_source_files']:audit.bound(item)
    I.manifest(n3path.parent,audit)
    n3=read(audit.check(n3path));receipt=read(n3path.parent/'analysis_complete.json')
    need(n3['status']==receipt['status']=='N3_ID_SENSITIVITY_ANALYZED' and
         receipt['scored_ID_outputs']==1800 and receipt['new_inference_outputs']==0,'N3 incomplete')
    for name,h in receipt['files_sha256'].items():audit.check(n3path.parent/I.filename(name),h)
    np=read(n3path.parent/'analysis_plan.json')
    need(digest(np['plan'])==np['plan_hash']==n3['plan_hash']==receipt['plan_hash'],'N3 plan mismatch')
    need(np['plan']['first_step_inventory']['sha256']==sha(invpath),'N3 belongs to another inventory')
    frozen=Path(inv['arguments']['n1_frozen']);oldrun=Path(inv['arguments']['n1_run'])
    plan,inputs,refs,tokens,_=I.check_n1_data(frozen,audit)
    oldconfig,_=I.check_n1_clean(oldrun,inputs,refs,tokens,audit)
    groups=read(frozen/'protocol_groups.json')
    texts={x['trace_id']:x['messages'][2]['content'] for x in I.rows(frozen/'audited_candidates.jsonl')}
    identity=deepcopy(plan['model_identity'])
    for model,mi in inv['models'].items():
        weight=audit.bound(mi['adapter_weight']);conf=audit.bound(mi['adapter_config'])
        need(weight.parent==conf.parent,'Adapter file directories differ')
        identity['adapters'][model]={'path':str(weight.parent),'weight_sha256':sha(weight),'config_sha256':sha(conf)}
    for name,h in identity['small_model_files'].items():audit.check(Path(identity['model_path'])/name,h)
    for model in NEW_MODELS:
        for item in inv['models'][model]['historical_predictions'].values():audit.bound(item)
    sources=oldconfig['engineering_sources']
    for item in sources:audit.bound(item)
    def source_by_name(name):
        found=[x for x in sources if Path(x['path']).name==name]
        need(len(found)==1,'Ambiguous engineering source '+name);return Path(found[0]['path'])
    all_smoke=I.index(I.rows(source_by_name('inputs.jsonl')))
    all_refs=I.index(I.rows(source_by_name('references.jsonl')))
    old_tokens=I.index(read(source_by_name('tokenization.json'))['inputs'])
    tids=oldconfig['engineering_trace_ids']
    need(len(tids)==len(set(tids))==12,'Engineering selection mismatch')
    smoke={t:all_smoke[t] for t in tids};smoke_refs={t:all_refs[t] for t in tids}
    smoke_tokens={t:old_tokens[t] for t in tids};historical={}
    for model in NEW_MODELS:
        historical[model]={}
        for split in sorted({r['split'] for r in smoke.values()}):
            path=audit.bound(inv['models'][model]['historical_predictions'][split])
            for row in I.rows(path):
                t=row['trace_id']
                if t in smoke:
                    need(t not in historical[model] and stable(row['label'])==stable(smoke_refs[t]['label']),'Historical smoke label/ID mismatch')
                    historical[model][t]=row['raw_prediction']
        need(len(historical[model])==12 and all(isinstance(x,str) for x in historical[model].values()),'Missing historical smoke output')
    for row in smoke.values():
        need(digest(row['messages'])==row['messages_sha256'],'Engineering input hash mismatch')
        need([m['role'] for m in row['messages']]==['system','user'],'Engineering assistant leakage')
    environment={k:v['N1_expected'] for k,v in inv['environment'].items()}
    check_environment(environment)
    return {'I':I,'inv':inv,'out':None,'oldrun':oldrun,'frozen':frozen,'plan':plan,
        'runtime':identity,'inputs':inputs,'refs':refs,'tokens':tokens,'groups':groups,
        'reference_texts':texts,'smoke':smoke,'smoke_refs':smoke_refs,'smoke_tokens':smoke_tokens,
        'historical':historical,'bridge_ids':select_bridge(groups,inputs,refs),
        'environment':environment,'oldconfig':oldconfig}


def check_environment(expected):
    for name,v in expected.items():
        actual=list(sys.version_info[:2]) if name=='python_major_minor' else metadata.version(name)
        need(actual==v,'Environment changed: '+name+' expected='+str(v)+' actual='+str(actual))


def frozen_helpers(ctx,folder):
    result={}
    for key,(name,h) in HASHES.items():
        if key=='native':need(h==ctx['oldconfig']['implementation_files'][name]['sha256'],'N1 native helper binding differs')
        result[key]=load_module(folder/name,h)
    result['old']=result['semantic']
    result['analyzer']=load_module(folder/'A5_N2_analyze.py',sha(folder/'A5_N2_analyze.py'))
    return result


def freeze(args):
    need(args.inventory and args.n3_report,'--freeze requires --inventory and --n3-report')
    out=args.output_dir.resolve();need(not out.exists(),'Choose a new output directory; existing run preserved')
    I=load_module(Path(__file__).parent/HASHES['inventory'][0],HASHES['inventory'][1]);audit=I.Audit()
    ctx=source_context(args.inventory.resolve(),args.n3_report.resolve(),audit)
    ctx['helpers']=frozen_helpers(ctx,Path(__file__).parent)
    tests=engineering_tests(ctx['helpers']['native'])
    analyzer_tests=ctx['helpers']['analyzer'].self_tests()
    strict_tests=ctx['helpers']['strict'].self_test()
    need(strict_tests['passed']==strict_tests['total'],'Frozen scorer tests failed')
    need(analyzer_tests['passed']==analyzer_tests['total'],'Analyzer tests failed')
    print(f"Binding tests: runtime {tests['passed']}/{tests['total']}; analyzer {analyzer_tests['passed']}/{analyzer_tests['total']}; scorer {strict_tests['passed']}/{strict_tests['total']} PASS (constructed only)",flush=True)
    implementation={Path(__file__).name:info(__file__),'A5_N2_analyze.py':info(Path(__file__).with_name('A5_N2_analyze.py'))}
    for key,(name,h) in HASHES.items():
        if key=='native':need(h==ctx['oldconfig']['implementation_files'][name]['sha256'],'N1 native helper binding differs')
        implementation[name]=info(audit.check(Path(__file__).parent/name,h))
    config={'stage':'N2_FIVE_FIXED_CHECKPOINT_CLEAN_EXTENSION','version':1,
        'inventory':info(args.inventory),'n3_report':info(args.n3_report),
        'source_files':list(audit.files.values()),'implementation_files':implementation,
        'N1_plan_hash':I.PLAN_HASH,'new_models':list(NEW_MODELS),'reused_models':list(OLD_MODELS),
        'condition':'clean','formal_new_outputs':2304,'combined_records':3840,'protocol_groups':96,
        'engineering_original_ids':list(ctx['smoke']),'bridge_ids':ctx['bridge_ids'],
        'engineering_outputs':96,'engineering_selection':'Original frozen12; bridge lexicographically first complete pair per N1 stratum/length, input-only selection.',
        'runtime':ctx['runtime'],'environment':ctx['environment'],
        'generation':{'max_new_tokens':256,'do_sample':False,'enable_thinking':False,'prompt_cap':1024,
                      'truncation':False,'pad':'tokenizer.eos_token_id','use_cache':True},
        'statistics':{'bootstrap_reps':20000,'bootstrap_seed':2026111905,'strata':3,'groups_per_stratum':32,
            'shared_protocol_draws_across_all_checkpoints_and_lengths':True,'interval':95,'descriptive_only':True},
        'resume_policy':'Validate all saved identities; interrupted formal job replay first saved sample, keep extra replay separate; never regenerate malformed answers.',
        'scope':'Five fixed checkpoints on the same96groups. New coverage after N1, not retrospective five-model confirmation.',
        'self_tests':{'runtime':tests,'analyzer':analyzer_tests,'strict':strict_tests}}
    audit.recheck();out.mkdir(parents=True)
    atomic(out/'run_config.json',{'config_hash':digest(config),'configuration':config})
    atomic(out/'binding_tests.json',config['self_tests'])
    print('N2_RUNNER_AND_ANALYZER_BOUND',flush=True)
    print('config_hash:',digest(config),flush=True)
    print('New formal: 2304; reuse: 1536; engineering: 96; GPU/model inference: NOT RUN.',flush=True)
    print('Next: --preflight; --run is gated by all five engineering receipts.',flush=True)
    print('Saved:',out/'run_config.json',flush=True)


def context(out,verify_all=True):
    out=Path(out).resolve();envelope=read(out/'run_config.json');cfg=envelope['configuration']
    need(digest(cfg)==envelope['config_hash'] and cfg['stage']=='N2_FIVE_FIXED_CHECKPOINT_CLEAN_EXTENSION','Configuration hash/stage mismatch')
    need(cfg['new_models']==list(NEW_MODELS) and cfg['reused_models']==list(OLD_MODELS) and cfg['formal_new_outputs']==2304,'N2 scope mismatch')
    for name,item in cfg['implementation_files'].items():need(sha(item['path'])==item['sha256'],'Bound implementation changed: '+name)
    need(Path(cfg['implementation_files'][Path(__file__).name]['path']).resolve()==Path(__file__).resolve(),'Runner path differs from binding')
    I=load_module(cfg['implementation_files']['A5_N2_N3_inventory.py']['path'],HASHES['inventory'][1]);audit=I.Audit()
    if verify_all:
        for item in cfg['source_files']:audit.bound(item)
    ctx=source_context(Path(cfg['inventory']['path']),Path(cfg['n3_report']['path']),audit)
    need(stable(ctx['runtime'])==stable(cfg['runtime']) and ctx['bridge_ids']==cfg['bridge_ids'] and
         list(ctx['smoke'])==cfg['engineering_original_ids'],'Bound model/engineering inputs changed')
    ctx.update(out=out,config=cfg,config_hash=envelope['config_hash'])
    ctx['helpers']=frozen_helpers(ctx,Path(__file__).parent)
    return ctx


def hash_base(ctx):
    guards={}
    for i,(name,item) in enumerate(ctx['runtime']['base_weights'].items(),1):
        p=Path(ctx['runtime']['model_path'])/name;before=p.stat()
        print(f'Checking base content {i}/5: {name}',flush=True)
        need(sha(p)==item['sha256'],'Base shard content mismatch')
        after=p.stat();need((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Base changed during hashing')
        guards[name]={'bytes':after.st_size,'mtime_ns':after.st_mtime_ns}
    return guards


def runtime_for(ctx,launch):
    need(launch['config_hash']==ctx['config_hash'],'Launch identity mismatch')
    runtime=deepcopy(ctx['runtime']);guards=launch['base_guards']
    need(set(guards)==set(runtime['base_weights']),'Missing fresh base guards')
    for name,item in guards.items():
        p=Path(runtime['model_path'])/name;s=p.stat()
        need(s.st_size==item['bytes'] and s.st_mtime_ns==item['mtime_ns'],'Base changed after full hash')
        runtime['base_weights'][name].update(item)
    return runtime


def load_gpu(ctx,model_id,folder,launch):
    h=ctx['helpers'];old=h['old']
    sh=SimpleNamespace(d=SimpleNamespace(old=old,runtime=h['runtime']),scan=h['scan'])
    model,tokenizer,entries,device,torch=h['confirm'].load_model(runtime_for(ctx,launch),model_id,folder,sh)
    return model,tokenizer,entries,device,torch


def prepare(ctx,tokenizer):
    R=ctx['helpers']['native']
    formal=R.tokenized(tokenizer,list(ctx['inputs'].values()),ctx['tokens'],ctx['refs'],ctx['reference_texts'])
    original=R.tokenized(tokenizer,list(ctx['smoke'].values()),ctx['smoke_tokens'],ctx['smoke_refs'])
    return formal,original


def check_unchanged(ctx,model_id,entries,launch,model):
    ctx['helpers']['scan'].assert_scales(entries)
    current=ctx['helpers']['scan'].inventory(model)
    signature=lambda xs:[(e['name'],e['adapter'],e['original_scale']) for e in xs]
    need(signature(current)==signature(entries),'Adapter module identity changed')
    status=ctx['helpers']['runtime'].adapter_status(model)
    need(status['all_enabled'] and status['all_unmerged'],'Adapter disabled or merged during clean run')
    a=ctx['runtime']['adapters'][model_id]
    for name,k in [('adapter_model.safetensors','weight_sha256'),('adapter_config.json','config_sha256')]:
        need(sha(Path(a['path'])/name)==a[k],'Adapter content changed')
    runtime_for(ctx,launch)


def preflight_receipt(ctx,model):
    folder=ctx['out']/'engineering'/model;marker=read(folder/'complete.json')
    need(marker['status']=='N2_ENGINEERING_PASS' and marker['config_hash']==ctx['config_hash'] and marker['model']==model,'Engineering receipt mismatch')
    expected=24 if model in NEW_MODELS else 12
    need(marker['engineering_outputs']==expected,'Engineering count mismatch')
    files={str(p.relative_to(folder)).replace('\\','/'):p for p in folder.rglob('*.json') if p.name not in ('complete.json','error.json')}
    need(set(files)==set(marker['files_sha256']),'Engineering file set changed')
    for name,p in files.items():need(sha(p)==marker['files_sha256'][name],'Engineering file bytes changed')
    r=read(folder/'report.json')
    need(r['config_hash']==ctx['config_hash'] and r['model']==model and r['engineering_outputs']==expected and
         r['repeat_checked'] is (model in NEW_MODELS),'Engineering report/receipt mismatch')
    need(r['status']=='N2_ENGINEERING_PASS' and r['source_match_count']==12 and r['formal_output_count']==0 and
         r['tokenization_checked']==768 and r['adapter_files_unchanged'] is True,'Engineering report incomplete')
    return marker


def preflight_worker(ctx,model_id,launch):
    folder=ctx['out']/'engineering'/model_id
    if (folder/'complete.json').is_file():preflight_receipt(ctx,model_id);return
    need(not folder.exists() or not any(folder.iterdir()),'Partial engineering run preserved; inspect it and use a fresh bound output directory')
    folder.mkdir(parents=True,exist_ok=True)
    model,tok,entries,device,torch=load_gpu(ctx,model_id,folder,launch)
    formal,original=prepare(ctx,tok);R=ctx['helpers']['native'];values={}
    selected=list(ctx['smoke']) if model_id in NEW_MODELS else ctx['bridge_ids']
    prepared=original if model_id in NEW_MODELS else formal
    phases=('clean','repeat') if model_id in NEW_MODELS else ('bridge',)
    for phase in phases:
        values[phase]={}
        for i,tid in enumerate(selected,1):
            g=R.native(ctx,model,tok,prepared[tid],device,torch);R.validate_generation(g,tok)
            need(not g['hit_max_new_tokens'],'Engineering budget hit; inspect and version explicitly')
            values[phase][tid]=g
            atomic(folder/phase/(tid+'.json'),{'config_hash':ctx['config_hash'],'model':model_id,
                'phase':phase,'trace_id':tid,'input_ids_sha256':prepared[tid]['input_ids_sha256'],'generation':g})
            print(f'[{model_id}/{phase}] {i}/12 tokens={g["token_count"]} seconds={g["seconds"]:.1f}',flush=True)
        check_unchanged(ctx,model_id,entries,launch,model)
    if model_id in NEW_MODELS:
        need(R.equal(values['clean'],values['repeat']),'Repeated clean tokens differ')
        matched=sum(values['clean'][t]['raw_prediction']==ctx['historical'][model_id][t] for t in selected)
    else:
        matched=0
        for tid in selected:
            old=read(ctx['oldrun']/'results'/model_id/'clean'/(tid+'.json'))['generation']
            matched+=values['bridge'][tid]['raw_prediction']==old['raw_prediction'] and values['bridge'][tid]['new_tokens']==old['new_tokens']
    atomic(folder/'match_audit.json',{'matched':matched,'total':12,'config_hash':ctx['config_hash']})
    need(matched==12,'Historical/archived replay mismatch; not accepted silently')
    report={'status':'N2_ENGINEERING_PASS','config_hash':ctx['config_hash'],'model':model_id,
        'engineering_outputs':len(selected)*len(phases),'formal_output_count':0,'tokenization_checked':768,
        'source_match_count':matched,'repeat_checked':model_id in NEW_MODELS,'adapter_files_unchanged':True,
        'enabled_unmerged_modules':len(entries),'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/1024**3,
        'full_input_token_hashes':{t:v['input_ids_sha256'] for t,v in formal.items()}}
    atomic(folder/'report.json',report)
    marker={'status':report['status'],'config_hash':ctx['config_hash'],'model':model_id,
        'engineering_outputs':report['engineering_outputs'],'files_sha256':{
          str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in folder.rglob('*.json') if p.name!='error.json'}}
    atomic(folder/'complete.json',marker);print(model_id,'N2_ENGINEERING_PASS',flush=True)


def check_formal(ctx,model,complete=True,tokenizer=None):
    R=ctx['helpers']['native'];folder=ctx['out']/'results'/model/'clean';values={}
    expected={t+'.json' for t in ctx['inputs']}
    paths={p.name:p for p in folder.glob('*.json') if p.name!='complete.json'}
    need(set(paths)<=expected,'Extra formal sample files')
    marker=None
    if complete:
        marker=read(folder/'complete.json')
        need(marker['status']=='COMPLETE' and marker['config_hash']==ctx['config_hash'] and
             marker['condition']=='clean' and marker['adapter_files_unchanged'] is True and
             marker['scales_unchanged'] is True and
             marker['model']==model and marker['count']==768 and set(marker['files_sha256'])==expected and set(paths)==expected,
             'Incomplete formal job')
    for name,p in paths.items():
        if marker:need(sha(p)==marker['files_sha256'][name],'Formal output changed')
        tid=name[:-5];v=read(p)
        R.validate_saved(ctx,v,model,'clean',ctx['inputs'][tid],ctx['tokens'][tid],tokenizer)
        values[tid]=v
    return values


def formal_worker(ctx,model_id,launch):
    need(model_id in NEW_MODELS,'Formal generation only for new checkpoints')
    for m in NEW_MODELS+OLD_MODELS:preflight_receipt(ctx,m)
    folder=ctx['out']/'results'/model_id/'clean'
    if (folder/'complete.json').is_file():check_formal(ctx,model_id);print(model_id,'already COMPLETE',flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    launchdir=Path(tempfile.mkdtemp(prefix=model_id+'_',dir=str(ctx['out']/'invocations')))
    model,tok,entries,device,torch=load_gpu(ctx,model_id,launchdir,launch)
    prepared,_=prepare(ctx,tok);R=ctx['helpers']['native']
    saved=check_formal(ctx,model_id,False,tok)
    if saved:
        tid=next(t for t in ctx['inputs'] if t in saved)
        again=R.native(ctx,model,tok,prepared[tid],device,torch);R.validate_generation(again,tok)
        atomic(launchdir/'resume_replay.json',{'config_hash':ctx['config_hash'],'model':model_id,
            'trace_id':tid,'generation':again,'excluded_from_formal_count':True})
        need(R.equal({tid:again},{tid:saved[tid]['generation']}),'Resume replay differs from saved output')
    start=len(saved)
    for tid,row in ctx['inputs'].items():
        if tid in saved:continue
        g=R.native(ctx,model,tok,prepared[tid],device,torch);R.validate_generation(g,tok)
        v=R.sample(ctx,model_id,'clean',row,prepared[tid],g)
        R.validate_saved(ctx,v,model_id,'clean',row,prepared[tid],tok)
        atomic(folder/(tid+'.json'),v);saved[tid]=v
        if len(saved)%16==0 or len(saved)==1:
            print(f'[{model_id}/clean] {len(saved)}/768 new_this_attempt={len(saved)-start} tokens={g["token_count"]} seconds={g["seconds"]:.1f}',flush=True)
    check_unchanged(ctx,model_id,entries,launch,model)
    atomic(folder/'complete.json',{'status':'COMPLETE','config_hash':ctx['config_hash'],'model':model_id,
        'condition':'clean','count':768,'files_sha256':{t+'.json':sha(folder/(t+'.json')) for t in ctx['inputs']},
        'adapter_files_unchanged':True,'scales_unchanged':True})
    print(model_id,'COMPLETE',flush=True)


def analyze(ctx):
    for model in NEW_MODELS+OLD_MODELS:preflight_receipt(ctx,model)
    saved={m:check_formal(ctx,m) for m in NEW_MODELS}
    I=ctx['I'];audit=I.Audit();I.check_n1_clean(ctx['oldrun'],ctx['inputs'],ctx['refs'],ctx['tokens'],audit)
    for model in OLD_MODELS:
        saved[model]={t:read(ctx['oldrun']/'results'/model/'clean'/(t+'.json')) for t in ctx['inputs']}
    ctx['saved']=saved
    result=ctx['helpers']['analyzer'].analyze(ctx)
    historical=read(ctx['oldrun']/'analysis.json')
    comparisons=0
    for model in OLD_MODELS:
        for sl in ('all','length4','length8'):
            before=historical['conditions'][model]['clean'][sl]['metrics']
            after=result['results'][model][sl]['metrics']
            for metric in sorted(set(before)&set(after)):
                need(all(before[metric][k]==after[metric][k] for k in ('numerator','denominator')),
                     'Reused clean metric not reproduced: '+model+'/'+sl+'/'+metric)
                comparisons+=1
    audit.recheck()
    for item in ctx['config']['source_files']:
        need(sha(item['path'])==item['sha256'],'Bound source changed during analysis: '+item['path'])
    for item in ctx['config']['implementation_files'].values():need(sha(item['path'])==item['sha256'],'Analyzer source changed')
    artifacts=['run_config.json','binding_tests.json','preflight_summary.json','preflight_summary.txt',
               'analysis.json','summary.txt','metrics.csv','scored_outputs.jsonl']
    atomic(ctx['out']/'analysis_complete.json',{'status':'N2_CLEAN_EXTENSION_ANALYZED',
        'config_hash':ctx['config_hash'],'new_native_outputs':2304,'reused_native_outputs':1536,
        'combined_records':3840,'reused_clean_metric_comparisons_passed':comparisons,
        'files_sha256':{name:sha(ctx['out']/name) for name in artifacts}})
    print('N2_CLEAN_EXTENSION_ANALYZED; saved:',ctx['out']/'summary.txt',flush=True)


def controller(args):
    ctx=context(args.output_dir);h=ctx['helpers'];out=ctx['out']
    with h['old'].process_lock(out/'controller.lock'):
        if args.analyze:analyze(ctx);return
        if args.run:
            for m in NEW_MODELS+OLD_MODELS:preflight_receipt(ctx,m)
        guards=hash_base(ctx)
        invocations=out/'invocations';invocations.mkdir(exist_ok=True)
        folder=Path(tempfile.mkdtemp(prefix='launch_',dir=str(invocations)))
        launch={'config_hash':ctx['config_hash'],'base_guards':guards,'phase':'preflight' if args.preflight else 'formal'}
        atomic(folder/'launch.json',launch)
        models=NEW_MODELS+OLD_MODELS if args.preflight else NEW_MODELS
        for model in models:
            cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--output-dir',str(out),
                 '--worker',model,'--phase',launch['phase'],'--launch',str(folder/'launch.json')]
            result=subprocess.run(cmd)
            need(result.returncode==0,'Worker stopped: '+model+'; partial results preserved, inspect worker error report')
        if args.preflight:
            markers={m:preflight_receipt(ctx,m) for m in models}
            summary={'status':'N2_PREFLIGHT_PASS','config_hash':ctx['config_hash'],
                'engineering_outputs':sum(m['engineering_outputs'] for m in markers.values()),
                'formal_outputs':0,'base_content_hashed':5,'models':markers}
            atomic(out/'preflight_summary.json',summary)
            text='\n'.join(['=== N2 CLEAN EXTENSION PREFLIGHT ===','status: N2_PREFLIGHT_PASS',
                'seed42/43/45: original12 clean+repeat and historical output replay PASS.',
                'seed44/46: 12 N1 bridge inputs each match archived clean text and tokens.',
                'All768 frozen prompt/token hashes checked for each checkpoint; base5shards rehashed.',
                'Engineering outputs:96; formal outputs:0. Next: --run.'])+'\n'
            (out/'preflight_summary.txt').write_text(text,encoding='utf-8');print(text,flush=True)
        else:analyze(ctx)


def engineering_tests(R):
    passed=[]
    ctx={'config_hash':'C','refs':{'t':{'gold':{'is_valid':True}}}}
    row={'trace_id':'t','protocol_id':'p','pair_id':'pair','actual_length':4}
    item={'prompt_sha256':'P','input_ids_sha256':'I'}
    g={'new_tokens':[1],'raw_prediction':'malformed','token_count':1,'hit_max_new_tokens':False,'seconds':.2}
    v=R.sample(ctx,'seed42','clean',row,item,g);R.validate_saved(ctx,v,'seed42','clean',row,item)
    passed.append('malformed_output_kept')
    for field in ('config_hash','model','condition','trace_id','input_row_sha256','reference_sha256'):
        x=deepcopy(v);x[field]='wrong'
        try:R.validate_saved(ctx,x,'seed42','clean',row,item)
        except ValueError:passed.append('reject_'+field)
        else:raise ValueError('Missing identity rejection '+field)
    b=deepcopy(g);b.update(new_tokens=[1]*256,token_count=256,hit_max_new_tokens=True)
    R.validate_generation(b);passed.append('formal_limit_hit_retained')
    need(not R.equal({'t':g},{'t':{**g,'new_tokens':[2]}}),'Repeat equality ignores token changes')
    passed.append('repeat_token_difference_detected')
    return {'passed':len(passed),'total':len(passed),'cases':passed,'scope':'constructed only'}


def main():
    sys.dont_write_bytecode=True
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group()
    for name in ('freeze','preflight','run','analyze'):modes.add_argument('--'+name,action='store_true')
    ap.add_argument('--inventory',type=Path);ap.add_argument('--n3-report',type=Path)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--worker',choices=NEW_MODELS+OLD_MODELS,help=argparse.SUPPRESS)
    ap.add_argument('--phase',choices=('preflight','formal'),help=argparse.SUPPRESS)
    ap.add_argument('--launch',type=Path,help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.freeze:freeze(args);return
    if args.worker:
        ctx=context(args.output_dir);need(args.launch and args.phase,'Worker launch missing')
        launch=read(args.launch);need(launch['phase']==args.phase,'Launch phase mismatch')
        old=ctx['helpers']['old']
        with old.process_lock(Path(tempfile.gettempdir())/'a5_n1_cuda0.lock'),old.process_lock(ctx['out']/'worker.lock'):
            try:
                if args.phase=='preflight':preflight_worker(ctx,args.worker,launch)
                else:formal_worker(ctx,args.worker,launch)
            except Exception as exc:
                atomic(ctx['out']/f'error_{args.phase}_{args.worker}.json',{'config_hash':ctx['config_hash'],
                    'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()});raise
        return
    need(args.preflight or args.run or args.analyze,'Choose --freeze, --preflight, --run or --analyze')
    controller(args)


if __name__=='__main__':main()
