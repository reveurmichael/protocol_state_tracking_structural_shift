"""N3 CPU-only descriptive ID reweighting and overlap-sensitivity analysis.

All five fixed runs, predeclared five weighting/selection policies, no inference,
training, gold-based output repair, bootstrap, or significance tests. Fractions
preserve exact weight masses; weighted denominators are NOT sample counts.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import traceback

HELPER_HASHES = {
 'A5_N2_N3_inventory.py':'084aca3f22f69f10837501a37e2796b672a2bd2234e71bb0dd1ef9e494dafc35',
 'A5_S1_analyze_joint_errors.py':'8f06d585c4c3849d669632fa48ceb3a4b932886761d93f5e018164eb4b297e41',
 'A5_E0_2b_score_audit.py':'d162cbaab61ef543ec53fc3485f4c3131eb9e272dcc0358c35b7c8ba777b0060',
 'A5_E1_run_pilot_v2.py':'bc880a17bcef153bae777292244e8702a91eb292e0b9ceb0b3cb13749e596473',
 'A5_N1_inventory.py':'f19b8a09fd3c8fb6d4ed156b72e052366c2a00b3b35a64c096046a5fe77813f7',
 'A5_N1_audit_overlap.py':'752b72aeb0cd9836ba664208135516dba89a31c03e04efde18c19cb4c2a9b2ca',
}
POLICIES = ('original_rows','task_equal','class_balanced_task_equal',
            'exclude_train','exclude_train_and_dev')
MODELS = ('seed42','seed43','seed44','seed45','seed46')
CELLS = tuple(r+j for r in 'CWU' for j in 'CWU')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    path=Path(path)
    need(sha(path)==HELPER_HASHES[path.name],'Frozen helper changed/missing: '+str(path))
    name='n3_bound_'+path.stem
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def jsonlines(path,values):
    Path(path).write_text(''.join(stable(v)+'\n' for v in values),encoding='utf-8')


def csvfile(path,values):
    need(bool(values),'Empty CSV')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader();writer.writerows(values)


def ratio(n,d):
    n,d=F(n),F(d)
    need(0<=n<=d,'Invalid weighted masses')
    return {'numerator_weight':str(n),'denominator_weight':str(d),
            'percent':float(100*n/d) if d else None,
            'undefined_reason':'empty_eligible_weight' if not d else None}


def make_weights(keys,gold,selections):
    by_task=defaultdict(list)
    for tid,row in keys.items():
        by_task[row['input_keys']['named_task']].append(tid)
    class_groups=Counter()
    for tids in by_task.values():
        classes={gold[t]['is_valid'] for t in tids}
        need(len(classes)==1,'Identical task has conflicting reference class')
        class_groups[next(iter(classes))]+=1
    need(set(class_groups)=={True,False},'Balanced weighting requires both reference classes')
    result={p:{} for p in POLICIES}
    for tid,row in keys.items():
        n=len(by_task[row['input_keys']['named_task']])
        result['original_rows'][tid]=F(1)
        result['task_equal'][tid]=F(1,n)
        result['class_balanced_task_equal'][tid]=F(1,2*class_groups[gold[tid]['is_valid']]*n)
    for name in ('exclude_train','exclude_train_and_dev'):
        tids=selections[name]
        need(len(tids)==len(set(tids)) and set(tids)<=set(keys),'Invalid selected IDs')
        result[name]={t:F(1) for t in tids}
    need(sum(result['task_equal'].values())==len(by_task),'Task weights do not sum to task count')
    need(sum(result['class_balanced_task_equal'].values())==1,'Balanced weights do not sum to one')
    for label in (True,False):
        need(sum(w for t,w in result['class_balanced_task_equal'].items()
                 if gold[t]['is_valid']==label)==F(1,2),'Balanced class mass mismatch')
    return result


def summarize(scored,weights,mode):
    need(mode in ('semantic','strict'),'Unknown scoring mode')
    need(set(weights)<=set(scored) and all(w>0 for w in weights.values()),'Invalid weight coverage')
    total=sum(weights.values(),F(0))
    def mass(test):
        return sum((w for t,w in weights.items() if test(scored[t])),F(0))
    valid=mass(lambda r:r['gold_valid']);invalid=total-valid
    cells={c:mass(lambda r,c=c:r[mode]['cell']==c) for c in CELLS}
    need(sum(cells.values())==total,'Weighted joint denominator failed')
    rc=sum(cells['C'+j] for j in 'CWU');jc=sum(cells[r+'C'] for r in 'CWU')
    ju=sum(cells[r+'U'] for r in 'CWU');ru=sum(cells['U'+j] for j in 'CWU')
    fr=mass(lambda r:r[mode]['false_rejection']);fa=mass(lambda r:r[mode]['false_acceptance'])
    need(total-jc==fr+fa+ju,'Weighted validity/FR/FA/U identity failed')
    need(rc==mass(lambda r:r[mode]['records_correct']),'Record marginal mismatch')
    need(jc==mass(lambda r:r[mode]['validity_correct']),'Validity marginal mismatch')
    metrics={'StrictEM':ratio(mass(lambda r:r['strict']['complete_correct']),total),
        'V':ratio(jc,total),'R':ratio(rc,total),'joint_fields':ratio(cells['CC'],total),
        'FR':ratio(fr,valid),'FA':ratio(fa,invalid),
        'judgment_unscored':ratio(ju,total),'records_unusable':ratio(ru,total),
        'judgment_unscored_on_valid':ratio(mass(lambda r:r['gold_valid'] and r[mode]['J']=='U'),valid),
        'judgment_unscored_on_invalid':ratio(mass(lambda r:not r['gold_valid'] and r[mode]['J']=='U'),invalid),
        'typed_schema':ratio(mass(lambda r:r['strict']['typed_schema_valid']),total),
        'internal_consistency':ratio(mass(lambda r:r['strict']['internally_consistent']),total),
        'first_invalid_step_on_invalid':ratio(mass(lambda r:not r['gold_valid'] and
                                                 r['strict']['invalid_step_correct']),invalid)}
    metrics.update({'joint_'+c:ratio(v,total) for c,v in cells.items()})
    return {'input_count':len(weights),'valid_count':sum(scored[t]['gold_valid'] for t in weights),
        'invalid_count':sum(not scored[t]['gold_valid'] for t in weights),
        'weight_mass':str(total),'valid_weight_mass':str(valid),'invalid_weight_mass':str(invalid),
        'joint_weight_masses':{c:str(v) for c,v in cells.items()},'metrics':metrics}


def pair_aggregates(scored,keys,selected,semantic_equal=False):
    selected=set(selected)
    need(selected<=set(keys),'Unexpected pair input')
    pairs=defaultdict(list)
    for tid in sorted(selected):
        pairs[keys[tid]['pair_id']].append(tid)
    complete={pid:tids for pid,tids in pairs.items() if len(tids)==2}
    need(all({scored[t]['gold_valid'] for t in tids}=={True,False} and
             len({scored[t]['protocol_id'] for t in tids})==1 for tids in complete.values()),
         'Invalid complete pair')
    signatures={pid:tuple(sorted(keys[t]['input_keys']['named_task'] for t in tids))
                for pid,tids in complete.items()}
    counts=Counter(signatures.values())
    weight={pid:F(1,counts[signatures[pid]]) if semantic_equal else F(1) for pid in complete}
    denominator=sum(weight.values(),F(0))
    numerator=sum((weight[pid] for pid,tids in complete.items()
                   if all(scored[t]['strict']['complete_correct'] for t in tids)),F(0))
    return {'selected_input_count':len(selected),'complete_pair_count':len(complete),
        'unpaired_selected_input_count':len(selected)-2*len(complete),
        'unique_semantic_pairs':len(counts),'weight_policy':'semantic_pair_equal' if semantic_equal else 'original_pair_equal',
        'pair_complete':ratio(numerator,denominator),
        'pair_weights':{pid:str(w) for pid,w in weight.items()},
        'signature_sha256':{pid:hashlib.sha256(stable(sig).encode()).hexdigest() for pid,sig in signatures.items()}}


def verify_original(scored,J,seed):
    expected_errors={'42':2,'43':2,'44':0,'45':1,'46':0}[seed]
    result=J.summarize(list(scored.values()),'semantic')
    metrics=result['metrics']
    for name,value in {'StrictEM':360-expected_errors,'validity':360-expected_errors,
        'records':360,'FR':0,'FA':expected_errors,'pair_complete':180-expected_errors}.items():
        need(metrics[name]['numerator']==value,'Original S1 ID result not reproduced: '+seed+'/'+name)
    need(result['matrix']=={c:(360-expected_errors if c=='CC' else expected_errors if c=='CW' else 0)
                          for c in CELLS},'Original S1 joint cells not reproduced')
    return result


def self_tests(J,strict,semantic):
    passed=[]
    def check(name,ok):
        need(ok,'N3 self-test failed: '+name);passed.append(name)
    def rejects(name,fn):
        try:fn()
        except ValueError:passed.append(name)
        else:raise ValueError('N3 test failed to reject: '+name)
    check('fraction_not_truncated',ratio(F(1,3),F(2,3))['percent']==50)
    check('zero_denominator_NA',ratio(0,0)['percent'] is None)
    gold={'is_valid':True,'state_changes':[{'step':1,'from':'S0','to':'S1'}],'first_invalid_step':None}
    invalid={'is_valid':False,'state_changes':[],'first_invalid_step':1}
    def score(tid,g,raw):
        return J.score_trace('test','fixture',{'trace_id':tid,'protocol_id':'p'},g,'pair',raw,'S0',strict,semantic)
    cells={}
    for r in 'CWU':
        for j in 'CWU':
            pred={'first_invalid_step':None}
            if r!='U':pred['state_changes']=gold['state_changes'] if r=='C' else []
            if j!='U':pred['is_valid']=j=='C'
            item=score(r+j,gold,stable(pred));cells[r+j]=item
            check('joint_cell_'+r+j,item['semantic']['cell']==r+j and item['strict']['cell']==r+j)
    for mode in ('strict','semantic'):
        got=summarize(cells,{t:F(1,3) for t in cells},mode)
        check(mode+'_weighted_matrix_mass',got['weight_mass']=='3' and
              all(v=='1/3' for v in got['joint_weight_masses'].values()))
    cases={'v1':gold,'v2':gold,'v3':gold,'i1':invalid}
    keys={t:{'protocol_id':'p','pair_id':'a' if t in ('v1','i1') else t,
             'input_keys':{'named_task':'same' if t in ('v1','v2') else t,'named_rule':'r'}} for t in cases}
    selection={'exclude_train':['i1'],'exclude_train_and_dev':[]}
    weights=make_weights(keys,cases,selection)
    check('duplicate_group_mass_one',weights['task_equal']['v1']+weights['task_equal']['v2']==1)
    check('balanced_valid_mass_half',sum(w for t,w in weights['class_balanced_task_equal'].items() if cases[t]['is_valid'])==F(1,2))
    scored={t:score(t,g,stable(g) if t!='v2' else 'malformed') for t,g in cases.items()}
    check('U_retained_in_task_denominator',summarize(scored,weights['task_equal'],'semantic')['metrics']['judgment_unscored']['percent']==float(F(100,6)))
    excl=summarize(scored,weights['exclude_train'],'semantic')
    check('invalid_only_FR_NA',excl['metrics']['FR']['percent'] is None and excl['metrics']['FA']['percent']==0)
    check('incomplete_pair_NA',pair_aggregates(scored,keys,['i1'])['pair_complete']['percent'] is None)
    check('empty_selection_NA',summarize(scored,{},'semantic')['metrics']['V']['percent'] is None)
    check('pair_complete_success',pair_aggregates(scored,keys,['v1','i1'])['pair_complete']['percent']==100)
    more_keys=dict(keys);more_keys['i2']={**keys['i1'],'pair_id':'b'}
    more_keys['v2']={**keys['v2'],'pair_id':'b'}
    more_scored=dict(scored);more_scored['i2']=score('i2',invalid,stable(invalid))
    pair=pair_aggregates(more_scored,more_keys,['v1','i1','v2','i2'],True)
    check('pair_mean_retains_duplicate_predictions',pair['pair_complete']['percent']==50 and pair['pair_complete']['denominator_weight']=='1')
    check('CC_not_complete_match',score('x',gold,stable({**gold,'first_invalid_step':2}))['semantic']['cell']=='CC' and
          not score('x',gold,stable({**gold,'first_invalid_step':2}))['strict']['complete_correct'])
    check('aliases_preserved',score('x',gold,'{"valid":true,"trajectory":["S0","S1"]}')['semantic']['cell']=='CC')
    check('initial_not_repaired',score('x',gold,'{"valid":true,"trajectory":["WRONG","S1"]}')['semantic']['R']=='U')
    bad_gold=dict(cases);bad_gold['v2']=invalid
    rejects('same_task_conflicting_label',lambda:make_weights(keys,bad_gold,selection))
    rejects('duplicate_selection',lambda:make_weights(keys,cases,{**selection,'exclude_train':['i1','i1']}))
    rejects('invalid_weight_mass',lambda:ratio(F(2),F(1)))
    return {'passed':len(passed),'total':len(passed),'cases':passed,'scope':'constructed only'}


def execute(args,mods,tests,strict_tests):
    I,J,strict,semantic,H,O=mods
    invpath=args.inventory.resolve()
    parent=invpath.parent.parent
    out=Path(tempfile.mkdtemp(prefix='n3_id_sensitivity_',dir=str(parent)))
    print('Report directory:',out,flush=True)
    audit=I.Audit();audit.check(__file__)
    report={'stage':'N3_ID_weighting_and_overlap_sensitivity','status':'RUNNING',
        'self_tests':tests,'frozen_scorer_self_tests':strict_tests,
        'inference_run':False,'training_run':False,'old_results_modified':False,
        'N2_formal_outputs_generated':0,'N2_ready_for_inference':False,
        'descriptive_only':True,'confidence_intervals_or_tests_run':False,'issues':[]}
    try:
        manifest_members=I.manifest(invpath.parent,audit)
        need({'inventory.json','n3_selected_ids.json','n3_input_keys.jsonl'}<=manifest_members,
             'First-step receipt missing outputs')
        inv=I.read(audit.check(invpath))
        need(inv['status']=='N2_N3_SOURCES_AND_COVERAGE_PASS_NOT_FROZEN' and
             inv['ready_for_inference'] is False and not inv['source_issues'],'First-step inventory not PASS')
        print('Checking first-step bound source bytes ...',flush=True)
        for item in inv['inspected_source_files']:
            audit.bound(item)
        for name in HELPER_HASHES:
            audit.check(args.helper_dir/name,HELPER_HASHES[name])
        root=Path(inv['arguments']['root'])
        source_map={str(Path(item['path']).resolve()):item for item in inv['inspected_source_files']}
        def bound_path(p):
            p=Path(p).resolve()
            need(str(p) in source_map,'Source absent from first-step binding: '+str(p))
            return audit.bound(source_map[str(p)])
        old_keys=I.index(I.rows(invpath.parent/'n3_input_keys.jsonl'))
        keys_by,gold_by,raw_by,initials={},{},{},{}
        for split in ('train','dev','test_id'):
            p=bound_path(root/'datasets/protocol_state_tracking_v1/chat/compact_delta'/f'{split}.jsonl')
            raw_by[split]=I.index(I.rows(p));gold_by[split]={};keys_by[split]={}
            need(len(raw_by[split])==I.COUNTS[split],'Input coverage changed')
            for tid,row in raw_by[split].items():
                prot,events,gold,keys,sys_hash=O.parse_input(row,H)
                pair_id=tid.rsplit('_',1)[0]
                keyrow={'trace_id':tid,'protocol_id':row['protocol_id'],'pair_id':pair_id,'input_keys':keys}
                keys_by[split][tid]=keyrow;gold_by[split][tid]=gold
                if split=='test_id':
                    prior=old_keys[tid]
                    need(stable(prior['input_keys'])==stable(keys) and prior['pair_id']==pair_id and
                         prior['events']==events and prior['system_content_sha256']==sys_hash,
                         'ID key changed since inventory')
                    initials[tid]=prot['initial_state']
            print(f'Reference replay and input keys: {split} PASS',flush=True)
        keys=keys_by['test_id'];gold=gold_by['test_id']
        details,selections=I.n3_coverage(keys_by,gold)
        need(stable(details)==stable(inv['n3_capacity']),'First-step capacity changed')
        need(stable(selections)==stable(I.read(invpath.parent/'n3_selected_ids.json')),'Selected IDs changed')
        weights=make_weights(keys,gold,selections)
        weight_rows=[]
        for policy,ws in weights.items():
            for t,w in sorted(ws.items()):
                weight_rows.append({'policy':policy,'trace_id':t,'protocol_id':keys[t]['protocol_id'],
                    'named_task':keys[t]['input_keys']['named_task'],'gold_valid':gold[t]['is_valid'],
                    'row_weight_fraction':str(w)})
        jsonlines(out/'row_weights.jsonl',weight_rows)
        dump(out/'selected_ids.json',selections)
        plan={'stage':'N3_posthoc_descriptive_analysis','models':list(MODELS),'policies':list(POLICIES),
            'first_step_inventory':audit.files[str(invpath)],'capacity':details,
            'weight_file_sha256':sha(out/'row_weights.jsonl'),'selections_sha256':sha(out/'selected_ids.json'),
            'helper_hashes':HELPER_HASHES,'analyzer_sha256':sha(__file__),
            'metric_policy':'StrictEM uses E0.2b; semantic V/R/FR/FA and 9 cells use E1 mapping; strict counterparts retained.',
            'weighted_denominators':'Exact Fraction masses; fractions are weights, not counts; U retained.',
            'pair_policy':'Report original180, semantic-pair-equal104, exclude-train complete6, exclude-train-dev0 separately.',
            'no_intervals_or_significance_tests':True,'known_results':'Original ID results already inspected; post-hoc descriptive analysis, not preregistered confirmation.',
            'defined_before_this_script_scores_model_answers':True}
        plan_hash=I.digest(plan)
        dump(out/'analysis_plan.json',{'plan_hash':plan_hash,'plan':plan})
        report.update(plan_hash=plan_hash,capacity=details,results={},pairs={})
        records=[];metric_rows=[];pair_rows=[]
        for model in MODELS:
            seed=model.removeprefix('seed')
            item=inv['models'][model]['historical_predictions']['test_id']
            pred=I.index(I.rows(audit.bound(item)))
            I.prediction_coverage(list(pred.values()),raw_by['test_id'],gold)
            scored={t:J.score_trace(seed,'test_id',row,gold[t],keys[t]['pair_id'],
                pred[t]['raw_prediction'],initials[t],strict,semantic) for t,row in raw_by['test_id'].items()}
            original=verify_original(scored,J,seed)
            report['results'][model]={}
            for policy,ws in weights.items():
                value={mode:summarize(scored,ws,mode) for mode in ('semantic','strict')}
                report['results'][model][policy]=value
                for mode,v in value.items():
                    for metric,m in v['metrics'].items():
                        metric_rows.append({'model':model,'policy':policy,'scoring':mode,'metric':metric,
                            'input_count':v['input_count'],'valid_count':v['valid_count'],'invalid_count':v['invalid_count'],
                            **m})
            # Equality of raw-row aggregation against the prior S1 implementation.
            for new,old in [('StrictEM','StrictEM'),('V','validity'),('R','records'),('FR','FR'),('FA','FA')]:
                need(report['results'][model]['original_rows']['semantic']['metrics'][new]['percent']==
                     original['metrics'][old]['percent'],'Raw-row aggregation does not reproduce S1')
            pair_results={
                'original_pairs':pair_aggregates(scored,keys,keys),
                'semantic_pair_equal':pair_aggregates(scored,keys,keys,True),
                'exclude_train_complete_pairs':pair_aggregates(scored,keys,selections['exclude_train']),
                'exclude_train_and_dev_complete_pairs':pair_aggregates(scored,keys,selections['exclude_train_and_dev'])}
            report['pairs'][model]=pair_results
            for policy,v in pair_results.items():
                pair_rows.append({'model':model,'policy':policy,'complete_pair_count':v['complete_pair_count'],
                    'unique_semantic_pairs':v['unique_semantic_pairs'],
                    'unpaired_selected_input_count':v['unpaired_selected_input_count'],**v['pair_complete']})
            records.extend(dict(r,named_task=keys[t]['input_keys']['named_task'],raw_prediction=pred[t]['raw_prediction'])
                           for t,r in sorted(scored.items()))
            print(f'{model}: original ID scores reproduced; 5 policies and 4 separate pair tables computed.',flush=True)
        report['limitations']=[
            'Known historical ID inputs; no new model outputs or independent test population.',
            'Task-equal has23 valid and104 invalid tasks; class-balanced weighting is separate.',
            '27 train/dev-unmatched inputs are invalid-only and use previously seen rule tables.',
            'N/A is not zero. FR and pair accuracy undefined on the invalid-only subset.',
            'Semantic CC is not necessarily StrictEM. Incomplete pairs excluded only from pair denominator, not input metrics.',
            'Weight/selection differences are compositional descriptions, not proof of memorization or a causal training effect.',
            'Five fixed checkpoints are not independent test datasets. N2 GPU runner/preflight still pending.']
        need(not any(n in sys.modules for n in ('torch','transformers','peft')),'Unexpected model-library import')
        print('Rechecking bound source bytes ...',flush=True);audit.recheck()
        jsonlines(out/'scored_outputs.jsonl',records)
        csvfile(out/'metrics.csv',metric_rows);csvfile(out/'pair_metrics.csv',pair_rows)
        report['status']='N3_ID_SENSITIVITY_ANALYZED'
    except Exception as exc:
        report['status']='N3_ANALYSIS_INCOMPLETE'
        report['issues'].append(type(exc).__name__+': '+str(exc))
        report['traceback']=traceback.format_exc()
    report['source_files']=list(audit.files.values())
    dump(out/'report.json',report)
    lines=['=== N3 ID WEIGHTING AND OVERLAP SENSITIVITY ===','status: '+report['status'],
        'Descriptive CPU reanalysis only; no inference, significance tests or confidence intervals.',
        'V/R/FR/FA below use frozen semantic mapping; EM uses frozen strict complete output.',
        'Percentages use policy-specific weight masses; weighted mass is not a sample count.']
    def fmt(v):return 'N/A' if v is None else f'{v:.4f}'
    if report['status']=='N3_ID_SENSITIVITY_ANALYZED':
        lines+=['model policy EM V R FR FA']
        for model in MODELS:
            for policy in POLICIES:
                mm=report['results'][model][policy]['semantic']['metrics']
                lines.append(model+' '+policy+' '+' '.join(fmt(mm[m]['percent']) for m in ('StrictEM','V','R','FR','FA')))
        lines+=['--- Separate complete-pair summaries ---']
        for model in MODELS:
            for policy,v in report['pairs'][model].items():
                lines.append(f"{model} {policy}: complete_pairs={v['complete_pair_count']} unique_pair_tasks={v['unique_semantic_pairs']} accuracy={fmt(v['pair_complete']['percent'])}%")
        lines+=['27 train/dev-unmatched rows are invalid-only: FR and complete-pair accuracy N/A.',
                'Full strict/semantic joint tables and exact fractional weights: report.json / row_weights.jsonl.',
                'N2 runner binding / runtime preflight: still pending; N2 formal outputs generated: 0.']
    lines+=['ISSUE: '+x for x in report['issues']]
    lines+=['Saved: '+str(out/'report.json')]
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if report['status']=='N3_ID_SENSITIVITY_ANALYZED':
        dump(out/'analysis_complete.json',{'status':report['status'],'plan_hash':report['plan_hash'],
            'fixed_models':5,'scored_ID_outputs':1800,'new_inference_outputs':0,
            'files_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}})
    (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
    print('\n'+'\n'.join(lines),flush=True)
    if report['issues']:sys.exit(1)


def main():
    sys.dont_write_bytecode=True
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path)
    ap.add_argument('--helper-dir',type=Path,default=Path('/root/autodl-tmp'))
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    I,J,strict,semantic,H,O=[load(args.helper_dir/name) for name in HELPER_HASHES]
    strict_tests=strict.self_test()
    need(strict_tests['passed']==strict_tests['total'],'Frozen strict scorer self-tests failed')
    tests=self_tests(J,strict,semantic)
    print(f"Frozen scorer self-tests: {strict_tests['passed']}/{strict_tests['total']} PASS; N3 self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    if args.self_test:return
    need(args.inventory is not None,'Pass --inventory with the completed first-step inventory.json')
    execute(args,(I,J,strict,semantic,H,O),tests,strict_tests)


if __name__=='__main__':
    main()
