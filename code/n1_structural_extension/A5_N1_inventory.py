"""N1.0 CPU inventory: generator capacity, existing protocol duplication, provenance.
No model imports, inference, training, data generation, graph renaming, or old-file writes.
This is NOT a frozen N1 design or a complete exclusion-pool/graph-isomorphism audit.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import traceback

ROOT_DEFAULT = Path('/root/autodl-tmp/protocol-state-tracking')
CORE = ('src/protocol_state_tracking/generator.py',
        'src/protocol_state_tracking/trace_generator.py',
        'src/protocol_state_tracking/models.py',
        'src/protocol_state_tracking/interpreter.py',
        'src/protocol_state_tracking/rendering.py',
        'scripts/prepare_phase2_data.py', 'scripts/build_release_dataset.py')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stable(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(stable(x).encode()).hexdigest()


def file_info(p):
    p = Path(p)
    if not p.is_file():
        return {'path': str(p), 'exists': False}
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return {'path': str(p.resolve()), 'exists': True, 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def read_rows(p):
    with Path(p).open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                need(isinstance(row, dict), f'Nonobject row {p}:{line_no}')
                yield row


def checked_protocol(p):
    for key in ('protocol_id', 'family_id', 'initial_state'):
        need(isinstance(p.get(key), str) and p[key], 'Missing protocol field: '+key)
    states, events, terminals = p.get('states'), p.get('events'), p.get('terminal_states')
    for name, values in (('states', states), ('events', events), ('terminal_states', terminals)):
        need(isinstance(values, list) and all(isinstance(x, str) and x for x in values) and
             len(values)==len(set(values)), 'Invalid/duplicate '+name)
    need(states and p['initial_state'] in states and set(terminals)<=set(states), 'Invalid initial/terminal state')
    need(isinstance(p.get('transitions'), list), 'Missing transitions')
    rules = {}
    for t in p['transitions']:
        s,e,z = t['source'],t['event'],t['target']
        need(s in states and z in states and e in events, 'Undeclared transition symbol')
        need((s,e) not in rules, 'Duplicate/nondeterministic rule')
        rules[s,e] = z
    return rules


def named_rule_hash(p):
    rules=checked_protocol(p)
    return digest({'states':sorted(p['states']),'events':sorted(p['events']),
                   'initial_state':p['initial_state'],'terminal_states':sorted(p['terminal_states']),
                   'transitions':sorted((s,e,t) for (s,e),t in rules.items())})


def state_rename_hash(p):
    """Exact for reachable deterministic protocols with FIXED event names.
    Not invariant to global event renaming; not a complete N1 graph-copy screen.
    """
    rules=checked_protocol(p); ids={p['initial_state']:0}; queue=deque(ids)
    while queue:
        source=queue.popleft()
        for event,target in sorted((e,t) for (s,e),t in rules.items() if s==source):
            if target not in ids:
                ids[target]=len(ids); queue.append(target)
    need(set(ids)==set(p['states']), 'Unreachable states: invariant undefined, do not silently drop')
    return digest({'n_states':len(ids),'events':sorted(p['events']),
                   'terminal_states':sorted(ids[s] for s in p['terminal_states']),
                   'transitions':sorted((ids[s],e,ids[t]) for (s,e),t in rules.items())})


def valid_path_count(p, length, cap=2):
    """Number of distinct valid event sequences, capped; valid prefixes may end anywhere."""
    need(type(length) is int and length>=0 and type(cap) is int and cap>0, 'Invalid capacity query')
    rules=checked_protocol(p); current={p['initial_state']:1}
    for _ in range(length):
        nxt=defaultdict(int)
        for (s,e),t in rules.items():
            nxt[t]=min(cap,nxt[t]+current.get(s,0))
        current=nxt
    return min(cap,sum(current.values()))


def source_api(p):
    text=p.read_text(encoding='utf-8-sig'); tree=ast.parse(text)
    entries=[]
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            entries.append(node.name+'('+ast.unparse(node.args)+')')
        elif isinstance(node,ast.ClassDef):
            for method in node.body:
                if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    entries.append(node.name+'.'+method.name+'('+ast.unparse(method.args)+')')
    return {'symbols':entries,'source_text':text,'source_executed':False}


def self_tests():
    p={'protocol_id':'p','family_id':'linear','states':['A','B','C'],
       'events':['x','y'],'initial_state':'A','terminal_states':['C'],
       'transitions':[{'source':'A','event':'x','target':'B'},{'source':'B','event':'y','target':'C'}]}
    checks=[]
    def check(name,value):
        need(value,'Self-test failed: '+name);checks.append(name)
    clone=lambda:json.loads(json.dumps(p))
    q=clone();q.update(protocol_id='other',generator_seed=99)
    check('IDs_do_not_create_new_rules',named_rule_hash(p)==named_rule_hash(q))
    q=clone();q['states'].reverse();q['events'].reverse();q['transitions'].reverse()
    check('order_invariance',named_rule_hash(p)==named_rule_hash(q))
    q=clone();rename={'A':'Z2','B':'Z0','C':'Z1'}
    q['states']=[rename[s] for s in q['states']];q['initial_state']=rename[q['initial_state']]
    q['terminal_states']=[rename[s] for s in q['terminal_states']]
    for t in q['transitions']:t['source']=rename[t['source']];t['target']=rename[t['target']]
    check('state_rename_invariance',state_rename_hash(p)==state_rename_hash(q))
    check('named_hash_changes_on_state_rename',named_rule_hash(p)!=named_rule_hash(q))
    q=clone();q['events'][0]='new';q['transitions'][0]['event']='new'
    check('event_rename_NOT_claimed',state_rename_hash(p)!=state_rename_hash(q))
    check('empty_prefix',valid_path_count(p,0)==1)
    check('nonterminal_prefix_is_valid',valid_path_count(p,1)==1)
    check('linear_full_length',valid_path_count(p,2)==1)
    check('too_long_no_path',valid_path_count(p,3)==0)
    q=clone();q['events'].append('loop');q['transitions'].append({'source':'B','event':'loop','target':'B'})
    check('self_loop_valid',valid_path_count(q,4)==2)
    q=clone();q['transitions'].append(dict(q['transitions'][0]))
    try:checked_protocol(q)
    except ValueError:check('duplicate_rule_rejected',True)
    else:check('duplicate_rule_rejected',False)
    q=clone();q['states'].append('orphan')
    try:state_rename_hash(q)
    except ValueError:check('unreachable_not_silently_dropped',True)
    else:check('unreachable_not_silently_dropped',False)
    with tempfile.TemporaryDirectory(prefix='n1_inventory_test_') as tmp:
        f=Path(tmp)/'test.jsonl';f.write_text(stable(p)+'\n',encoding='utf-8-sig')
        check('BOM_jsonl',list(read_rows(f))[0]==p)
    return {'passed':len(checks),'total':len(checks),'cases':checks,'scope':'constructed only'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT_DEFAULT)
    ap.add_argument('--s1-inventory',type=Path)
    ap.add_argument('--output-parent',type=Path)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args();tests=self_tests()
    print(f"N1 inventory self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    if args.self_test:return
    root=args.root.resolve();need(root.is_dir(),'Project directory missing')
    parent=args.output_parent or root/'outputs/paper_supplement';parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='n1_inventory_',dir=str(parent)))
    report={'stage':'N1_0_source_and_capacity_inventory','status':'RUNNING','root':str(root),
            'self_tests':tests,'script':file_info(__file__),'files':{},'source_api':{},
            'new_dataset_generated':False,'gpu_model_inference':False,'training_run':False,
            'old_results_modified':False,'ready_for_full_inference':False,
            'complete_exclusion_pool_verified':False,'global_event_rename_isomorphism_checked':False,
            'new_graph_capacity_proven':False,'design_frozen':False,'notes':[]}
    print('Report directory:',out,flush=True)
    try:
        for name in CORE:
            p=root/name;info=file_info(p);report['files'][name]=info
            need(info['exists'],'Required source missing: '+str(p))
            report['source_api'][name]=source_api(p)
        data=root/'datasets/protocol_state_tracking_v1'
        for name in ('generation_config.yaml','manifest.json','protocols.jsonl'):
            info=file_info(data/name);report['files']['dataset/'+name]=info
            need(info['exists'],'Required dataset source missing: '+name)
        report['generation_config_text']=(data/'generation_config.yaml').read_text(encoding='utf-8-sig')
        protocols=list(read_rows(data/'protocols.jsonl'));need(protocols,'No protocols')
        need(len({p['protocol_id'] for p in protocols})==len(protocols),'Duplicate protocol_id in source')
        named_groups=defaultdict(list);state_groups=defaultdict(list);by_family=defaultdict(list);details=[]
        for p in protocols:
            nh,sh=named_rule_hash(p),state_rename_hash(p)
            named_groups[nh].append(p['protocol_id']);state_groups[sh].append(p['protocol_id'])
            row={'protocol_id':p['protocol_id'],'family_id':p['family_id'],'states':len(p['states']),
                 'named_rule_sha256':nh,'state_rename_only_sha256':sh,
                 'valid_paths_length4_capped2':valid_path_count(p,4),
                 'valid_paths_length8_capped2':valid_path_count(p,8)}
            by_family[p['family_id']].append(row);details.append(row)
        family_summary={}
        for fam,rows in sorted(by_family.items()):
            family_summary[fam]={'protocol_ids':len(rows),'state_counts':dict(sorted(Counter(r['states'] for r in rows).items())),
                'unique_named_rules':len({r['named_rule_sha256'] for r in rows}),
                'unique_fixed_event_state_rename_rules':len({r['state_rename_only_sha256'] for r in rows}),
                'length4_path_count_0_1_2plus':dict(Counter(r['valid_paths_length4_capped2'] for r in rows)),
                'length8_path_count_0_1_2plus':dict(Counter(r['valid_paths_length8_capped2'] for r in rows)),
                'ids_with_two_distinct_valid_paths_at_both_lengths':sum(
                    r['valid_paths_length4_capped2']==2 and r['valid_paths_length8_capped2']==2 for r in rows)}
        report['protocol_summary']={'protocol_ids':len(protocols),'unique_named_rules':len(named_groups),
                                    'unique_fixed_event_state_rename_rules':len(state_groups),'families':family_summary}
        report['duplicate_named_rule_groups']={h:v for h,v in named_groups.items() if len(v)>1}
        report['protocol_details']=details
        report['splits']={}
        for split in ('train','dev','test_id','test_family_ood','test_length_ood'):
            p=data/'chat/compact_delta'/f'{split}.jsonl';info=file_info(p)
            report['files']['chat/'+split]=info;need(info['exists'],'Missing main split: '+split)
            rows=list(read_rows(p));ids=[r['trace_id'] for r in rows]
            need(len(ids)==len(set(ids)),'Duplicate trace_id: '+split)
            pids={r['protocol_id'] for r in rows}
            need(pids<={p['protocol_id'] for p in protocols},'Unknown protocol in '+split)
            report['splits'][split]={'rows':len(rows),'protocol_ids':len(pids),
                'families':dict(Counter(p['family_id'] for p in protocols if p['protocol_id'] in pids)),
                'unique_named_rule_tables':len({r['named_rule_sha256'] for r in details if r['protocol_id'] in pids}),
                'unique_fixed_event_state_rename_rules':len({r['state_rename_only_sha256'] for r in details if r['protocol_id'] in pids})}
        report['s3_identity_comparison']={}
        inventory_path=args.s1_inventory or root/'outputs/paper_supplement/s1_inventory_gg2p0vab/inventory.json'
        inv=None
        if inventory_path.is_file():
            inv=read_json(inventory_path);report['files']['s1_inventory']=file_info(inventory_path)
            need(inv.get('status')=='FILES_AND_REFERENCE_COVERAGE_PASS','S1 inventory not PASS')
        else:report['notes'].append('S1 inventory absent: guarded-to-main identity comparison remains pending.')
        for seed in (42,43,44):
            item={'scope':'Recorded hashes plus current bytes where available; no historical execution/training-independence proof.'}
            guarded=[]
            for cond in ('baseline','guarded'):
                p=root/'outputs'/f'confirm512_v12_seed{seed}_{cond}'/'run.json'
                info=file_info(p);report['files'][f'guarded_run/{seed}/{cond}']=info
                if info['exists']:
                    meta=read_json(p);settings=meta.get('settings',{});h=settings.get('adapter_sha256')
                    prompt=meta.get('system_prompt')
                    item[cond]={'recorded_adapter_sha256':h,'data_sha256':settings.get('data_sha256'),
                                'script_sha256':settings.get('script_sha256'),
                                'effective_system_prompt_present':isinstance(prompt,str),
                                'system_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest() if isinstance(prompt,str) else None}
                    guarded.append(h)
            if inv is not None:
                weight=inv['models'][str(seed)]['adapter_weight'];current=file_info(weight['path'])
                item['main_inventory_adapter_sha256']=weight.get('sha256')
                item['current_main_weight_matches_inventory']=current.get('sha256')==weight.get('sha256') if current['exists'] else None
                if current['exists']:report['files'][f'current_adapter/{seed}']=current
                item['guarded_both_recorded_hashes_match_main']=None
                if len(guarded)==2 and all(isinstance(h,str) and len(h)==64 for h in guarded):
                    item['guarded_both_recorded_hashes_match_main']=all(h==weight.get('sha256') for h in guarded)
            report['s3_identity_comparison'][str(seed)]=item
        for name in ('self_loop_variant_addendum.txt','self_loop_prefix_guard_v7.txt','self_loop_schema_guard_v12.txt'):
            report['files']['prompt/'+name]=file_info(root/'prompts'/name)
        report['prior_exclusion_artifact_presence']={}
        for directory,name in (('e1_pilot_1434qhe7','manifest.json'),('e2_data_m9m8eh8f','design.json'),
                               ('e3_original_prepare_uabxiq4q','plan.json')):
            p=root/'outputs/a5_mechanistic'/directory/name
            info=file_info(p);report['prior_exclusion_artifact_presence'][directory]=info
            report['files']['prior/'+directory]=info
        report['notes'] += [
            'Unique named rules exclude protocol IDs, generator seeds, row order and family labels.',
            'The second invariant removes state names but retains event names. Global event-renaming graph equivalence is NOT checked.',
            'Capacity 2 means at least two distinct valid event sequences, not exactly two. Legal prefixes need not end in terminal states.',
            'If two pairs per length reuse the same valid trace, that must be explicit in the design and weighting, not concealed duplication.',
            'Capacity on current protocols does not establish that 96 new nonoverlapping protocol structures can be generated.',
            'Train/dev/test and E1/E2/full prompt-tuning exclusions, invalid-mutation feasibility, retokenization and precision analysis remain pending.',
            'Do not directly run existing build_release_dataset/generate scripts: their defaults write historical dataset locations.',
            'The original 96-group/768-input/7680-output budget is provisional, not approved by this inventory.']
        for info in report['files'].values():
            if info['exists']:need(file_info(info['path'])['sha256']==info['sha256'],'Source changed during inventory')
        need(not any(m in sys.modules for m in ('torch','transformers','peft')),'Unexpected ML runtime import')
        report['status']='INVENTORY_COMPLETE_DESIGN_REVIEW_REQUIRED'
        lines=['=== N1.0 SOURCE AND CAPACITY INVENTORY ===','status: '+report['status'],
            f"Existing protocol IDs: {len(protocols)}; unique named rule tables: {len(named_groups)}; fixed-event state-renaming classes: {len(state_groups)}"]
        for fam,s in family_summary.items():
            lines.append(f"{fam}: IDs={s['protocol_ids']} unique_rules={s['unique_named_rules']} state_counts={s['state_counts']}")
            lines.append(f"  valid path capacity at length4 (0/1/2+): {s['length4_path_count_0_1_2plus']}; length8: {s['length8_path_count_0_1_2plus']}")
        for seed,item in report['s3_identity_comparison'].items():
            lines.append(f"S3 seed{seed}: guarded/main recorded hash match={item.get('guarded_both_recorded_hashes_match_main')}; current adapter bytes match={item.get('current_main_weight_matches_inventory')}")
        for split,s in report['splits'].items():
            lines.append(f"{split}: rows={s['rows']} protocol_IDs={s['protocol_ids']} unique_named_rules={s['unique_named_rule_tables']}")
        lines += ['No new protocols, traces, model outputs or training were generated.',
                  'Complete graph exclusion / pair capacity / tokenization / design freeze: NOT DONE.',
                  'DO NOT START GPU INFERENCE FROM THIS REPORT.', 'Saved: '+str(out/'inventory.json')]
        (out/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (out/'sha256sums.txt').write_text(''.join(file_info(p)['sha256']+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
        print('\n'+'\n'.join(lines),flush=True)
    except Exception as exc:
        report.update(status='FAILED_DO_NOT_PROCEED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        (out/'error.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise


if __name__=='__main__':main()
