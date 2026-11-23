"""N1.1 audit of existing release input overlap. CPU/std-library only.
No predictions, new dataset generation, training, GPU, or modification of old data.
Original prompt = ordered system/user role-content pairs, with ID and whitespace.
Named task = ID-independent named protocol rules + FULL ordered input events.
Neither key uses the assistant answer. This is not an exposure or memorization test.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile
import traceback

SPLITS=('train','dev','test_id','test_family_ood','test_length_ood')
EXPECTED={'train':1626,'dev':360,'test_id':360,'test_family_ood':1200,'test_length_ood':220}
KINDS=('original_prompt','prompt_without_protocol_id','named_task','state_renamed_task','named_rule')


def need(ok,message):
    if not ok:raise ValueError(message)


def stable(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(x):
    return hashlib.sha256(stable(x).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def strict_json(text):
    def unique(pairs):
        out={}
        for key,value in pairs:
            need(key not in out,'Duplicate JSON key: '+key);out[key]=value
        return out
    def bad_constant(x):raise ValueError('Invalid JSON constant: '+x)
    return json.loads(text,object_pairs_hook=unique,parse_constant=bad_constant)


def read_json(path):return strict_json(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for number,line in enumerate(f,1):
            if line.strip():
                item=strict_json(line);need(isinstance(item,dict),f'Nonobject row: {path}:{number}')
                yield item


def parse_input(row,helper):
    msgs=row.get('messages')
    need(isinstance(msgs,list) and [m.get('role') for m in msgs]==['system','user','assistant'],
         'Unexpected conversation roles')
    need(all(isinstance(m.get('content'),str) for m in msgs),'Nontext message')
    text=msgs[1]['content']
    need(text.startswith('PROTOCOL:\n') and text.count('PROTOCOL:\n')==1 and
         text.count('\n\nTRACE:\n')==1 and text.count('\n\nTASK:\n')==1,'Ambiguous input sections')
    protocol_text,rest=text[len('PROTOCOL:\n'):].split('\n\nTRACE:\n')
    trace_text,task=rest.split('\n\nTASK:\n')
    need(task=='Determine the protocol state trajectory and validity. Return only the requested JSON object.',
         'Task instruction changed')
    fields={};transitions=[];in_rules=False;without_id=[]
    for line in protocol_text.splitlines():
        if line=='transitions:':
            need(not in_rules,'Duplicate transition header');in_rules=True
        elif in_rules:
            m=re.fullmatch(r'  (\S+) \+ (\S+) -> (\S+)',line)
            need(m is not None,'Invalid rendered rule')
            s,e,t=m.groups();transitions.append({'source':s,'event':e,'target':t})
        else:
            need(': ' in line,'Invalid protocol field')
            k,v=line.split(': ',1);need(k not in fields,'Duplicate protocol field');fields[k]=v
        if not (not in_rules and line.startswith('protocol_id: ')):without_id.append(line)
    need(set(fields)=={'protocol_id','states','events','initial_state','terminal_states'},'Unexpected protocol fields')
    need(fields['protocol_id']==row['protocol_id'],'Rendered/row protocol ID mismatch')
    protocol={'protocol_id':fields['protocol_id'],'family_id':'INPUT_ONLY',
              'states':fields['states'].split(', '),'events':fields['events'].split(', '),
              'initial_state':fields['initial_state'],'terminal_states':fields['terminal_states'].split(', '),
              'transitions':transitions}
    rules=helper.checked_protocol(protocol)
    lines=trace_text.splitlines()
    need(len(lines)>=3 and lines[:2]==['initial_state: '+protocol['initial_state'],'events:'],'Invalid trace header')
    events=[]
    for i,line in enumerate(lines[2:],1):
        m=re.fullmatch(r'  (\d+)\. (\S+)',line)
        need(m is not None and int(m[1])==i,'Nonconsecutive event index')
        events.append(m[2])
    # FULL suffix is retained in keys, even after the first invalid event.
    initial=protocol['initial_state'];current=initial;changes=[];invalid=None
    for i,event in enumerate(events,1):
        target=rules.get((current,event))
        if target is None:invalid=i;break
        changes.append({'step':i,'from':current,'to':target});current=target
    replay={'is_valid':invalid is None,'state_changes':changes,'first_invalid_step':invalid}
    gold=strict_json(msgs[2]['content'])
    need(stable(replay)==stable(gold),'Rendered-rule replay disagrees with reference: '+row['trace_id'])
    original=[(m['role'],m['content']) for m in msgs[:2]]
    noid_user='PROTOCOL:\n'+'\n'.join(without_id)+'\n\nTRACE:\n'+trace_text+'\n\nTASK:\n'+task
    noid=[('system',msgs[0]['content']),('user',noid_user)]
    named=helper.named_rule_hash(protocol);renamed=helper.state_rename_hash(protocol)
    keys={'original_prompt':digest(original),'prompt_without_protocol_id':digest(noid),
          'named_task':digest({'named_rule':named,'initial_state':initial,'events':events}),
          'state_renamed_task':digest({'fixed_event_state_rename_rule':renamed,'events':events}),
          'named_rule':named}
    return protocol,events,gold,keys,digest(msgs[0]['content'])


def overlap(left,right):
    common=set(left)&set(right)
    nl=sum(len(v) for v in left.values());nr=sum(len(v) for v in right.values())
    lc=sum(len(left[k]) for k in common);rc=sum(len(right[k]) for k in common)
    return {'shared_distinct_keys':len(common),'left_rows_matching_right':lc,'left_total_rows':nl,
            'right_rows_matching_left':rc,'right_total_rows':nr,
            'left_row_coverage_percent':100.0*lc/nl if nl else None,
            'right_row_coverage_percent':100.0*rc/nr if nr else None}


def self_tests(helper):
    passed=[]
    def check(name,ok):need(ok,'Self-test failed: '+name);passed.append(name)
    text=('PROTOCOL:\nprotocol_id: p\nstates: A, B\ninitial_state: A\nterminal_states: B\nevents: x, y\n'
          'transitions:\n  A + x -> B\n\nTRACE:\ninitial_state: A\nevents:\n  1. y\n  2. x\n\nTASK:\n'
          'Determine the protocol state trajectory and validity. Return only the requested JSON object.')
    gold={'is_valid':False,'state_changes':[],'first_invalid_step':1}
    row={'trace_id':'p_pair_invalid','protocol_id':'p','messages':[{'role':'system','content':'same'},
         {'role':'user','content':text},{'role':'assistant','content':stable(gold)}]}
    _,events,_,keys,_=parse_input(row,helper)
    check('full_invalid_suffix_retained',events==['y','x'])
    clone=lambda:json.loads(json.dumps(row))
    q=clone();q['protocol_id']='other';q['trace_id']='other_pair_invalid';q['messages'][1]['content']=text.replace('protocol_id: p','protocol_id: other')
    qkeys=parse_input(q,helper)[3]
    check('actual_prompt_keeps_ID',keys['original_prompt']!=qkeys['original_prompt'])
    check('semantic_key_ignores_ID',keys['named_task']==qkeys['named_task'])
    check('only_ID_removed',keys['prompt_without_protocol_id']==qkeys['prompt_without_protocol_id'])
    q=clone();q['messages'][1]['content']=text.replace('  2. x','  2. y')
    qkeys=parse_input(q,helper)[3]
    check('suffix_not_replaced_by_gold_prefix',keys['named_task']!=qkeys['named_task'])
    q=clone();q['messages'][0]['content']='different_system'
    check('system_is_part_of_exact_prompt',parse_input(q,helper)[3]['original_prompt']!=keys['original_prompt'])
    q=clone();q['messages'][2]['content']=json.dumps(gold,indent=4)
    check('answer_serialization_not_in_input_key',parse_input(q,helper)[3]==keys)
    q=clone();q['messages'][1]['content']=text.replace('  2. x','  3. x')
    try:parse_input(q,helper)
    except ValueError:check('broken_trace_rejected',True)
    else:check('broken_trace_rejected',False)
    o=overlap({'a':['1','2'],'b':['3']},{'a':['4','5','6'],'c':['7']})
    check('keys_not_rows',o['shared_distinct_keys']==1 and o['right_rows_matching_left']==3)
    check('both_direction_denominators',o['left_rows_matching_right']==2 and o['right_total_rows']==4)
    check('disjoint',overlap({'a':['1']},{'b':['2']})['shared_distinct_keys']==0)
    try:strict_json('{"a":1,"a":2}')
    except ValueError:check('duplicate_json_key_rejected',True)
    else:check('duplicate_json_key_rejected',False)
    return {'passed':len(passed),'total':len(passed),'cases':passed,'scope':'constructed only'}


def write_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path,required=True)
    ap.add_argument('--inventory-helper',type=Path)
    ap.add_argument('--output-parent',type=Path)
    args=ap.parse_args();inv=read_json(args.inventory)
    need(inv.get('status')=='INVENTORY_COMPLETE_DESIGN_REVIEW_REQUIRED','N1.0 inventory is incomplete')
    hp=args.inventory_helper or Path(inv['script']['path'])
    need(hp.is_file() and sha(hp)==inv['script']['sha256'],'Inventory helper missing/changed')
    spec=importlib.util.spec_from_file_location('n1_bound_inventory',hp);helper=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True;spec.loader.exec_module(helper)
    tests=self_tests(helper);print(f"N1.1 overlap self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    root=Path(inv['root']);parent=args.output_parent or root/'outputs/paper_supplement';parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='n1_overlap_',dir=str(parent)));print('Report directory:',out,flush=True)
    report={'stage':'N1_1_existing_release_overlap_audit','status':'RUNNING','self_tests':tests,
            'inventory':helper.file_info(args.inventory),'script':helper.file_info(__file__),
            'sources':[helper.file_info(hp)],'splits':{},'cross_split':[],'new_dataset_generated':False,
            'gpu_inference_run':False,'training_run':False,'old_results_modified':False,
            'global_event_rename_isomorphism_checked':False,'model_exposure_or_memorization_proven':False,
            'ready_for_new_inference':False}
    try:
        bound=[report['inventory'],report['script']]+report['sources']
        def bind_info(info):
            need(info.get('exists') and Path(info['path']).is_file(),'Missing bound input')
            need(sha(info['path'])==info['sha256'],'Input changed since N1.0: '+info['path'])
            bound.append(info);return Path(info['path'])
        pp=bind_info(inv['files']['dataset/protocols.jsonl']);registry={}
        for p in rows(pp):
            need(p['protocol_id'] not in registry,'Duplicate registry protocol ID');helper.checked_protocol(p);registry[p['protocol_id']]=p
        features=[];indices={};original={};system_hashes=set();protocol_ids={}
        for split in SPLITS:
            path=bind_info(inv['files']['chat/'+split]);dataset=list(rows(path))
            need(len(dataset)==EXPECTED[split],'Unexpected split row count')
            index={kind:defaultdict(list) for kind in KINDS};raws={};pairs=defaultdict(list);seen_protocols=set()
            for line_no,row in enumerate(dataset,1):
                tid=row.get('trace_id');pid=row.get('protocol_id')
                need(isinstance(tid,str) and tid and tid not in raws,'Missing/duplicate trace ID')
                need(pid in registry,'Unknown protocol ID')
                protocol,events,gold,keys,system_hash=parse_input(row,helper)
                need(keys['named_rule']==helper.named_rule_hash(registry[pid]),'Rendered rules disagree with registry')
                system_hashes.add(system_hash);raws[tid]=row;seen_protocols.add(pid)
                m=re.fullmatch(r'(.+)_(valid|invalid)',tid)
                need(m is not None and (m[2]=='valid')==gold['is_valid'],'Invalid pair suffix or label')
                pairs[m[1]].append((tid,pid,gold['is_valid']))
                for kind,key in keys.items():index[kind][key].append(tid)
                features.append({'split':split,'trace_id':tid,'protocol_id':pid,'pair_id':m[1],
                    'input_source':str(path),'parsed_record_index_1based':line_no,'events':events,
                    'input_keys':keys,'system_content_sha256':system_hash})
            need(all(len(v)==2 and len({x[1] for x in v})==1 and {x[2] for x in v}=={True,False} for v in pairs.values()),
                 'Incomplete/invalid validity pairs')
            protocol_ids[split]=seen_protocols;indices[split]=index;original[split]=raws
            summary={'rows':len(dataset),'pairs':len(pairs),'protocol_IDs':len(seen_protocols),'key_counts':{}}
            for kind,groups in index.items():
                sizes=[len(v) for v in groups.values()]
                summary['key_counts'][kind]={'unique_keys':len(groups),'duplicate_excess_rows':len(dataset)-len(groups),
                    'groups_with_multiple_rows':sum(n>1 for n in sizes),'rows_in_duplicate_groups':sum(n for n in sizes if n>1),
                    'largest_group_rows':max(sizes)}
            report['splits'][split]=summary
            print(f"{split}: rows={len(dataset)}, exact_prompts={len(index['original_prompt'])}, named_tasks={len(index['named_task'])}, rules={len(index['named_rule'])}",flush=True)
        need(len(system_hashes)==1,'System instructions differ: semantic-task pooling requires separate analysis')
        family=original['test_family_ood'];length=original['test_length_ood']
        need(all(t in family and stable(r)==stable(family[t]) for t,r in length.items()),'Length is not identical Family subset')
        report['length_nesting']={'status':'PASS','identical_full_rows':len(length),'extra_independent_population':False}
        csv_rows=[];examples=[]
        for left,right in itertools.combinations(SPLITS,2):
            for kind in KINDS:
                a,b=indices[left][kind],indices[right][kind]
                item=dict(left_split=left,right_split=right,key_definition=kind,**overlap(a,b))
                report['cross_split'].append(item);csv_rows.append(item)
                for key in sorted(set(a)&set(b))[:5]:
                    examples.append({'left_split':left,'right_split':right,'key_definition':kind,'key':key,
                        'left_count':len(a[key]),'right_count':len(b[key]),
                        'left_trace_examples':a[key][:5],'right_trace_examples':b[key][:5]})
        report['protocol_ID_intersections']=[{'left':a,'right':b,'shared_ids':len(protocol_ids[a]&protocol_ids[b])}
            for a,b in itertools.combinations(SPLITS,2)]
        report['definitions']={
            'original_prompt':'Ordered system+user role/content pairs only; preserve content whitespace, event order and protocol ID. Not tokenizer-rendered input IDs.',
            'prompt_without_protocol_id':'Same prompt with only the rendered protocol_id field line removed.',
            'named_task':'Named rule table + trace initial state + full ordered presented events; ID/seed/family/answer excluded.',
            'state_renamed_task':'Reachable deterministic state-renaming canonical rules with FIXED event names + full ordered events; no event-renaming graph novelty claim.',
            'named_rule':'Named states/events, initial, terminals, transitions; unordered sets/rules sorted, no protocol_ID/seed/family.',
            'labels':'Used only to verify deterministic replay/pair integrity, never to build matching keys.',
            'scope':'Existing-release content audit. Not new N1 test data, actual model exposure, memorization or score causation.',
            'rows_vs_keys':'Report distinct overlapping keys and coverage of rows on both sides; duplicate-excess rows are not duplicate groups.',
            'length':'Expected nested Family subset; never add or treat as independent validation.',
            'next':'Freeze novelty definition, extend generator if needed, then full training/tuning/E1/E2/guarded exclusion before new model inference.'}
        report['sources']=list({info['path']:info for info in bound}.values())
        for info in report['sources']:need(sha(info['path'])==info['sha256'],'Source changed during overlap audit')
        need(not any(k in sys.modules for k in ('torch','transformers','peft')),'Unexpected model import')
        report['status']='OVERLAP_AUDIT_COMPLETE_DESIGN_REVIEW_REQUIRED'
        with (out/'cross_split_overlap.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(csv_rows[0]));w.writeheader();w.writerows(csv_rows)
        with (out/'input_keys.jsonl').open('w',encoding='utf-8') as f:
            for row in features:f.write(stable(row)+'\n')
        write_json(out/'matching_examples.json',examples);write_json(out/'report.json',report)
        lines=['=== N1.1 EXISTING-RELEASE INPUT OVERLAP ===','status: '+report['status'],
               'No new data or model outputs. Gold not used as a matching key.']
        for split,s in report['splits'].items():
            k=s['key_counts'];lines.append(f"{split}: rows={s['rows']}, unique_exact_prompts={k['original_prompt']['unique_keys']}, unique_named_tasks={k['named_task']['unique_keys']}, unique_rules={k['named_rule']['unique_keys']}")
        for item in csv_rows:
            if item['key_definition'] in ('original_prompt','named_task'):
                lines.append(f"{item['left_split']} -> {item['right_split']} [{item['key_definition']}]: shared_keys={item['shared_distinct_keys']}; right_rows={item['right_rows_matching_left']}/{item['right_total_rows']}")
        lines += ['Length is an identical 220-row Family subset; not a second population.',
                  'Content repetition does NOT by itself prove model exposure, memorization or the cause of scores.',
                  'Global event-renaming/topology novelty and complete E1/E2/guarded exclusions remain unverified.',
                  'Do not launch the proposed 96-group GPU experiment from this report.',
                  'Saved: '+str(out/'report.json')]
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        paths=sorted(p for p in out.iterdir() if p.is_file())
        (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in paths),encoding='utf-8')
        print('\n'+'\n'.join(lines),flush=True)
    except Exception as exc:
        report.update(status='FAILED_DO_NOT_PROCEED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        write_json(out/'error.json',report);raise


if __name__=='__main__':main()
