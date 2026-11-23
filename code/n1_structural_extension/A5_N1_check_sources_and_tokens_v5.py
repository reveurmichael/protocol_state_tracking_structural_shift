"""N1.3 v5 declared prior-corpus exclusion and historical tokenizer audit.
CPU only. No inference/source modifications/data selection/confirmation freeze.
Coverage concerns the DECLARED corpus, not unknown external or pretraining data.
Source errors are located and retained as coverage blockers, never silently skipped.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

FEASIBILITY_SHA = '102be065671f908b67aacd736152bff1a16eff1af0320088b50203fa9d5a32f3'
ID_V2_REL = 'datasets/protocol_state_tracking_v1/chat/compact_delta_conservative200_balanced_messages/test_id_eval_20261021_v2.jsonl'
ID_V2_SHA = '8aec0f61d2678468bd38e0b70166f45eb5ea02c2d5a93baa93a483fe83b05d5b'
E3_PLAN_HASH = '9639a355bce819bf05e701fca3744ca6fbb83beca778bf5ec04c229735faed08'
E3_TOKEN_SHA = 'c3c9fa268b538aaf0280538f61a5124be5c3d51afb32c84c413f29402ecfe7fa'
ASSISTANT_SUFFIX = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
KNOWN_DATA = {
 'protocol_state_tracking_v1/protocols.jsonl': 300,
 'confirm20261001/raw/protocols.jsonl': 64,
 'confirm20261001/raw/traces.jsonl': 512,
 'confirm20261003/raw/protocols.jsonl': 64,
 'confirm20261003/raw/traces.jsonl': 512,
 'confirm20261003/eval/diagnostic_runner_v12.jsonl': 512,
 'confirm20261003/eval/smoke8.jsonl': 8,
 'qwen3_fresh_validation96_v1/tasks.jsonl': 96,
 'qwen3_rule_diagnostic_training_names_v1/diagnostic.jsonl': 48,
 'qwen3_rule_diagnostic_v1/diagnostic.jsonl': 48,
 'qwen3_rule_diagnostic_v2/random/diagnostic.jsonl': 200,
 'qwen3_rule_diagnostic_v2/training_names/diagnostic.jsonl': 200,
 'qwen3_rule_diagnostic_v2_seed20260917/random/diagnostic.jsonl': 200,
 'qwen3_rule_diagnostic_v2_seed20260917/training_names/diagnostic.jsonl': 200,
 'qwen3_rule_diagnostic_v2_seed20260928_fresh_validation_v4/tasks.jsonl': 96,
 'qwen3_rule_diagnostic_v2_seed20260928_fresh_validation_v4/diagnostic.jsonl': 96,
 'qwen3_rule_diagnostic_v2_seed20260928_fresh_validation_v4/diagnostic_runner.jsonl': 96,
 'qwen3_schema_pilot_dev48_v1/tasks.jsonl': 48,
}
PROTO_KEYS = {'states','events','initial_state','terminal_states','transitions'}
INPUT_KEYS = {'trace_id','messages','conversations','input','user_prompt','trace_events'}
SKIP_FIELDS = {'label','target','answer','reference','raw_prediction','prediction','state_changes'}

class SourceRecordError(ValueError):
    def __init__(self, message, pointer='', details=None):
        super().__init__(message)
        self.pointer=pointer
        self.details=details or {}

def child_pointer(pointer,key):
    return pointer+'/'+str(key).replace('~','~0').replace('/','~1')

def symbols_summary(value):
    result={'type':type(value).__name__}
    if isinstance(value,(list,dict,str)): result['length']=len(value)
    if isinstance(value,list):
        seen=set(); duplicates=[]
        for v in value:
            encoded=stable(v)
            if encoded in seen and len(duplicates)<12: duplicates.append(v)
            seen.add(encoded)
        result.update(nonempty_string_items=sum(isinstance(v,str) and bool(v) for v in value),
                      duplicate_examples=duplicates,first_items=value[:12])
    return result

def protocol_details(p):
    return {'protocol_id':p.get('protocol_id'),'fields':{
        k:symbols_summary(p.get(k)) for k in sorted(PROTO_KEYS)}}

def validate_actual_protocol(p,pointer='',source_audit=None):
    """Strict by default. A supplied audit list enables ONLY legacy-source
    duplicate alphabet declarations in a new in-memory exclusion representation.
    Never alter source text, candidates, labels, or transition multiplicity."""
    details=protocol_details(p)
    normalized=None
    for name in ('states','events','terminal_states'):
        v=p.get(name)
        if not isinstance(v,list):
            raise SourceRecordError(name+' must be a list',child_pointer(pointer,name),details)
        if not v and name in ('states','events'):
            raise SourceRecordError(name+' is empty',child_pointer(pointer,name),details)
        if not all(isinstance(x,str) and x for x in v):
            raise SourceRecordError(name+' contains a nontext/empty symbol',child_pointer(pointer,name),details)
        if len(set(v))!=len(v):
            if name=='events' and source_audit is not None:
                normalized=copy.deepcopy(p); normalized['events']=list(dict.fromkeys(v))
            else:
                raise SourceRecordError(name+' contains duplicate symbols',child_pointer(pointer,name),details)
    if not isinstance(p.get('initial_state'),str) or not isinstance(p.get('transitions'),list):
        raise SourceRecordError('Invalid initial_state/transitions type',pointer,details)
    canonical=p if normalized is None else normalized
    try: H.rules_of(canonical)
    except (ValueError,KeyError,TypeError) as exc:
        raise SourceRecordError(str(exc),pointer,details) from exc
    if normalized is not None:
        source_audit.append({'json_pointer':child_pointer(pointer,'events'),
            'kind':'legacy_duplicate_event_declarations_for_exclusion_only',
            'protocol_id':p.get('protocol_id'),'raw_protocol_json_sha256':digest(p),
            'canonical_protocol_json_sha256':digest(canonical),
            'raw_events':list(p['events']),'canonical_event_set_in_first_occurrence_order':list(canonical['events']),
            'duplicate_examples':details['fields']['events']['duplicate_examples'],
            'transition_count_unchanged':len(p['transitions']),'strict_original_schema_valid':False,
            'raw_protocol_modified':False})
    return canonical

def is_protocol_schema_document(x):
    """Positive structural recognition; '$schema' alone never exempts data."""
    if not isinstance(x,dict) or PROTO_KEYS & set(x): return False
    props=x.get('properties')
    if x.get('type')!='object' or not isinstance(props,dict) or not PROTO_KEYS<=set(props): return False
    for name in ('states','events','terminal_states'):
        v=props[name]
        if not (isinstance(v,dict) and v.get('type')=='array' and
                isinstance(v.get('items'),dict) and v['items'].get('type')=='string'): return False
    return (isinstance(props['initial_state'],dict) and props['initial_state'].get('type')=='string'
            and isinstance(props['transitions'],dict) and props['transitions'].get('type')=='array')

def need(ok, message):
    if not ok: raise ValueError(message)

def stable(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(x): return hashlib.sha256(stable(x).encode('utf-8')).hexdigest()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def file_info(p):
    p=Path(p).resolve(); need(p.is_file(), 'Missing file: '+str(p))
    return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'exists':True}

def loads(text):
    def unique(pairs):
        out={}
        for k,v in pairs:
            need(k not in out,'Duplicate JSON key: '+k); out[k]=v
        return out
    def bad(x): raise ValueError('Nonfinite JSON: '+x)
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad)

def read_json(p): return loads(Path(p).read_text(encoding='utf-8-sig'))

def read_records(p):
    p=Path(p)
    if p.suffix.lower()=='.jsonl':
        with p.open(encoding='utf-8-sig') as f: return [loads(line) for line in f if line.strip()]
    data=read_json(p)
    return data if isinstance(data,list) else [data]

def read_located_records(p):
    p=Path(p); out=[]
    if p.suffix.lower()=='.jsonl':
        with p.open(encoding='utf-8-sig') as f:
            for line_no,line in enumerate(f,1):
                if not line.strip(): continue
                try: out.append((len(out)+1,line_no,loads(line),None))
                except (ValueError,TypeError) as exc:
                    out.append((len(out)+1,line_no,None,exc))
    else:
        try: data=read_json(p)
        except (ValueError,TypeError) as exc: return [(1,None,None,exc)]
        out=[(i,None,row,None) for i,row in enumerate(data if isinstance(data,list) else [data],1)]
    return out

def write_json(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def named_key(p):
    rules=H.rules_of(p)
    return digest([sorted(p['states']),sorted(p['events']),p['initial_state'],
                   sorted(p['terminal_states']),sorted((s,e,z) for (s,e),z in rules.items())])

def root_agnostic_certificate(p):
    """Erase event names and initial marker; retain all nodes/edges/terminals.
    Unequal signatures exclude isomorphism; equal signatures conservatively flag
    a collision and do NOT prove isomorphism. Retain parallel edge multiplicity.
    """
    rules=H.rules_of(p); incoming,outgoing=defaultdict(list),defaultdict(list)
    for (s,_),z in rules.items(): outgoing[s].append(z); incoming[z].append(s)
    colors={s:digest(s in p['terminal_states']) for s in p['states']}
    for _ in range(len(p['states'])+1):
        colors={s:digest([colors[s],sorted(colors[z] for z in incoming[s]),
                         sorted(colors[z] for z in outgoing[s])]) for s in p['states']}
    return digest([len(p['states']),len(rules),sorted(colors.values())])

def parse_rendered(text,source_audit=None,pointer=''):
    found=[]
    for match in re.finditer(r'PROTOCOL:\n(.*?)\n\nTRACE:\n(.*?)(?=\n\nTASK:|$)',text,re.S):
        fields,transitions,in_rules={},[],False
        for line in match[1].splitlines():
            if line=='transitions:':
                need(not in_rules,'Repeated transition header'); in_rules=True
            elif in_rules:
                m=re.fullmatch(r'  (\S+) \+ (\S+) -> (\S+)',line)
                need(m is not None,'Unsupported rendered transition')
                s,e,z=m.groups(); transitions.append({'source':s,'event':e,'target':z})
            else:
                need(': ' in line,'Unsupported protocol header')
                k,v=line.split(': ',1); need(k not in fields,'Duplicate protocol header'); fields[k]=v
        need(set(fields)=={'protocol_id','states','events','initial_state','terminal_states'},'Incomplete rendered protocol')
        p={'protocol_id':fields['protocol_id'],'family_id':'exclusion_source',
           'states':fields['states'].split(', '),'events':fields['events'].split(', '),
           'initial_state':fields['initial_state'],'terminal_states':fields['terminal_states'].split(', '),
           'transitions':transitions,'generator_seed':0}
        p=validate_actual_protocol(p,pointer,source_audit); lines=match[2].splitlines()
        need(len(lines)>=2 and lines[0].startswith('initial_state: ') and lines[1]=='events:','Unsupported trace header')
        events=[]
        for line in lines[2:]:
            m=re.fullmatch(r'  (\d+)\. (\S+)',line)
            need(m is not None and int(m[1])==len(events)+1,'Nonconsecutive/full trace parse failed')
            events.append(m[2])
        need(events,'Empty rendered trace'); initial=lines[0].split(': ',1)[1]
        need(initial in p['states'],'Undeclared trace initial state')
        found.append((p,events,initial))
    if 'PROTOCOL:' in text: need(found,'PROTOCOL marker found but no supported full input parsed')
    return found

def compact_transition_rows(value):
    """Parse declared compact representations, never guess delimiter-encoded keys."""
    triples=[]
    if isinstance(value,list):
        for t in value:
            if isinstance(t,dict) and set(t)=={'source','event','target'}:
                triple=(t['source'],t['event'],t['target'])
            elif isinstance(t,list) and len(t)==3:
                triple=tuple(t)
            else: raise ValueError('Unsupported compact transition list entry')
            triples.append(triple)
    elif isinstance(value,dict):
        for source,event_map in value.items():
            need(isinstance(event_map,dict),'Compact transition map must be source -> event -> target')
            triples.extend((source,event,target) for event,target in event_map.items())
    else: raise ValueError('Unsupported compact transitions type: '+type(value).__name__)
    need(triples and all(len(t)==3 and all(isinstance(x,str) and x for x in t) for t in triples),
         'Compact transitions are empty or contain invalid symbols')
    need(len({(s,e) for s,e,_ in triples})==len(triples),'Duplicate/nondeterministic compact transition key')
    return sorted(triples)

def resolve_compact_metadata(record,source_audit,*,id_v2_bound=False):
    """Only old-source metadata. The transition-only variant requires the known ID file."""
    if source_audit is None or not isinstance(record,dict): return record
    compact=record.get('protocol')
    if not isinstance(compact,dict): return record
    only=set(compact)=={'transitions'} and id_v2_bound
    if not only and set(compact)!={'initial_state','transitions'}: return record
    texts=[]
    for field in ('input','user_prompt','prompt','instruction'):
        if isinstance(record.get(field),str) and 'PROTOCOL:' in record[field]: texts.append((field,record[field]))
    for i,m in enumerate(record.get('messages',[])):
        if isinstance(m,dict) and m.get('role')=='user' and isinstance(m.get('content'),str):
            if 'PROTOCOL:' in m['content']: texts.append((f'messages/{i}/content',m['content']))
    details={'compact_protocol':compact,'row_keys':sorted(record),
             'user_input_examples':[{'field':k,'text':t[:5000]} for k,t in texts[:2]]}
    try:
        need(texts,'Compact metadata has no complete same-row user prompt')
        trip=compact_transition_rows(compact['transitions'])
        if not only:
            need(isinstance(compact['initial_state'],str) and compact['initial_state'],'Invalid compact initial state')
        full=[]
        for field,text in texts:
            parsed=parse_rendered(text,source_audit,'/'+field)
            need(len(parsed)==1,'Expected exactly one complete rendered protocol per input')
            full.append(parsed[0])
        p,events,initial=full[0]
        need(all(named_key(q)==named_key(p) and es==events and start==initial for q,es,start in full),
             'Same-row user input representations disagree')
        need(all(q['protocol_id']==p['protocol_id'] for q,_,_ in full),'Same-row rendered protocol IDs disagree')
        actual=sorted((t['source'],t['event'],t['target']) for t in p['transitions'])
        if isinstance(compact['transitions'],dict):
            need(set(compact['transitions']).issubset(p['states']),'Undeclared source state in compact map, including empty entries')
        need(trip==actual,'Compact/rendered transition tables differ')
        need(p['initial_state']==initial,'Rendered PROTOCOL/TRACE initial states differ')
        if not only: need(compact['initial_state']==initial,'Compact/rendered initial states differ')
        if only:
            for k in ('initial_state','start_state','trace_initial_state'):
                if k in record: need(record[k]==initial,'Source row/rendered initial states differ: '+k)
            if 'trace' in record:
                t=record['trace']
                if isinstance(t,list): need(t==events,'Trace list/rendered events differ')
                elif isinstance(t,dict):
                    need(bool({'events','trace_events'} & set(t)),'Unsupported embedded compact trace')
                    for k in ('events','trace_events'):
                        if k in t: need(t[k]==events,'Embedded trace/rendered events differ: '+k)
                    for k in ('initial_state','start_state','trace_initial_state'):
                        if k in t: need(t[k]==initial,'Embedded trace/rendered initial states differ: '+k)
                    if 'protocol_id' in t: need(t['protocol_id']==p['protocol_id'],'Embedded trace protocol ID differs')
                else: raise ValueError('Unsupported embedded compact trace type')
        if 'protocol_id' in record:
            need(record['protocol_id']==p['protocol_id'],'Compact source row/rendered protocol ID differs')
        for field in ('events','trace_events'):
            if field in record:
                need(record[field]==events,'Compact row/rendered full trace differs: '+field)
    except (ValueError,KeyError,TypeError) as exc:
        raise SourceRecordError(str(exc),'/protocol',details) from exc
    source_audit.append({'kind':('bound_id_v2_transitions_verified_against_complete_user_prompt' if only else 'legacy_compact_metadata_verified_against_complete_user_prompt'),
        'json_pointer':'/protocol','protocol_id':p['protocol_id'],
        'raw_compact_protocol_json_sha256':digest(compact),'verified_full_protocol_json_sha256':digest(p),
        'complete_input_fields':[k for k,_ in texts],
        'recovered_fields':(['initial_state'] if only else [])+['states','events','terminal_states'],
        'initial_state_evidence':('explicit same-row PROTOCOL and TRACE; metadata has no initial state' if only else 'compact metadata and same-row PROTOCOL and TRACE'),
        'verification':'Exact complete deterministic transition table; checked available explicit initial states against full user input',
        'labels_used':False,'raw_record_modified':False})
    cloned=dict(record); cloned['protocol']=p
    return cloned

def extract(record,metadata_audit=None,source_audit=None,*,id_v2_bound=False):
    record=resolve_compact_metadata(record,source_audit,id_v2_bound=id_v2_bound)
    graphs,tasks={},set()
    metadata_audit=[] if metadata_audit is None else metadata_audit
    def add(p,pointer):
        p=validate_actual_protocol(p,pointer,source_audit); graphs[named_key(p)]=p
    def walk(x,pointer=''):
        if isinstance(x,dict):
            # Conversation answers/instructions are not candidate protocol data.
            if x.get('role') in ('assistant','system') or x.get('from') in ('gpt','assistant','system'): return
            if PROTO_KEYS<=set(x): add(x,pointer); return
            if is_protocol_schema_document(x):
                metadata_audit.append({'json_pointer':pointer,'classification':'explicit_protocol_JSON_schema'})
                # Descriptions/examples can contain real data; inspect those instead of
                # interpreting the properties' field-name mapping as an actual FSM.
                for key,v in x.items():
                    if isinstance(v,(dict,list)):
                        if key=='properties':
                            for field,description in v.items():
                                walk(description,child_pointer(child_pointer(pointer,key),field))
                        else: walk(v,child_pointer(pointer,key))
                return
            # An incomplete concrete protocol must not become harmless metadata
            # merely because one required key is absent.
            looks_partial=(('trace_id' not in x and len(PROTO_KEYS&set(x))>=4)
                           or ('protocol_id' in x and ('transitions' in x or 'terminal_states' in x))
                           or (pointer.endswith('/protocol') and bool(PROTO_KEYS&set(x))))
            if looks_partial:
                missing=sorted(PROTO_KEYS-set(x))
                raise SourceRecordError('Incomplete protocol-like object; missing '+', '.join(missing),
                                        pointer,{'missing_fields':missing,'present_keys':sorted(x)})
            for k,v in x.items():
                if k in SKIP_FIELDS: continue
                if isinstance(v,str) and 'PROTOCOL:' in v and k in ('input','user_prompt','prompt','instruction','content','value'):
                    try:
                        for p,events,initial in parse_rendered(v,source_audit,child_pointer(pointer,k)):
                            add(p,child_pointer(pointer,k)); tasks.add(digest([named_key(p),initial,events]))
                    except SourceRecordError: raise
                    except (ValueError,KeyError,TypeError) as exc:
                        raise SourceRecordError(str(exc),child_pointer(pointer,k),{'field_type':'rendered_input_text'}) from exc
                elif isinstance(v,(dict,list)): walk(v,child_pointer(pointer,k))
        elif isinstance(x,list):
            for i,item in enumerate(x): walk(item,child_pointer(pointer,i))
    walk(record)
    if isinstance(record,dict) and isinstance(record.get('protocol'),dict) and PROTO_KEYS<=set(record['protocol']):
        p=validate_actual_protocol(record['protocol'],'/protocol',source_audit)
        events=record.get('trace_events',record.get('events'))
        if isinstance(events,list) and events and all(isinstance(e,str) for e in events):
            tasks.add(digest([named_key(p),p['initial_state'],events]))
        rendered=[]
        if isinstance(record.get('user_prompt'),str): rendered+=parse_rendered(record['user_prompt'],source_audit,'/user_prompt')
        for m in record.get('messages',[]):
            if m.get('role')=='user': rendered+=parse_rendered(m['content'],source_audit,'/messages/user/content')
        if rendered:
            need(all(named_key(q)==named_key(p) for q,_,_ in rendered),'Embedded/rendered protocols disagree')
            if isinstance(events,list): need(all(es==events for _,es,_ in rendered),'Embedded/rendered full events disagree')
    return list(graphs.values()),tasks

def is_label_only_record(x):
    return (isinstance(x,dict) and isinstance(x.get('label'),dict) and 'trace_id' in x
            and set(x)<={'trace_id','pair_id','protocol_id','stratum','label'}
            and {'is_valid','state_changes','first_invalid_step'}<=set(x['label']))

def is_input_record(x):
    return isinstance(x,dict) and not is_label_only_record(x) and (bool(INPUT_KEYS&set(x)) or ('protocol_id' in x and 'events' in x))

def token_check(tok,row):
    msgs=row.get('messages')
    need(isinstance(msgs,list) and [m.get('role') for m in msgs]==['system','user','assistant'],'Candidate roles changed')
    need(all(isinstance(m.get('content'),str) for m in msgs),'Nontext message')
    reference=loads(msgs[2]['content'])
    prompt=tok.apply_chat_template(msgs[:2],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    need(prompt.endswith(ASSISTANT_SUFFIX),'Nonthinking assistant boundary changed')
    ids=tok(prompt)['input_ids']; need(ids and all(type(i) is int for i in ids),'Invalid token IDs')
    need(ids==tok(prompt,add_special_tokens=False)['input_ids'],'Default special-token behavior changed')
    need(ids==tok(prompt,truncation=True,max_length=1024)['input_ids'] and len(ids)<=1024,'Prompt would truncate')
    direct=tok.apply_chat_template(msgs[:2],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    need(isinstance(direct,list) and direct and all(type(i) is int and i>=0 for i in direct),
         'Unexpected direct token-ID representation')
    need(ids==direct,'Direct/two-stage token IDs disagree')
    answer=json.dumps(reference,ensure_ascii=False,separators=(',',':'))
    standalone=tok(answer,add_special_tokens=False)['input_ids']
    both=tok(prompt+answer,add_special_tokens=False)['input_ids']
    need(both[:len(ids)]==ids,'Prompt/answer boundary changes input prefix')
    continuation=both[len(ids):]
    need(len(standalone)+1<=256 and len(continuation)+1<=256,'Reference exceeds 256 including EOS')
    return {'trace_id':row['trace_id'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
            'input_ids_sha256':digest(ids),'prompt_tokens':len(ids),
            'reference_tokens_plus_eos':len(standalone)+1,'continuation_tokens_plus_eos':len(continuation)+1}

def self_tests():
    names=[]
    def check(name,yes): need(yes,'Self-test failed: '+name); names.append(name)
    def rejects(name,fn):
        try: fn()
        except ValueError: check(name,True)
        else: check(name,False)
    p,_=H.candidate_protocol(0); q=H.renamed(p)
    check('rename_order_invariance',root_agnostic_certificate(p)==root_agnostic_certificate(q))
    q=copy.deepcopy(p); q['initial_state']='S5'
    check('lookup_root_change_not_novel',root_agnostic_certificate(p)==root_agnostic_certificate(q))
    q['terminal_states']=['S4']
    check('terminal_marker_retained',root_agnostic_certificate(p)!=root_agnostic_certificate(q))
    q=copy.deepcopy(p); q['states'].append('ISOLATED')
    check('unreachable_nodes_retained',root_agnostic_certificate(p)!=root_agnostic_certificate(q))
    q=copy.deepcopy(p); t=dict(p['transitions'][0]); t['event']='EXTRA'; q['events'].append('EXTRA'); q['transitions'].append(t)
    check('edge_multiplicity_retained',root_agnostic_certificate(p)!=root_agnostic_certificate(q))
    text='PROTOCOL:\nprotocol_id: p\nstates: A, B\ninitial_state: A\nterminal_states: B\nevents: x, y\ntransitions:\n  A + x -> B\n\nTRACE:\ninitial_state: A\nevents:\n  1. y\n  2. x\n\nTASK:\nReturn JSON.'
    graph,events,_=parse_rendered(text)[0]
    check('full_invalid_suffix',events==['y','x'])
    check('user_only_messages',len(extract({'messages':[{'role':'user','content':text}]})[0])==1)
    check('assistant_excluded_from_graph_pool',len(extract({'messages':[{'role':'assistant','content':text}]})[0])==0)
    check('embedded_protocol',len(extract({'protocol':graph,'events':events})[0])==1)
    check('A_B_same_ID_not_collapsed',len(extract({'protocols':{'A':p,'B':q}})[0])==2)
    for field in ('states','events'):
        for name,value in (('empty',[]),('duplicate',['X','X']),('string','X'),('object',{'type':'array'})):
            bad=copy.deepcopy(p); bad[field]=value
            try: extract({'wrapper':{'protocol':bad}})
            except SourceRecordError as exc:
                check(field+'_'+name+'_located',exc.pointer=='/wrapper/protocol/'+field and field in exc.details['fields'])
            else: check(field+'_'+name+'_located',False)
    bad=copy.deepcopy(p); bad['events']=[]
    rejects('valid_and_broken_graph_still_blocks',lambda:extract({'protocols':{'A':p,'B':bad}}))
    bad['$schema']='https://json-schema.org/draft/2020-12/schema'
    rejects('schema_tag_cannot_exempt_broken_data',lambda:extract({'protocol':bad}))
    schema={'type':'object','properties':{
        'states':{'type':'array','items':{'type':'string'}},
        'events':{'type':'array','items':{'type':'string'}},
        'terminal_states':{'type':'array','items':{'type':'string'}},
        'initial_state':{'type':'string'},'transitions':{'type':'array','items':{'type':'object'}}}}
    meta=[]; check('explicit_schema_metadata',not extract({'schema':schema},meta)[0] and meta[0]['json_pointer']=='/schema')
    s=copy.deepcopy(schema); s['examples']=[p]
    check('schema_examples_still_checked',len(extract(s)[0])==1)
    s['examples']=[bad]
    rejects('broken_schema_example_still_blocks',lambda:extract(s))
    s=copy.deepcopy(p); s['events']=[]; s['role']='assistant'
    check('assistant_filter_before_shape_recognition',not extract({'messages':[s]})[0])
    for field in sorted(PROTO_KEYS):
        bad=copy.deepcopy(p); bad.pop(field)
        rejects('top_level_missing_'+field,lambda bad=bad:extract(bad))
        rejects('nested_missing_'+field,lambda bad=bad:extract({'wrapper':{'protocol':bad}}))
    rejects('malformed_rule',lambda:parse_rendered(text.replace('A + x -> B','A invalid B')))
    rejects('malformed_step',lambda:parse_rendered(text.replace('  2. x','  5. x')))
    bad=copy.deepcopy(graph); bad['initial_state']='B'
    rejects('embedded_render_mismatch',lambda:extract({'protocol':bad,'user_prompt':text,'events':events}))
    rejects('duplicate_JSON_keys',lambda:loads('{"x":1,"x":2}'))
    check('label_only_annotations_not_inputs',not is_input_record({'trace_id':'x','protocol_id':'p','label':{'is_valid':True,'state_changes':[],'first_invalid_step':None}}))
    class FakeTokenizer:
        def __init__(self,special=False,boundary=False): self.special,self.boundary,self.roles=special,boundary,[]
        def apply_chat_template(self,messages,tokenize=False,**kwargs):
            self.roles.append([m['role'] for m in messages]); s=''.join(m['content'] for m in messages)+ASSISTANT_SUFFIX
            return self(s,add_special_tokens=False)['input_ids'] if tokenize else s
        def __call__(self,text,add_special_tokens=True,truncation=False,max_length=None):
            ids=[ord(c) for c in text]
            if self.special and add_special_tokens: ids=[999]+ids
            if self.boundary and text.endswith('{}'): ids[0]=999
            if truncation: ids=ids[:max_length]
            return {'input_ids':ids}
    row={'trace_id':'test','messages':[{'role':'system','content':'S'},{'role':'user','content':'U'},{'role':'assistant','content':'{}'}]}
    fake=FakeTokenizer(); r=token_check(fake,row)
    check('no_answer_passed_to_template',all(x==['system','user'] for x in fake.roles))
    check('EOS_reserved',r['reference_tokens_plus_eos']==3)
    rejects('special_token_drift',lambda:token_check(FakeTokenizer(special=True),row))
    rejects('boundary_drift',lambda:token_check(FakeTokenizer(boundary=True),row))
    r=copy.deepcopy(row); r['messages'][1]['content']='x'*1025
    rejects('prompt_overflow',lambda:token_check(fake,r))
    r=copy.deepcopy(row); r['messages'][2]['content']=json.dumps({'long':'x'*300})
    rejects('answer_overflow',lambda:token_check(fake,r))
    r=copy.deepcopy(row); r['messages'].append({'role':'user','content':'x'})
    rejects('unexpected_roles',lambda:token_check(fake,r))
    from collections import UserDict
    class FakeV5(FakeTokenizer):
        def apply_chat_template(self,messages,tokenize=False,return_dict=True,**kwargs):
            result=super().apply_chat_template(messages,tokenize=tokenize,**kwargs)
            return UserDict({'input_ids':result,'attention_mask':[1]*len(result)}) if tokenize and return_dict else result
    v5=FakeV5()
    check('V5_default_is_mapping',isinstance(v5.apply_chat_template(row['messages'][:2],tokenize=True),UserDict))
    check('V5_explicit_flat_ids_match',token_check(v5,row)['prompt_tokens']==token_check(fake,row)['prompt_tokens'])
    class FakeWrongIDs(FakeV5):
        def apply_chat_template(self,messages,tokenize=False,return_dict=True,**kwargs):
            x=super().apply_chat_template(messages,tokenize=tokenize,return_dict=return_dict,**kwargs)
            if tokenize and not return_dict: return [999]+x[1:]
            return x
    rejects('V5_real_id_difference_still_blocks',lambda:token_check(FakeWrongIDs(),row))
    class FakeBatchedIDs(FakeV5):
        def apply_chat_template(self,messages,tokenize=False,return_dict=True,**kwargs):
            x=super().apply_chat_template(messages,tokenize=tokenize,return_dict=return_dict,**kwargs)
            return [x] if tokenize and not return_dict else x
    rejects('V5_nested_ids_not_silently_flattened',lambda:token_check(FakeBatchedIDs(),row))
    compact_row={'protocol_id':'p','protocol':{'initial_state':'A','transitions':graph['transitions']},
        'messages':[{'role':'user','content':text},{'role':'assistant','content':'NOT USED AS GRAPH OR LABEL'}]}
    before=stable(compact_row); compact_log=[]
    ps,_=extract(compact_row,source_audit=compact_log)
    check('compact_metadata_from_full_input',len(ps)==1 and named_key(ps[0])==named_key(graph))
    check('compact_raw_record_unchanged',stable(compact_row)==before)
    check('compact_audit_no_label_use',any(x['kind']=='legacy_compact_metadata_verified_against_complete_user_prompt' and not x['labels_used'] for x in compact_log))
    for form in ([['A','x','B']],{'A':{'x':'B'}}):
        c=copy.deepcopy(compact_row); c['protocol']['transitions']=form
        check('compact_supported_transition_'+type(form).__name__,named_key(extract(c,source_audit=[])[0][0])==named_key(graph))
    rejects('compact_candidate_stays_strict',lambda:extract(compact_row))
    for case in ('initial','transition','duplicate_key','no_input','incomplete_render','id','trace'):
        c=copy.deepcopy(compact_row)
        if case=='initial': c['protocol']['initial_state']='B'
        elif case=='transition': c['protocol']['transitions'][0]['target']='A'
        elif case=='duplicate_key': c['protocol']['transitions'].append(copy.deepcopy(c['protocol']['transitions'][0]))
        elif case=='no_input': c['messages']=[]
        elif case=='incomplete_render': c['messages'][0]['content']=text.replace('terminal_states: B\n','')
        elif case=='id': c['protocol_id']='wrong'
        else: c['events']=['x','x']
        rejects('compact_mismatch_'+case,lambda c=c:extract(c,source_audit=[]))
    rejects('compact_unknown_key_encoding_not_guessed',lambda:compact_transition_rows({'A|x':'B'}))
    short=copy.deepcopy(compact_row); del short['protocol']['initial_state']
    short['initial_state']='A'; short['trace']={'initial_state':'A','events':['y','x']}
    old=stable(short); log=[]
    g1,t1=extract(short,source_audit=log,id_v2_bound=True)
    g2,t2=extract(compact_row,source_audit=[])
    check('id_v2_graph_and_task_equal',len(g1)==len(g2)==1 and named_key(g1[0])==named_key(g2[0]) and len(t1)==1 and t1==t2)
    check('id_v2_original_unchanged',stable(short)==old)
    check('id_v2_verified_not_imputed_initial',len(log)==1 and 'initial_state' in log[0]['recovered_fields'] and not log[0]['labels_used'])
    rejects('id_v2_unbound_old_source_rejected',lambda:extract(short,source_audit=[]))
    rejects('id_v2_candidate_strict_even_with_file_flag',lambda:extract(short,id_v2_bound=True))
    map_case=copy.deepcopy(short); map_case['protocol']['transitions']={'A':{'x':'B'},'B':{}}
    check('declared_empty_map_preserves_graph',named_key(extract(map_case,source_audit=[],id_v2_bound=True)[0][0])==named_key(graph))
    map_case['protocol']['transitions']['UNDECLARED']={}
    rejects('undeclared_empty_map_cannot_disappear',lambda:extract(map_case,source_audit=[],id_v2_bound=True))
    for name in ('no_user','no_initial_declaration','protocol_trace_disagree','metadata_transition_diff',
                 'duplicate_transition','row_initial_diff','row_nested_initial_diff','trace_diff','user_alias_diff','extra_metadata'):
        c=copy.deepcopy(short)
        if name=='no_user': c['messages'][0]['role']='assistant'
        elif name=='no_initial_declaration': c['messages'][0]['content']=text.replace('initial_state: A\nterminal_states:','terminal_states:')
        elif name=='protocol_trace_disagree': c['messages'][0]['content']=text.replace('TRACE:\ninitial_state: A','TRACE:\ninitial_state: B')
        elif name=='metadata_transition_diff': c['protocol']['transitions'][0]['target']='A'
        elif name=='duplicate_transition': c['protocol']['transitions']*=2
        elif name=='row_initial_diff': c['initial_state']='B'
        elif name=='row_nested_initial_diff': c['trace']['initial_state']='B'
        elif name=='trace_diff': c['trace']['events']=['x']
        elif name=='user_alias_diff': c['user_prompt']=text.replace('protocol_id: p','protocol_id: q')
        else: c['protocol']['unknown']='?'
        rejects('id_v2_reject_'+name,lambda c=c:extract(c,source_audit=[],id_v2_bound=True))
    legacy={'protocol_id':'legacy','states':['A','B','C'],'events':['x','y','x'],'initial_state':'A','terminal_states':['C'],
            'transitions':[{'source':'A','event':'x','target':'B'},{'source':'B','event':'x','target':'C'},
                           {'source':'A','event':'y','target':'C'}]}
    original=stable(legacy); audit=[]
    rejects('candidate_duplicate_alphabet_still_rejected',lambda:extract({'protocol':legacy}))
    ps,ts=extract({'protocol':legacy,'events':['x','x']},source_audit=audit)
    check('legacy_same_event_different_states_accepted',len(ps)==1 and len(ps[0]['transitions'])==3)
    check('legacy_alphabet_only_normalized',ps[0]['events']==['x','y'] and ps[0]['transitions']==legacy['transitions'])
    check('legacy_input_object_unchanged',stable(legacy)==original)
    check('legacy_audit_preserves_raw_declarations',audit and audit[0]['raw_events']==['x','y','x'] and not audit[0]['strict_original_schema_valid'])
    check('legacy_execution_preserved',H.independent_reference(ps[0],['x','x'])['is_valid'])
    for change in ('same_transition','conflicting_transition','states','terminal_states','empty_events','wrong_event_type','undeclared_event'):
        bad=copy.deepcopy(legacy)
        if change in ('same_transition','conflicting_transition'):
            t=copy.deepcopy(bad['transitions'][0])
            if change=='conflicting_transition': t['target']='C'
            bad['transitions'].append(t)
        elif change in ('states','terminal_states'): bad[change].append(bad[change][0])
        elif change=='empty_events': bad['events']=[]
        elif change=='wrong_event_type': bad['events']=['x',3]
        else: bad['transitions'][0]['event']='UNDECLARED'
        rejects('legacy_still_blocks_'+change,lambda bad=bad:extract({'protocol':bad},source_audit=[]))
    bad=copy.deepcopy(legacy); bad['states']=[]
    rejects('legacy_and_bad_graph_record_still_blocks',lambda:extract({'protocols':[legacy,bad]},source_audit=[]))
    legacy_text=('PROTOCOL:\nprotocol_id: legacy\nstates: A, B, C\ninitial_state: A\nterminal_states: C\nevents: x, y, x\n'
                 'transitions:\n  A + x -> B\n  B + x -> C\n  A + y -> C\n\nTRACE:\ninitial_state: A\nevents:\n  1. x\n  2. x\n\nTASK:\nReturn JSON.')
    check('legacy_rendered_embedded_agreement',len(extract({'protocol':legacy,'events':['x','x'],'user_prompt':legacy_text},source_audit=[])[0])==1)
    rejects('legacy_rendered_candidate_still_rejected',lambda:extract({'messages':[{'role':'user','content':legacy_text}]}))
    with tempfile.TemporaryDirectory(prefix='n1_3_bpe_unit_') as td:
        d=Path(td); model={'model':{'type':'BPE','vocab':{'a':0,'b':1,'ab':2,'c':3,'abc':4},'merges':[['a','b'],['ab','c']]},
                          'added_tokens':[{'id':5,'content':'<special>'}]}
        write_json(d/'tokenizer.json',model)
        def originals():
            write_json(d/'vocab.json',model['model']['vocab'])
            (d/'merges.txt').write_text('#version: 0.2\na b\nab c\n',encoding='utf-8')
        originals(); before={p.name:sha(p) for p in d.iterdir()}
        bpe=check_bpe_sidecars(d,lambda p:p)
        check('BPE_sidecars_equivalent',bpe['files']['vocab.json']['entries']==5 and bpe['files']['merges.txt']['pairs']==2)
        check('BPE_sidecar_check_readonly',before=={p.name:sha(p) for p in d.iterdir()})
        for name in ('boolean_id','changed_id','missing_token','added_token_in_base_vocab'):
            originals(); v=dict(model['model']['vocab'])
            if name=='boolean_id': v['b']=True
            elif name=='changed_id': v['b']=99
            elif name=='missing_token': v.pop('b')
            else: v['<special>']=5
            write_json(d/'vocab.json',v)
            rejects('BPE_'+name,lambda:check_bpe_sidecars(d,lambda p:p))
        for name,text in (
            ('order','#version: 0.2\nab c\na b\n'),('extra','#version: 0.2\na b\nab c\na c\n'),
            ('trailing_space','#version: 0.2\na b \nab c\n'),('header','#bad\na b\nab c\n'),
            ('blank','#version: 0.2\na b\n\nab c\n')):
            originals(); (d/'merges.txt').write_text(text,encoding='utf-8')
            rejects('BPE_merge_'+name,lambda:check_bpe_sidecars(d,lambda p:p))
        originals(); (d/'merges.txt').unlink(); (d/'vocab.json').unlink()
        check('BPE_sidecars_optional',check_bpe_sidecars(d,lambda p:p)['files']=={})
    return {'passed':len(names),'total':len(names),'cases':names,'scope':'constructed only; fake-tokenizer tests are not real tokenization'}

def check_bpe_sidecars(tok_dir,bind):
    embedded=read_json(tok_dir/'tokenizer.json')
    model=embedded.get('model',{})
    need(model.get('type')=='BPE','Expected bound BPE tokenizer model')
    result={'method':'Exact semantic equality with hash-bound tokenizer.json; model vocabulary only, ordered merges unchanged',
            'files':{},'model_vocab_size':len(model.get('vocab',{}))}
    vp=tok_dir/'vocab.json'
    if vp.is_file():
        bind(vp); vocab=read_json(vp)
        need(isinstance(vocab,dict) and all(isinstance(k,str) and type(v) is int for k,v in vocab.items()),
             'Invalid vocab.json token/ID types')
        need(vocab==model.get('vocab'),'vocab.json disagrees with bound tokenizer.json model.vocab')
        result['files']['vocab.json']={'sha256':sha(vp),'entries':len(vocab),'matches_bound_model_vocab':True}
    mp=tok_dir/'merges.txt'
    if mp.is_file():
        bind(mp); lines=mp.read_text(encoding='utf-8').splitlines()
        need(lines and lines[0]=='#version: 0.2','Unexpected BPE merges header')
        external=[]
        for i,line in enumerate(lines[1:],2):
            pair=line.split(' ')
            need(len(pair)==2 and all(pair),f'Invalid merges.txt pair at line {i}')
            external.append(pair)
        expected=model.get('merges')
        need(isinstance(expected,list),'Embedded BPE merges missing')
        canonical=[]
        for pair in expected:
            pair=pair.split(' ') if isinstance(pair,str) else pair
            need(isinstance(pair,list) and len(pair)==2 and all(isinstance(v,str) and v for v in pair),
                 'Invalid embedded BPE merge pair')
            canonical.append(pair)
        need(external==canonical,'merges.txt disagrees with ordered merges in bound tokenizer.json')
        result['files']['merges.txt']={'sha256':sha(mp),'pairs':len(external),'matches_bound_ordered_merges':True}
    return result

def run_tokenizer(args,root,mechanistic,candidates,bind,out):
    e3=read_json(bind(args.e3_plan or mechanistic/'e3_original_prepare_uabxiq4q/plan.json'))
    need(e3.get('plan_hash')==E3_PLAN_HASH and digest(e3['plan'])==E3_PLAN_HASH,'Unexpected E3 frozen plan')
    small=e3['plan']['runtime_identity_from_E2']['small_model_files']
    tok_dir=args.tokenizer_dir or root.parent/'models/Qwen3-8B'
    for name in ('tokenizer.json','tokenizer_config.json'): bind(tok_dir/name,small[name])
    extra=[p for p in tok_dir.iterdir() if p.is_file() and (p.suffix=='.jinja' or p.name in ('special_tokens_map.json','added_tokens.json','tokenizer.model'))]
    need(not extra and not (tok_dir/'chat_templates').exists(),'Unbound tokenizer/template override present: '+str(extra))
    sidecars=check_bpe_sidecars(tok_dir,bind)
    config=read_json(tok_dir/'tokenizer_config.json'); template=config.get('chat_template')
    need(isinstance(template,str),'Unexpected chat template type')
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; os.environ['TOKENIZERS_PARALLELISM']='false'
    from transformers import AutoTokenizer
    from importlib import metadata
    tok=AutoTokenizer.from_pretrained(str(tok_dir),local_files_only=True,trust_remote_code=False,use_fast=True)
    need(tok.is_fast,'Fast tokenizer required; no slow fallback')
    need(tok.chat_template==template and tok.eos_token_id is not None,'Resolved template/EOS mismatch')
    hp=args.historical_tokenization or mechanistic/'e3_original_preflight_6brnct9u/tokenization.json'
    hist=read_json(bind(hp,E3_TOKEN_SHA))
    need(hist.get('status')=='PASS' and len(hist['inputs'])==1560,'Historical tokenizer anchor incomplete')
    for item in hist['inputs']:
        need(hashlib.sha256(item['prompt'].encode()).hexdigest()==item['prompt_sha256'],'Historical prompt integrity failure')
        need(tok(item['prompt'])['input_ids']==item['input_ids'],'Historical token IDs changed: '+item['trace_id'])
    token_rows=[]
    print('Historical tokenizer replay: 1560/1560 PASS. Checking candidate inputs ...',flush=True)
    for i,row in enumerate(candidates,1):
        token_rows.append(token_check(tok,row))
        if i%192==0: print(f'Candidate tokenization: {i}/{len(candidates)}',flush=True)
    result={'status':'PASS','tokenizer_path':str(tok_dir),'class':type(tok).__name__,'is_fast':True,'sidecar_verification':sidecars,
        'transformers':metadata.version('transformers'),'tokenizers':metadata.version('tokenizers'),
        'template_utf8_sha256':hashlib.sha256(template.encode()).hexdigest(),'eos_token_id':tok.eos_token_id,
        'pad_token_id':tok.pad_token_id,'historical_exact_replays':1560,'candidate_checks':len(token_rows),
        'max_prompt_tokens':max(r['prompt_tokens'] for r in token_rows),
        'max_reference_tokens_plus_eos':max(r['reference_tokens_plus_eos'] for r in token_rows),
        'max_continuation_tokens_plus_eos':max(r['continuation_tokens_plus_eos'] for r in token_rows),
        'assistant_reference_passed_to_template':False,'prompt_truncation':False,
        'limits':'1024 is prompt cap; 256 reserves reference continuation and one EOS. No model loaded.',
        'new_safety_checks':'Direct/two-stage parity and concatenated-answer boundary are additional N1 checks, not retroactive E3 claims'}
    write_json(out/'tokenization_checks.json',token_rows)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--feasibility-report',type=Path); ap.add_argument('--output-parent',type=Path)
    ap.add_argument('--prior-data-root',type=Path,action='append',default=[])
    for name in ('e1-dir','e1b-dir','e1c-dir','e2-dir','e3-plan','historical-tokenization','tokenizer-dir'):
        ap.add_argument('--'+name,type=Path)
    ap.add_argument('--source-only',action='store_true',help='Diagnostic only; cannot produce full PASS')
    ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    hp=Path(__file__).with_name('A5_N1_build_feasibility.py')
    need(hp.is_file() and sha(hp)==FEASIBILITY_SHA,'Frozen N1.2 helper missing/changed')
    global H
    spec=importlib.util.spec_from_file_location('n1_2_bound_for_3',hp); H=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True; spec.loader.exec_module(H)
    tests=self_tests(); print(f"N1.3 self-tests: {tests['passed']}/{tests['total']} PASS (constructed only)",flush=True)
    if args.self_test: return
    need(args.feasibility_report is not None,'--feasibility-report is required')
    started=time.monotonic(); bound={}
    def bind(path,expected=None):
        item=file_info(path); need(expected is None or item['sha256']==expected,'Bound hash mismatch: '+str(path))
        bound[item['path']]=item; return Path(item['path'])
    fpath=bind(args.feasibility_report); feas=read_json(fpath)
    need(feas.get('status')=='FEASIBILITY_PASS_NOT_FROZEN_NOT_FOR_INFERENCE','N1.2 not complete')
    bind(__file__); bind(hp,feas['script']['sha256'])
    for item in feas['sources']: bind(item['path'],item['sha256'])
    overlap=read_json(bind(feas['overlap_report']['path'],feas['overlap_report']['sha256']))
    inv=read_json(bind(overlap['inventory']['path'],overlap['inventory']['sha256']))
    root=Path(inv['root']).resolve(); mechanistic=root/'outputs/a5_mechanistic'
    parent=args.output_parent or root/'outputs/paper_supplement'; parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='n1_sources_tokens_',dir=str(parent))); print('Report directory:',out,flush=True)
    report={'stage':'N1_3_declared_corpus_and_token_budget','status':'RUNNING','self_tests':tests,
        'feasibility_report':file_info(fpath),'model_inference_run':False,'gpu_inference_run':False,
        'old_sources_modified':False,'ready_for_inference':False,'statistical_plan_frozen':False,
        'confirmation_dataset_frozen':False,'all_external_training_or_tuning_sources_proven':False,
        'source_issues':[],'tokenizer':{'status':'NOT_RUN'}}
    try:
        for line in (fpath.parent/'sha256sums.txt').read_text(encoding='utf-8').splitlines():
            h,name=line.split('  ',1); need(Path(name).name==name,'Unsafe candidate manifest path'); bind(fpath.parent/name,h)
        protocols=read_records(fpath.parent/'candidate_protocols.jsonl'); candidates=read_records(fpath.parent/'candidate_inputs.jsonl')
        need(len(protocols)==feas['candidate_groups'] and len(candidates)==feas['candidate_inputs'],'Candidate counts changed')
        certs=defaultdict(list)
        for p in protocols: certs[root_agnostic_certificate(p)].append(p['protocol_id'])
        candidate_tasks=set(); registry={p['protocol_id']:p for p in protocols}
        for row in candidates:
            ps,ts=extract(row); need(len(ps)==1,'Candidate graph extraction failed')
            need(named_key(ps[0])==named_key(registry[row['protocol_id']]),'Candidate rendered rules changed')
            _,events,initial=parse_rendered(row['messages'][1]['content'])[0]; gold=loads(row['messages'][2]['content'])
            need(initial==ps[0]['initial_state'] and stable(H.independent_reference(ps[0],events))==stable(gold),'Candidate reference replay failed')
            candidate_tasks.update(ts)
        need(len(candidate_tasks)==len(candidates),'Repeated candidate input')
        report.update(candidate_groups=len(protocols),candidate_inputs=len(candidates),
                      candidate_root_agnostic_collisions=[v for v in certs.values() if len(v)>1])
        roots=[root/'datasets',root/'data']+[p.resolve() for p in args.prior_data_root]
        roots=list(dict.fromkeys(p.resolve() for p in roots if p.is_dir()))
        report['declared_data_roots']=[str(p) for p in roots]; files=set(); counts={}
        for dr in roots:
            files.update(p.resolve() for p in dr.rglob('*') if p.is_file() and p.suffix.lower() in ('.jsonl','.json'))
        def issue(message): report['source_issues'].append(message)
        for rel,n in KNOWN_DATA.items():
            matches=[p/rel for p in roots if (p/rel).is_file()]
            if not matches: issue('MISSING_DECLARED_PRIOR: '+rel)
            for p in matches: files.add(p.resolve()); counts[p.resolve()]=n
        dirs={'e1':args.e1_dir or mechanistic/'e1_pilot_1434qhe7',
              'e1b':args.e1b_dir or mechanistic/'e1_lookup_1434qhe7_v1',
              'e1c':args.e1c_dir or mechanistic/'e1c_history_hints_1434qhe7_v1',
              'e2':args.e2_dir or mechanistic/'e2_data_m9m8eh8f'}
        report['declared_mechanistic_roots']={k:str(v) for k,v in dirs.items()}
        def require(path,n=None,expected=None):
            if not path.is_file(): issue('MISSING_DECLARED_PRIOR: '+str(path)); return False
            bind(path,expected); files.add(path.resolve())
            if n is not None: counts[path.resolve()]=n
            return True
        id_v2=(root/ID_V2_REL).resolve()
        id_v2_found=require(id_v2,360,ID_V2_SHA)
        report['id_v2_source']={'path':str(id_v2),'expected_sha256':ID_V2_SHA,'hash_verified':id_v2_found}
        for label in ('e1','e1b'):
            d=dirs[label]
            if require(d/'manifest.json'):
                m=read_json(d/'manifest.json'); need(m.get('status')=='PASS_ALL_CHECKS',label+' manifest not PASS')
                need(isinstance(m.get('dataset_sha256'),str),label+' dataset hash absent')
                require(d/'pilot.jsonl',96,m['dataset_sha256'])
                if label=='e1': require(d/'protocol_groups.json',expected=m['protocol_groups_sha256'])
        d=dirs['e1c']
        if require(d/'design.json'):
            design=read_json(d/'design.json')
            need(design.get('status')=='PASS_ALL_CHECKS','E1c design not PASS')
            for condition in ('initial_hint','state_hint'):
                entry=design['datasets'][condition]
                require(d/condition/'pilot.jsonl',96,entry['sha256'])
                if require(d/condition/'manifest.json',expected=entry['manifest_sha256']):
                    m=read_json(d/condition/'manifest.json')
                    need(m.get('status')=='PASS_ALL_CHECKS' and m.get('rows')==96 and m.get('quartets')==24,
                         'E1c manifest incomplete')
                    need(m.get('dataset_sha256')==entry['sha256'],'E1c manifest/design dataset binding differs')
        d=dirs['e2']
        if require(d/'design.json'):
            design=read_json(d/'design.json'); need(design.get('status')=='PASS_ALL_CHECKS','E2 source design not PASS')
            for rel,expected in design['files_sha256'].items():
                p=(d/rel).resolve(); need(p.is_relative_to(d.resolve()),'Unsafe E2 manifest path')
                if not p.is_file(): issue('MISSING_E2_BOUND_FILE: '+str(p))
                else: bind(p,expected)
            for partition,n in (('discovery',384),('confirmation',768)):
                for arm in ('history','lookup'): require(d/partition/arm/'inputs.jsonl',n)
            require(d/'protocol_groups.json'); require(d/'source_binding.json')
            if (d/'source_binding.json').is_file():
                b=read_json(d/'source_binding.json')['configuration']
                for name,key in (('pilot.jsonl','pilot_sha256'),('manifest.json','pilot_manifest_sha256')):
                    p=dirs['e1']/name
                    if p.is_file(): bind(p,b[key])
        for seed in (42,43,44):
            for condition in ('baseline','guarded'):
                item=inv['files'].get(f'guarded_run/{seed}/{condition}',{})
                if item.get('exists'):
                    run=read_json(bind(item['path'],item['sha256']))
                    expected=run.get('settings',{}).get('data_sha256')
                    need(isinstance(expected,str) and len(expected)==64,'Guarded recorded data hash missing')
                    matches=[dr/'confirm20261003/eval/diagnostic_runner_v12.jsonl' for dr in roots
                             if (dr/'confirm20261003/eval/diagnostic_runner_v12.jsonl').is_file()]
                    if not any(sha(p)==expected for p in matches):
                        issue(f'GUARDED_RECORDED_DATA_HASH_NOT_FOUND: seed{seed}/{condition}')
        # Discover additional data JSONL, but never recursively ingest model outputs.
        skipped_mechanistic=[]
        for d in dirs.values():
            if not d.is_dir(): continue
            for location,subdirs,names in os.walk(d):
                excluded=[name for name in subdirs if 'behavior' in name.lower() or name.lower() in ('__pycache__','predictions','workers')]
                skipped_mechanistic.extend(str(Path(location)/name) for name in excluded)
                subdirs[:]=[name for name in subdirs if name not in excluded]
                for name in names:
                    if name.endswith('.jsonl'):
                        if any(word in name.lower() for word in ('prediction','output','result')):
                            skipped_mechanistic.append(str(Path(location)/name))
                        else: files.add((Path(location)/name).resolve())
        report['excluded_model_output_paths_not_prior_data']=skipped_mechanistic
        for key in ('e1_pilot_1434qhe7','e2_data_m9m8eh8f'):
            entry=inv['files'].get('prior/'+key,{})
            if entry.get('exists'): bind(entry['path'],entry['sha256'])
        prior_certs=defaultdict(list); prior_tasks=set(); audits=[]; graph_cache={}; registry_cache={}; annotation_cache={}
        def register(p,source):
            nk=named_key(p)
            if nk not in graph_cache: graph_cache[nk]=root_agnostic_certificate(p)
            key=graph_cache[nk]
            if len(prior_certs[key])<8 and source not in prior_certs[key]: prior_certs[key].append(source)
        source_errors=[]; schema_annotations=[]; compatibility_audit=[]
        for number,path in enumerate(sorted(files,key=str),1):
            report['active_source']={'file':str(path),'file_index_1based':number}
            print(f'[source {number}/{len(files)}] {path}',flush=True)
            bind(path,ID_V2_SHA if path==id_v2 else None); records=read_located_records(path)
            if path in counts: need(len(records)==counts[path],'Unexpected source row count: '+str(path))
            graph_rows=graph_records=references=unsupported=annotations=bad_rows=0
            for i,line_no,row,decode_error in records:
                report['active_source'].update(record_index_1based=i,physical_line_1based=line_no)
                try:
                    if decode_error is not None: raise SourceRecordError(str(decode_error),'',{'stage':'JSON_decode'})
                    meta=[]; legacy=[]
                    ps,ts=extract(row,meta,legacy,id_v2_bound=id_v2_found and path==id_v2)
                    schema_annotations.extend(dict(file=str(path),record_index_1based=i,physical_line_1based=line_no,**item) for item in meta)
                    if is_label_only_record(row):
                        # Annotation alone is not input evidence: require exact source trace resolution.
                        annotations+=1
                        raw_dir=path.parent.parent/'raw'
                        rp,tp=raw_dir/'protocols.jsonl',raw_dir/'traces.jsonl'
                        need(rp.is_file() and tp.is_file(),'Label-only annotation has no bound raw source: '+str(path))
                        if tp not in annotation_cache:
                            bind(tp); bind(rp)
                            traces=read_records(tp); refs=read_records(rp)
                            need(len({t['trace_id'] for t in traces})==len(traces),'Duplicate annotation source trace ID')
                            annotation_cache[tp]=({t['trace_id']:t for t in traces},{p['protocol_id']:p for p in refs})
                        trace_map,protocol_map=annotation_cache[tp]
                        need(row['trace_id'] in trace_map,'Annotation trace not in source')
                        t=trace_map[row['trace_id']]
                        need(t['protocol_id']==row['protocol_id'] and row['protocol_id'] in protocol_map,'Annotation protocol mismatch')
                        p=validate_actual_protocol(protocol_map[row['protocol_id']],'/resolved_registry',legacy)
                        need(stable(H.independent_reference(p,t['events']))==stable(row['label']),'Annotation label/source replay mismatch')
                        ps=[p]; ts.add(digest([named_key(p),p['initial_state'],t['events']]))
                    if not ps and isinstance(row,dict) and 'protocol_id' in row and isinstance(row.get('events'),list):
                        options=[]
                        for ancestor in [path.parent]+list(path.parent.parents)[:3]:
                            options += [ancestor/'protocols.jsonl',ancestor/'raw/protocols.jsonl']
                        for rp in dict.fromkeys(options):
                            if rp.is_file() and rp!=path:
                                if rp not in registry_cache:
                                    bind(rp); registry_cache[rp]=read_records(rp)
                                matching=[q for q in registry_cache[rp] if isinstance(q,dict) and PROTO_KEYS<=set(q) and q.get('protocol_id')==row['protocol_id']]
                                if matching:
                                    ps=[validate_actual_protocol(q,'/resolved_registry',legacy) for q in matching]; references+=1
                                    for q in ps: ts.add(digest([named_key(q),row.get('initial_state',q['initial_state']),row['events']]))
                                    break
                    if not ps and is_input_record(row): unsupported+=1
                    if ps: graph_rows+=1
                    for p in ps: register(p,str(path)+':'+str(i)); graph_records+=1
                    prior_tasks.update(ts)
                    compatibility_audit.extend(dict(file=str(path),record_index_1based=i,physical_line_1based=line_no,**item)
                                               for item in {digest(x):x for x in legacy}.values())
                except (ValueError,TypeError,KeyError,AttributeError) as exc:
                    bad_rows+=1
                    error={'file':str(path),'record_index_1based':i,'physical_line_1based':line_no,
                           'json_pointer':getattr(exc,'pointer',''),'exception':type(exc).__name__,
                           'message':str(exc),'details':getattr(exc,'details',{})}
                    source_errors.append(error)
                    issue(f'SOURCE_PARSE_ERROR: {path} record={i} line={line_no} pointer={error["json_pointer"]}: {exc}')
                    if bad_rows<=3: print('[SOURCE ERROR] '+stable(error),flush=True)
                    # No partial graphs from a failed extraction enter the exclusion pool.
                    continue
            if unsupported: issue(f'UNRESOLVED_INPUT_ROWS: {path} count={unsupported}')
            if path in counts and graph_rows!=len(records): issue('INCOMPLETE_REQUIRED_GRAPH_COVERAGE: '+str(path))
            audits.append({'path':str(path),'sha256':sha(path),'records':len(records),'rows_with_graphs':graph_rows,
                'graph_records_including_repeats':graph_records,'nearby_registry_resolutions':references,
                'unresolved_input_rows':unsupported,'label_only_annotation_rows':annotations,'source_error_rows':bad_rows,
                'classification':'protocol_or_input_source' if graph_rows else 'metadata_annotations_or_unresolved_no_graphs'})
            if number%25==0: print(f'Prior sources checked: {number}/{len(files)}',flush=True)
        empty=[]
        for dr in roots:
            for p in dr.iterdir():
                if p.is_dir() and not any(q.is_file() and q.suffix.lower() in ('.json','.jsonl') for q in p.rglob('*')): empty.append(str(p))
        collisions=[{'candidate_protocol_ids':certs[c],'prior_examples':prior_certs[c]} for c in sorted(set(certs)&set(prior_certs))]
        report.update(source_files_scanned=len(audits),unique_prior_named_graphs=len(graph_cache),
            unique_prior_root_agnostic_certificates=len(prior_certs),prior_task_keys=len(prior_tasks),
            prior_graph_collisions=collisions,prior_input_key_matches=len(candidate_tasks&prior_tasks),
            empty_or_no_supported_data_directories=empty,file_audits=audits)
        report['source_errors']=source_errors
        report['explicit_schema_metadata']=schema_annotations
        report['legacy_alphabet_compatibility']={'rows':len({(x['file'],x['record_index_1based']) for x in compatibility_audit}),
            'files':len({x['file'] for x in compatibility_audit}),'objects_logged':len(compatibility_audit),
            'scope':'Old exclusion corpus only. Duplicate event declarations normalized in memory; original text, transitions and labels unchanged. This is not strict-schema validity or historical execution verification.'}
        # Different compatibility paths are reported separately; do not call
        # compact metadata reconstruction an alphabet-normalization result.
        alphabet=[x for x in compatibility_audit if x['kind']=='legacy_duplicate_event_declarations_for_exclusion_only']
        compact=[x for x in compatibility_audit if x['kind']=='legacy_compact_metadata_verified_against_complete_user_prompt']
        transitions_only=[x for x in compatibility_audit if x['kind']=='bound_id_v2_transitions_verified_against_complete_user_prompt']
        def compatibility_counts(xs):
            return {'rows':len({(x['file'],x['record_index_1based']) for x in xs}),
                    'files':len({x['file'] for x in xs}),'objects_logged':len(xs)}
        report['legacy_alphabet_compatibility'].update(compatibility_counts(alphabet))
        report['bound_id_v2_transitions_only']={**compatibility_counts(transitions_only),
            'scope':'Only the hash-bound historical ID v2 file; PROTOCOL and TRACE declare the same initial state, compact rules exactly match the entire rendered table.'}
        report['legacy_compact_metadata_compatibility']={
            **compatibility_counts(compact),
            'scope':'Old sources only; declarations come from same-row complete user prompt, initial state and full transition table exactly verified. No label-based repair or source-file edits.'}
        report.pop('active_source',None)
        write_json(out/'source_errors.json',source_errors)
        write_json(out/'schema_metadata.json',schema_annotations)
        write_json(out/'legacy_alphabet_compatibility.json',alphabet)
        write_json(out/'legacy_compact_metadata_compatibility.json',compact)
        write_json(out/'bound_id_v2_transitions_only.json',transitions_only)
        report['declared_source_coverage_complete']=not report['source_issues']
        print(f"Declared source issues: {len(report['source_issues'])}; candidate/prior topology collisions: {len(collisions)}",flush=True)
        if args.source_only: report['tokenizer']={'status':'NOT_RUN_SOURCE_ONLY_MODE'}
        else:
            try: report['tokenizer']=run_tokenizer(args,root,mechanistic,candidates,bind,out)
            except Exception as exc:
                report['tokenizer']={'status':'FAILED_OR_UNAVAILABLE','error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()}
        report['scope']={
          'source_pool':'Declared project datasets/data roots plus named E1/E1b/E1c/E2 files. All file paths/bytes listed; metadata without graph inputs separately listed.',
          'unknown_external_sources':'NOT VERIFIED; unavailable local files do not prove historical tuning absence.',
          'empty_directories':'Listed as empty/unavailable, not claimed as covered datasets.',
          'structure':'Initial-state-agnostic, terminal-colored, event-name-erased directed multigraph invariant; unreachable nodes and parallel edges retained.',
          'collisions':'Same certificate conservatively blocks; not proof of isomorphism. No candidates silently dropped.',
          'engineering':'Original-set engineering graphs covered by original registry; E2 discovery engineering graphs by discovery arm. Unknown custom engineering graphs not proven absent.',
          'inference':'Not implemented/authorized; sample-size/precision, final analysis freeze and runtime preflight still pending.'}
        report['sources']=list(bound.values())
        for item in report['sources']: need(sha(item['path'])==item['sha256'],'Source changed during audit: '+item['path'])
        report['source_bytes_rechecked']=True
        good=(not report['source_issues'] and not collisions and not report['candidate_root_agnostic_collisions']
              and report['prior_input_key_matches']==0 and report['tokenizer']['status']=='PASS')
        report['status']='DECLARED_POOL_AND_TOKEN_CHECKS_PASS_NOT_FROZEN' if good else 'CHECKS_INCOMPLETE_DO_NOT_INFER'
        report['elapsed_seconds']=round(time.monotonic()-started,3); write_json(out/'report.json',report)
        token_summary={k:v for k,v in report['tokenizer'].items() if k!='traceback'}
        lines=['=== N1.3 v5 DECLARED SOURCES AND TOKEN BUDGET ===','status: '+report['status'],
            f'Candidate groups/inputs: {len(protocols)}/{len(candidates)}; original candidates unchanged',
            f'Declared source files: {len(audits)}; unique named graphs: {len(graph_cache)}',
            f'Root-agnostic topology collisions: prior={len(collisions)}, within-candidates={len(report["candidate_root_agnostic_collisions"])}',
            f'Exact named-task input matches: {report["prior_input_key_matches"]}',
            f'Declared source coverage issues: {len(report["source_issues"])}','Tokenizer: '+stable(token_summary),
            f'Located source-error rows: {len(source_errors)}; explicit schema metadata nodes: {len(schema_annotations)}',
            'Legacy alphabet compatibility (not strict schema): '+stable(report['legacy_alphabet_compatibility']),
            'Legacy compact metadata matched to full input: '+stable(report['legacy_compact_metadata_compatibility']),
            'Bound ID v2 transitions-only matched to full input: '+stable(report['bound_id_v2_transitions_only']),
            'Empty/no-data directories: '+stable(empty),'Source issues (first 20; all retained in report.json): '+stable(report['source_issues'][:20]),
            'Source error details (first 3): '+stable(source_errors[:3]),
            'Known declared corpus only; unknown tuning/pretraining exposure NOT proven absent.',
            'Statistical size / final analysis freeze / runtime preflight: NOT DONE.',
            'GPU/model inference/training: NOT RUN; ready_for_inference=False.','Saved: '+str(out/'report.json')]
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (out/'sha256sums.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file()),encoding='utf-8')
        print('\n'+'\n'.join(lines),flush=True)
    except Exception as exc:
        report.update(status='FAILED_DO_NOT_PROCEED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        write_json(out/'error.json',report); raise

if __name__=='__main__': main()
