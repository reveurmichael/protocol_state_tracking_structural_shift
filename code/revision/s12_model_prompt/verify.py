"""CPU verification of S12 from preserved raw outputs, never from cached rates."""
from pathlib import Path
import argparse
from collections import Counter
import gzip
import hashlib
import json
import re
import statistics
import strict_score
from semantic_score import semantic_fields

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def need(condition, message):
    if not condition:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def indexed(rs):
    out = {r['trace_id']: r for r in rs}
    need(len(out) == len(rs), 'Duplicate trace ID')
    return out

def replay(messages):
    need([m['role'] for m in messages] == ['system', 'user'], 'Unexpected role or gold-bearing message')
    text = messages[1]['content']
    protocol, trace = text.split('\nTRACE:\n', 1)
    trans = {}
    for src, event, dst in re.findall(r'^\s+(\S+) \+ (\S+) -> (\S+)\s*$', protocol, re.M):
        need((src,event) not in trans, 'Nondeterministic presented transition')
        trans[src,event] = dst
    state = re.search(r'^initial_state: (\S+)$', trace, re.M).group(1)
    initial = state
    events = re.findall(r'^\s+\d+\. (\S+)\s*$', trace.split('\nTASK:')[0], re.M)
    records = []
    invalid = None
    for i,event in enumerate(events,1):
        if (state,event) not in trans:
            invalid = i
            break
        dst=trans[state,event]
        records.append({'step':i,'from':state,'to':dst})
        state=dst
    return {'is_valid':invalid is None,'state_changes':records,'first_invalid_step':invalid},initial,len(events)

def check_boundary(family, raw, archived):
    if family == 'gemma':
        b=archived['prediction_boundary']
        need(b['raw_text_sha256']==sha(raw['raw_prediction'].encode()), 'Gemma raw-text digest differs')
        need(b['generated_token_ids_sha256']==sha(stable(raw['generated_token_ids']).encode()), 'Gemma token digest differs')
        text=b['scoring_text']; marker=b['removed_eos_token_text']
        need(b['scoring_text_sha256']==sha(text.encode()), 'Gemma scoring-text digest differs')
        if marker is not None:
            need(raw['eos_token_id']==b['removed_eos_token_id']==raw['generated_token_ids'][-1], 'Gemma terminal token differs')
            need(raw['raw_prediction']==text+marker, 'Gemma boundary edits more than one terminal marker')
        else:
            need(text==raw['raw_prediction'], 'Gemma boundary unexpectedly changed text')
        return text
    text=raw['scoring_text']; b=raw['native_boundary']
    need(text==archived['scoring_text'], 'Qwen scoring text differs')
    need(b['status']=='answer_span' and not b.get('error'), 'Unexpected Qwen native-boundary failure')
    stop=b['terminal_stop']
    marker={248046:'<|im_end|>',248044:'<|endoftext|>'}.get(stop,'')
    need(raw['raw_prediction']==text+marker, 'Qwen boundary edits more than terminal marker')
    if stop is not None:
        need(raw['generated_token_ids'][-1]==stop and b['scoring_ids']==raw['generated_token_ids'][:-1], 'Qwen terminal-token record differs')
    else:
        need(b['scoring_ids']==raw['generated_token_ids'], 'Qwen scoring IDs differ')
    return text

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=ROOT/'data/revision/s12_model_prompt')
    ap.add_argument('--output',type=Path,default=ROOT/'.audit/revision/s12.json')
    args=ap.parse_args(); data=args.data_dir
    manifest=json.loads((data/'provenance.json').read_text(encoding='utf-8'))
    for item in manifest['data_files']:
        b=(data/item['file']).read_bytes()
        need(sha(b)==item['published_sha256'], 'File checksum differs: '+item['file'])
        if item['file'].endswith('.gz'):
            need(sha(gzip.decompress(b))==item['uncompressed_sha256'], 'Uncompressed digest differs')
    ginputs=indexed(rows(data/'inputs/gemma_explicit.jsonl.gz'))
    grefs=indexed(rows(data/'inputs/gemma_references.jsonl.gz'))
    allq=rows(data/'inputs/qwen4_inputs.jsonl.gz')
    allqr=rows(data/'inputs/qwen4_references.jsonl.gz')
    qi={p:indexed([x for x in allq if x['split']==split]) for p,split in [('original','n1_structural'),('explicit','n1_schema_explicit')]}
    qr={p:indexed([x for x in allqr if x['split']==split]) for p,split in [('original','n1_structural'),('explicit','n1_schema_explicit')]}
    need(len(ginputs)==len(grefs)==768 and all(set(x)==set(ginputs) for x in [*qi.values(),*qr.values()]), '768 shared inputs differ')
    need(len({x['protocol_id'] for x in ginputs.values()})==96, 'Protocol count differs')
    need(Counter(x['actual_length'] for x in ginputs.values())=={4:384,8:384}, 'Length strata differ')
    need(Counter(x['gold']['is_valid'] for x in grefs.values())=={True:384,False:384}, 'Class balance differs')
    instruction=(data/'inputs/schema_instruction.txt').read_text(encoding='utf-8').strip()
    refs={}
    for tid, inp in ginputs.items():
        need(inp['messages']==qi['explicit'][tid]['messages'], 'Explicit messages differ across families')
        original=[dict(x) for x in inp['messages']]
        need(original[1]['content'].endswith('\n\n'+instruction), 'Explicit instruction suffix differs')
        original[1]['content']=original[1]['content'][:-(len(instruction)+2)]
        need(original==qi['original'][tid]['messages'], 'Original prompt reconstruction differs')
        gold,initial,length=replay(original)
        need(gold==grefs[tid]['gold']==qr['original'][tid]['gold']==qr['explicit'][tid]['gold'], 'Replay disagrees with stored references')
        need(length==inp['actual_length'], 'Trace length differs')
        refs[tid]=(gold,initial)
    expected={
        'gemma/original':['0.00','70.83','69.66','74.48'],
        'gemma/explicit':['50.65','43.88','44.66','50.13'],
        'qwen4/original':['0.00','40.49','38.54','29.95'],
        'qwen4/explicit':['46.74','43.23','42.19','31.51']}
    result={};total=0
    for family in ['gemma','qwen4']:
        for prompt in ['original','explicit']:
            for idx,cond in enumerate(['unadapted','sft_seed101','sft_seed102','sft_seed103']):
                key=f'{family}/{prompt}/{cond}'
                raw=indexed(rows(data/(key+'.raw.jsonl.gz')))
                old=indexed(rows(data/(key+'.scored.jsonl.gz')))
                need(set(raw)==set(old)==set(refs), 'Condition coverage differs: '+key)
                counts=Counter()
                for tid,row in raw.items():
                    gold,initial=refs[tid]
                    text=check_boundary(family,row,old[tid])
                    s=strict_score.score_one(gold,text)
                    sem=semantic_fields({'label':gold,'protocol':{'initial_state':initial}},text,strict_score)
                    need(s==old[tid]['strict'] and sem==old[tid]['semantic'], 'Row scoring changed: '+key+'/'+tid)
                    for metric,value in {'StrictEM':s['complete_correct'],'SemV':sem['validity_correct'],'SemR':sem['records_correct'],'SemJ':sem['joint_correct'],'typed_schema':s['typed_schema_valid'],'json_syntax':s['json_syntax_valid'],
                        'correct_validity_wrong_records':sem['validity_correct'] and not sem['records_correct'] and not sem['records_unusable'],
                        'correct_validity_unusable_records':sem['validity_correct'] and sem['records_unusable'],
                        'correct_records_wrong_validity':sem['records_correct'] and sem['prediction_is_valid'] is not None and not sem['validity_correct']}.items():
                        counts[metric]+=int(value)
                rates={k:100*v/768 for k,v in counts.items()}
                need(f"{rates['StrictEM']:.2f}"==expected[f'{family}/{prompt}'][idx], 'S12 StrictEM table mismatch: '+key)
                result[key]={'n':768,'counts':dict(counts),'percent':rates};total+=768
    means={}
    for family in ['gemma','qwen4']:
        for prompt in ['original','explicit']:
            means[f'{family}/{prompt}']={m:statistics.mean(result[f'{family}/{prompt}/sft_seed{s}']['percent'][m] for s in [101,102,103]) for m in ['StrictEM','SemV','SemR','SemJ','typed_schema']}
    need([f"{means[k]['StrictEM']:.2f}" for k in ['gemma/original','gemma/explicit','qwen4/original','qwen4/explicit']]==['71.66','46.22','36.33','38.98'], 'SFT mean table mismatch')
    need([f"{means['qwen4/original'][m]:.2f}" for m in ['StrictEM','SemV','SemR','SemJ','typed_schema']]==['36.33','65.28','37.76','36.33','99.44'], 'Qwen component mean mismatch')
    need([f"{result['qwen4/original/unadapted']['percent'][m]:.2f}" for m in ['StrictEM','SemV','SemR','SemJ','typed_schema']]==['0.00','73.18','30.21','25.26','0.00'], 'Qwen base component mismatch')
    gemma_joint={m:sum(result[f'gemma/original/sft_seed{s}']['counts'][m] for s in [101,102,103]) for m in ['correct_validity_wrong_records','correct_records_wrong_validity']}
    need(gemma_joint=={'correct_validity_wrong_records':174,'correct_records_wrong_validity':165}, 'Gemma joint-error counts mismatch')
    report={'status':'PASS','section':'S12','raw_outputs_rescored':total,'shared_inputs':768,'protocols':96,'frozen_scorer_self_test':strict_score.self_test(),'conditions':result,'sft_equal_weight_means':means,'gemma_original_joint_errors_across_three_checkpoints':gemma_joint,
      'limitations':['CPU audit starts from archived raw text, token IDs and recorded answer-boundary metadata; model tokenizers were not reloaded.','This does not rerun fine-tuning or generation and does not supply missing per-run GPU receipts.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {total} raw outputs rescored; all 16 S12 conditions, component scores, and joint counts match. Report: {args.output}')

if __name__=='__main__':
    main()
