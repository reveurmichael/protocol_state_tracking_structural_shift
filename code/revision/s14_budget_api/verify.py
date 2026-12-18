#!/usr/bin/env python3
"""CPU re-scoring of the saved S14 outputs; never calls a model or an API."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys

sys.dont_write_bytecode = True
import scoring

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / 'data/revision/s14_budget_api'
FENCE = re.compile(r'\A[ \t\r\n]*```(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n```[ \t\r\n]*\Z', re.DOTALL)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def keyed(items):
    result = {r['trace_id']: r for r in items}
    require(len(result) == len(items), 'Duplicate trace IDs')
    return result


def unwrap_only(text):
    if not isinstance(text, str):
        return text
    match = FENCE.fullmatch(text)
    return match['body'] if match and '```' not in match['body'] else text


def replay(inp):
    """Replay only the protocol and trace blocks presented to the model."""
    text = next(m['content'] for m in inp['messages'] if m['role'] == 'user')
    protocol, rest = text.split('\nTRACE:\n', 1)
    trace = rest.split('\nTASK:', 1)[0]
    transitions = {}
    for source, event, target in re.findall(r'^  (\S+) \+ (\S+) -> (\S+)\s*$', protocol, re.M):
        require((source, event) not in transitions, 'Duplicate transition')
        transitions[source, event] = target
    state = re.search(r'^initial_state: (\S+)\s*$', trace, re.M).group(1)
    events = re.findall(r'^  (\d+)\. (\S+)\s*$', trace, re.M)
    require([int(n) for n, _ in events] == list(range(1, len(events)+1)), 'Event order differs')
    changes = []
    for step, event in events:
        target = transitions.get((state, event))
        if target is None:
            return {'is_valid': False, 'state_changes': changes, 'first_invalid_step': int(step)}
        changes.append({'step': int(step), 'from': state, 'to': target})
        state = target
    return {'is_valid': True, 'state_changes': changes, 'first_invalid_step': None}


def cohort(folder, expected_n, expected_protocols):
    inputs, refs = keyed(rows(folder/'inputs.jsonl')), keyed(rows(folder/'references.jsonl'))
    require(len(inputs) == len(refs) == expected_n and inputs.keys() == refs.keys(), 'Input/reference coverage differs')
    require(len({x['protocol_id'] for x in inputs.values()}) == expected_protocols, 'Protocol count differs')
    require(Counter(x['actual_length'] for x in inputs.values()) == {4: expected_n//2, 8: expected_n//2}, 'Length balance differs')
    require(Counter(x['gold']['is_valid'] for x in refs.values()) == {True: expected_n//2, False: expected_n//2}, 'Class balance differs')
    pairs = defaultdict(list)
    for tid, inp in inputs.items():
        ref = refs[tid]
        for key in ('protocol_id', 'pair_id', 'actual_length'):
            require(inp[key] == ref[key], 'Input/reference metadata differs')
        require(replay(inp) == ref['gold'], 'Reference replay differs: '+tid)
        pairs[ref['pair_id']].append(ref['gold']['is_valid'])
    require(all(sorted(pair) == [False, True] for pair in pairs.values()), 'Valid/invalid pairing differs')
    return inputs, refs


def native_text(row, config):
    """Validate recorded token boundaries and their exact raw-text suffix.

    This uses the archived decoded text. It does not independently re-decode
    every token; --tokenizer-json can additionally perform that check.
    """
    ids = row['generated_token_ids']
    require(row['status'] == 'generated', 'Unexpected Gemma generation failure')
    require(len(ids) <= row['generated_cap'], 'Token cap exceeded')
    body = list(ids)
    eos = body.pop() if body and body[-1] in config['eos_ids'] else None
    boundary = row['native_boundary']
    require(eos == boundary['terminal_eos_id'], 'Terminal EOS differs')
    raw = row['raw_prediction']
    specials = {int(k): v for k, v in config['special_tokens'].items()}
    if eos is not None:
        require(raw.endswith(specials[eos]), 'Raw output EOS differs')
        raw = raw[:-len(specials[eos])]
    if boundary['status'] != 'final_span':
        # No JSON searching or rescue of incomplete native channels.
        require(boundary['scoring_text'] is None and boundary['final_token_ids'] == [], 'Unscorable boundary has final text')
        if boundary['error'] == 'missing_or_multiple_channel_boundary':
            require(body and body[0] == config['markers']['<|channel>'] and
                    (body.count(config['markers']['<|channel>']) != 1 or body.count(config['markers']['<channel|>']) != 1), 'Missing-boundary diagnosis differs')
        return None
    require(eos != config['markers']['<|tool_response>'] and not any(i in config['eos_ids'] for i in body), 'Unexpected EOS inside continuation')
    open_id, close_id = config['markers']['<|channel>'], config['markers']['<channel|>']
    if body and body[0] == open_id:
        require(body.count(open_id) == body.count(close_id) == 1, 'Ambiguous native channel')
        end = body.index(close_id)
        require(not any(i in specials for i in body[1:end]), 'Control token in thought span')
        require(raw.startswith('<|channel>thought\n') and raw.count('<channel|>') == 1, 'Native channel text differs')
        final = body[end+1:]
        text = raw.split('<channel|>', 1)[1]
        require(end+1 == boundary['reasoning_prefix_tokens_including_framing'], 'Native prefix token count differs')
    else:
        final, text = body, raw
    require(not any(i in specials for i in final), 'Control token in final')
    require(final == boundary['final_token_ids'] and text == boundary['scoring_text'] and text.strip(), 'Frozen final span differs from raw serialization')
    return text


def optional_decode(row, config, tok):
    import native_parser
    fresh = native_parser.parse_native(row['generated_token_ids'], 'on', tok, config['markers'], config['eos_ids'], cap=row['generated_cap'])
    require(fresh['raw_prediction'] == row['raw_prediction'], 'Tokenizer decode differs from raw output')
    for key, value in row['native_boundary'].items():
        require(fresh[key] == value, 'Tokenizer-level boundary differs: '+key)


def score(ref, text, archived=None):
    strict = scoring.score_one(ref['gold'], text)
    semantic = scoring.semantic_fields({'protocol': {'initial_state': ref['initial_state']}, 'label': ref['gold']}, text, scoring)
    if archived:
        require(all(strict[k] == v for k, v in archived.items()), 'Re-scoring differs from archived flags: '+ref['trace_id'])
    return {'strict': strict, 'semantic': semantic,
            'fence_diagnostic': scoring.score_one(ref['gold'], unwrap_only(text))['complete_correct']}


def summarize(scored):
    return {'denominator': len(scored),
            'StrictEM': sum(x['strict']['complete_correct'] for x in scored),
            'SemV': sum(x['semantic']['validity_correct'] for x in scored),
            'SemR': sum(x['semantic']['records_correct'] for x in scored),
            'SemJ': sum(x['semantic']['joint_correct'] for x in scored),
            'json_syntax': sum(x['strict']['json_syntax_valid'] for x in scored),
            'typed_schema': sum(x['strict']['typed_schema_valid'] for x in scored),
            'fence_diagnostic': sum(x['fence_diagnostic'] for x in scored)}


def bootstrap(gemma, groups, config):
    import numpy as np
    strata = defaultdict(list)
    for i, group in enumerate(groups):
        strata[group['stratum']].append(i)
    counts = np.zeros((config['draws'], len(groups)), dtype=np.int16)
    rng = random.Random(config['seed'])
    for b in range(config['draws']):
        for stratum in sorted(strata):
            indices = strata[stratum]
            for _ in indices:
                counts[b, indices[rng.randrange(len(indices))]] += 1
    correct = {}
    for cap in (1024, 2048):
        correct[cap] = np.array([sum(gemma[cap][tid]['strict']['complete_correct'] for tid in group['trace_ids']) for group in groups], dtype=float)
    diffs = 100 * (counts @ (correct[2048] - correct[1024])) / 384
    return {'delta_pp':100*float((correct[2048]-correct[1024]).sum())/384,
            'interval_95_pp':np.quantile(diffs,[0.025,0.975],method='linear').tolist(),
            **config}


def verify(data, tokenizer_json=None):
    data = Path(data).resolve()
    manifest = read(data/'provenance.json')
    data_prefix = 'data/revision/s14_budget_api/'
    for relative, item in manifest['published_files'].items():
        if relative.startswith(data_prefix):
            path = (data / relative[len(data_prefix):]).resolve()
            require(path.is_relative_to(data), 'Unsafe data manifest path: '+relative)
        else:
            require(relative.startswith('code/revision/s14_budget_api/'), 'Unexpected manifest scope: '+relative)
            path = (ROOT / relative).resolve()
            require(path.is_relative_to(ROOT), 'Unsafe code manifest path: '+relative)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'Published-file hash differs: '+relative)
    report = {'scope':'CPU replay and scoring of saved outputs; no new generation or API calls.',
              'scorer_regression_tests':scoring.self_test(), 'tokenizer_redecode':tokenizer_json is not None}
    folder=data/'gemma_budget'; inputs, refs=cohort(folder,384,48);config=read(folder/'config.json')
    tok=None
    if tokenizer_json:
        from tokenizers import Tokenizer
        expected=manifest['source_archives']['R2B_results_with_format_diagnostic.tar.gz']['members']['models/gemma-4-31B-it-842da379/tokenizer.json']
        require(hashlib.sha256(Path(tokenizer_json).read_bytes()).hexdigest()==expected,'Tokenizer identity differs from archived file')
        backend=Tokenizer.from_file(str(tokenizer_json))
        class TokenizerAdapter:
            all_special_ids=[int(k) for k in config['special_tokens']]
            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return backend.decode(ids,skip_special_tokens=skip_special_tokens)
        tok=TokenizerAdapter()
    gemma={};raws={};gsummary={}
    for cap in (1024,2048):
        raw=keyed(rows(folder/f'outputs_on{cap}.jsonl'));require(raw.keys()==inputs.keys(), 'Gemma output coverage differs')
        scored={}
        for tid,r in raw.items():
            text=native_text(r,config)
            if tok is not None:optional_decode(r,config,tok)
            scored[tid]=score(refs[tid],text,r['archived_scores'])
        gemma[cap]=scored;raws[cap]=raw
        gsummary[str(cap)]={'all':summarize(list(scored.values())),
            **{f'length{length}':summarize([scored[t] for t in inputs if inputs[t]['actual_length']==length]) for length in (4,8)},
            'mean_generated_tokens':statistics.mean(len(r['generated_token_ids']) for r in raw.values()),
            'mean_latency_seconds':statistics.mean(r['latency_seconds'] for r in raw.values())}
    for tid in inputs:
        left,right=raws[1024][tid],raws[2048][tid]
        require(left['input_ids_sha256']==right['input_ids_sha256'],'Input token hash changed across budgets')
        a,b=left['generated_token_ids'],right['generated_token_ids']
        require(a==b[:len(a)],'Generated prefix differs: '+tid)
    require([gsummary['1024'][k]['StrictEM'] for k in ['all','length4','length8']]==[217,174,43],'S14 1024 table differs')
    require([gsummary['2048'][k]['StrictEM'] for k in ['all','length4','length8']]==[355,191,164],'S14 2048 table differs')
    require([gsummary['2048'][k]['fence_diagnostic'] for k in ['all','length4','length8']]==[381,192,189],'S14 Gemma fence diagnostic differs')
    repairs=sum(not gemma[1024][t]['strict']['complete_correct'] and gemma[2048][t]['strict']['complete_correct'] for t in inputs)
    regressions=sum(gemma[1024][t]['strict']['complete_correct'] and not gemma[2048][t]['strict']['complete_correct'] for t in inputs)
    require((repairs,regressions)==(138,0),'Gemma paired transition counts differ')
    boot=bootstrap(gemma,read(folder/'protocol_groups.json'),config['bootstrap'])
    require([round(x,5) for x in boot['interval_95_pp']]==[32.8125,39.0625],'Gemma bootstrap interval differs')
    report['gemma_budget']={'conditions':gsummary,'repairs':repairs,'regressions':regressions,'prefix_matches':384,'paired_bootstrap':boot}

    binputs,brefs=cohort(data/'bailian48',48,24);braw=rows(data/'bailian48/outputs.jsonl')
    cfg=read(data/'bailian48/config.json');bsummary={}
    require(len(braw)==144,'API requests must retain all 144 outcomes')
    for model in [m['id'] for m in cfg['models']]:
        selected=keyed([r for r in braw if r['model']==model]);require(selected.keys()==binputs.keys(),'API selected request coverage differs')
        scored=[score(brefs[t],r['final_text'],r['archived_scores']) for t,r in selected.items()]
        bsummary[model]=summarize(scored)|{'returned':sum(r['status']=='received' for r in selected.values())}
    require((bsummary['siliconflow/deepseek-v3.2']['returned'],bsummary['siliconflow/deepseek-v3.2']['StrictEM'],bsummary['siliconflow/deepseek-v3.2']['SemV'],bsummary['siliconflow/deepseek-v3.2']['fence_diagnostic'])==(47,3,6,10),'Bailian DeepSeek table differs')
    for model in ['ZHIPU/GLM-5.4','MiniMax/MiniMax-M4']:
        require(all(bsummary[model][k]==48 for k in ['StrictEM','SemV','SemR','SemJ','fence_diagnostic','returned']),'Bailian complete-score table differs')
    report['bailian48']=bsummary

    oinputs,orefs=cohort(data/'official96',96,12);oraw=keyed(rows(data/'official96/outputs_deepseek.jsonl'))
    require(oraw.keys()==oinputs.keys(),'Official API coverage differs')
    official=[score(orefs[t],r['final_text'],r['archived_scores']) for t,r in oraw.items()]
    require(set(oinputs)<=set(inputs),'Official cohort outside Gemma budget inputs')
    for t in oinputs:require(oinputs[t]['messages']==inputs[t]['messages'] and orefs[t]['gold']==refs[t]['gold'],'Official/Gemma matched input differs')
    osummary=summarize(official);baseline=summarize([gemma[2048][t] for t in oinputs])
    require(osummary['StrictEM']==osummary['fence_diagnostic']==96,'Official API table differs')
    require((baseline['StrictEM'],baseline['fence_diagnostic'])==(88,96),'Official cohort Gemma table differs')
    overlap=sorted(set(oinputs)&set(binputs));require(len(overlap)==10,'API cohort overlap differs')
    report['official96']={'deepseek':osummary,'gemma_on2048':baseline,'overlap_with_bailian48':overlap}
    report['status']='PASS'
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--output',type=Path,default=ROOT/'.audit/s14/report.json')
    parser.add_argument('--tokenizer-json',type=Path,help='Optional exact archived tokenizer.json; requires tokenizers. Hash checked, no automatic download.')
    args=parser.parse_args()
    report=verify(args.data_dir,args.tokenizer_json)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'gemma_strict':[report['gemma_budget']['conditions'][str(c)]['all']['StrictEM'] for c in (1024,2048)],'api48_strict':{k:v['StrictEM'] for k,v in report['bailian48'].items()},'official96_strict':report['official96']['deepseek']['StrictEM'],'report':str(args.output)},indent=2))


if __name__=='__main__':
    main()
