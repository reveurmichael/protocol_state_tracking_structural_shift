"""Original native token-span parser; caller supplies the archived tokenizer.
No model weights are needed.
"""
def need(ok, message):
    if not ok: raise ValueError(message)

def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

BOUNDARY_POLICY = {"version": "R2_NATIVE_THOUGHT_FINAL_V1"}

def parse_native(ids, mode, tok, marker_ids, eos_ids, cap=1024):
    """Token-span parser only; does not read gold or parse/repair JSON."""
    need(mode in ('off', 'on'), 'Unknown thinking mode')
    need(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), 'Invalid generated token IDs')
    need(len(ids) <= cap, 'Generation exceeded frozen cap')
    raw = decode(tok, ids)
    body = list(ids)
    end_id = body.pop() if body and body[-1] in eos_ids else None
    result = {'version': BOUNDARY_POLICY['version'], 'mode': mode, 'raw_prediction': raw,
              'generated_tokens': len(ids), 'terminal_eos_id': end_id, 'token_limit_hit': len(ids) == cap,
              'status': 'unscorable', 'error': None, 'thought_channel_present': False,
              'reasoning_prefix_tokens_including_framing': 0, 'final_token_ids': [], 'scoring_text': None}
    def bad(reason):
        result['error'] = reason
        return result
    if end_id == marker_ids['<|tool_response>']:
        return bad('tool_response_termination')
    if any(i in eos_ids for i in body):
        return bad('internal_eos')
    open_id, close_id = marker_ids['<|channel>'], marker_ids['<channel|>']
    specials = set(tok.all_special_ids) | set(marker_ids.values())
    if mode == 'on' and body and body[0] == open_id:
        result['thought_channel_present'] = True
        if body.count(open_id) != 1 or body.count(close_id) != 1:
            return bad('missing_or_multiple_channel_boundary')
        end = body.index(close_id)
        if end == 0 or not decode(tok, body[1:end]).startswith('thought\n'):
            return bad('unknown_or_malformed_channel_header')
        if any(i in specials for i in body[1:end]):
            return bad('unexpected_control_inside_thought')
        final = body[end + 1:]
        result['reasoning_prefix_tokens_including_framing'] = end + 1
    else:
        final = body
    if any(i in specials for i in final):
        return bad('unexpected_control_in_final')
    text = decode(tok, final)
    if not text.strip():
        return bad('empty_final')
    result.update(status='final_span', final_token_ids=final, scoring_text=text)
    return result
