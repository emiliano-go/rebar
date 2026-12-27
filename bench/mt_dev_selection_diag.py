#!/usr/bin/env python3
"""Per-turn production traces on dev split for method-selection diagnosis."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'tool_system')); sys.path.insert(0, ROOT)
from mt_oracle_ablations import (load_entries, dev_rows, MultiTurnAgent, Env,
    _multi_turn_functions, user_text, norm_call, multi_turn_checker, DATA)
from mt_oracle_ablations import method_names

e, p = load_entries(); rows = dev_rows(e, p)
episodes = []
for cat, entry, poss in rows:
    funcs, holdout = _multi_turn_functions(entry, DATA)
    agent = MultiTurnAgent(entry, cat, funcs, holdout)
    gt_env = Env(entry, cat, model_name='mt_selgt_%s' % entry['id'].replace('-', '_'))
    decoded = []
    turns = []
    for ti in range(len(entry['question'])):
        if ti in holdout:
            agent.add_functions(holdout[ti]); query = ''
        else:
            query = user_text({'question': [entry['question'][ti]]})
        steps = agent.turn(query, injected=ti in holdout)
        decoded.append(steps)
        gold = poss[ti] if ti < len(poss) else []
        got = [c for step in steps for c in step]
        exact_calls = ([norm_call(x) for x in got] == [norm_call(x) for x in gold])
        for c in gold:
            try: gt_env.execute([c])
            except Exception: pass
        exact_state = (agent._state_digest(agent.env.instances) ==
                       agent._state_digest(gt_env.instances))
        turns.append({
            'turn': ti, 'query': query, 'gold': gold,
            'gold_methods': method_names(gold), 'steps': steps,
            'trace': agent.trace,
            'pending': [str(x) for x in agent.pending],
            'exact_calls': exact_calls, 'exact_state': exact_state,
        })
    try:
        chk = multi_turn_checker(decoded, poss, entry, cat,
                                 'mt_selcheck_%s' % entry['id'].replace('-', '_'))
        valid = bool(chk.get('valid')); err = '' if valid else (chk.get('error_type') or 'invalid')
    except Exception as exc:
        valid = False; err = 'adapter_error:%s' % type(exc).__name__
    episodes.append({'id': entry['id'], 'category': cat, 'valid': valid,
                     'error': err, 'turns': turns})
out = {'episodes': episodes}
path = '/data/agent-work/tmp/mt_dev_selection_turns.json'
with open(path, 'w') as f: json.dump(out, f, indent=2, default=str)
print('WROTE', path, 'valid', sum(1 for x in episodes if x['valid']))
