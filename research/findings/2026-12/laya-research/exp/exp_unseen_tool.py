#!/usr/bin/env python3
"""Can Laya route a tool it was never given keywords for? Rebar's unseen-tool case.

Options: 6 existing plausible tools + `cellar` (a tool that exists only as a
registry description), and the same with all 33 registry tools + cellar.
State: the four cellar sentences from tool_system/unseen_tool_bench.py.
Metric: how often cellar is top-1, with and without the cellar option.

Run with the repo's venv:
  cd /data/agent-work/wt-laya-research && \
  HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 venv/bin/python exp/exp_unseen_tool.py
"""
import json, laya
reg = {t['name']: t for t in json.load(open('/home/eclipse/Documents/GitHub/rebar-mcp/tools_registry.json'))['tools']}
cellar = {'name': 'cellar',
          'description': 'Bottles of wine kept in a cellar: wine inventory, vintages, which wine is stored.',
          'keywords': ['cellar', 'wine', 'bottle', 'vintage'], 'fields': {'title': 'keyword', 'vintage': 'date'}}
texts = ["What is in my cellar?",
         "Add a rioja to the cellar with a vintage on 09/12/26",
         "Is there a barolo in my cellar?",
         "Remove the chianti from my cellar"]
agent = laya.load('convaiinnovations/laya', device='cpu')


def opts(names, with_cellar):
    c = {n: "%s: %s" % (n, reg[n].get('description', '')) for n in names}
    if with_cellar:
        c['cellar'] = "%s: %s" % (cellar['name'], cellar['description'])
    return {'tool': {'type': 'choice',
                     'instructions': 'Which tool should handle this request?', 'criteria': c}}


six = ['shopping', 'expenses', 'books', 'inventory', 'notes', 'tasks']
out = {}
for label, names, wc, ml, hml in [('6+cellar', six, True, 512, 192), ('6', six, False, 512, 192),
                                 ('33+cellar', list(reg), True, 1024, 512), ('33', list(reg), False, 1024, 512)]:
    q = opts(names, wc)
    rows = []
    for t in texts:
        a = agent.predict(t, q, max_len=ml, head_max_len=hml)['answers']['tool']
        rows.append({'text': t, 'choice': a['choice'], 'p_cellar': a['probabilities'].get('cellar')})
    out[label] = {'cellar_top1': sum(r['choice'] == 'cellar' for r in rows), 'n': len(rows), 'rows': rows}
    print(label, out[label]['cellar_top1'], '/', len(rows),
          [(r['choice'], r['p_cellar']) for r in rows], flush=True)
json.dump(out, open('unseen_tool_results.json', 'w'), indent=1)
