import json, sys
sys.path.insert(0,'/data/agent-work/wt-lme-gain/tool_system')
sys.path.insert(0,'/data/agent-work/wt-lme-gain')
import lme_judge as J
backend = J.make_backend('local')
harness = J.JudgeHarness(backend)
for name in sys.argv[1:]:
    d = json.load(open(name))
    rows = d['rows']
    judged, summary = J.judge_rows(rows, harness)
    print('==', name)
    J.print_judge_summary(summary, d['summary'])
    out = name.replace('.json', '-judged.json')
    json.dump({'summary': d['summary'], 'judge': summary, 'rows': judged}, open(out, 'w'), indent=1)
    print('wrote', out)
