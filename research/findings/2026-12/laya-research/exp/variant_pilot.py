import json, statistics, time, laya
reg={t['name']:t for t in json.load(open('/home/eclipse/Documents/GitHub/rebar-mcp/tools_registry.json'))['tools']}
items=json.load(open('/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json'))['items'][:20]
six=['shopping','expenses','meetings','meds','books','facts']
agent=laya.load('convaiinnovations/laya', device='cpu')

def short(n): return "%s: %s" % (n, reg[n].get('description',''))
def run_choice(names, none, items):
    crit={n:short(n) for n in names}
    if none: crit['none']='none: no tool applies'
    q={'tool':{'type':'choice','instructions':'Which tool should handle this request?','criteria':crit}}
    out=agent.predict_batch([i['text'] for i in items], q, batch_size=8)
    ans=[o['answers']['tool']['choice'] for o in out]
    return sum(a==i['gold']['tool'] for a,i in zip(ans,items))/len(items), ans

def run_noul(names, items):
    qs={n:{'type':'noul','instructions':'Does this request call for the %s tool?'%n,
           'criteria':{'true':'yes, it calls for %s'%n,'false':'no, it does not'}} for n in names}
    out=agent.predict_batch([i['text'] for i in items], qs, batch_size=8)
    ans=[]
    for o in out:
        p={n:o['answers'][n]['noul'] for n in names}
        ans.append(max(p,key=p.get))
    return sum(a==i['gold']['tool'] for a,i in zip(ans,items))/len(items), ans

for label, fn in [
  ('choice6_short', lambda: run_choice(six, False, items)),
  ('choice7_short', lambda: run_choice(six, True, items)),
  ('noul6', lambda: run_noul(six, items)),
  ('noul6+none', lambda: run_noul(six+['none'], items)),
]:
    t=time.time(); acc, ans = fn(); print(label, round(acc,3), 'wall', round(time.time()-t,1), ans[:8])
