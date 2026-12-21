import json, time, laya
from laya.shortlist import predict_tournament
reg={t['name']:t for t in json.load(open('/home/eclipse/Documents/GitHub/rebar-mcp/tools_registry.json'))['tools']}
items=json.load(open('/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json'))['items']
agent=laya.load('convaiinnovations/laya', device='cpu')
crit={n:"%s: %s"%(n,reg[n].get('description','')) for n in reg}
q={'tool':{'type':'choice','instructions':'Which tool should handle this request?','criteria':crit}}
res={}
for name,fn in [('C33_plain',lambda i: agent.predict(i['text'],q,max_len=1024,head_max_len=512)['answers']['tool']),
                ('C33_tournament',lambda i: predict_tournament(agent,i['text'],q,group_size=16,max_len=1024,head_max_len=512)['answers']['tool'])]:
    t=time.time(); rows=[]
    for n,i in enumerate(items):
        a=fn(i); rows.append({'id':i['id'],'kind':i['kind'],'gold':i['gold'].get('tool') if i['kind']=='recall' else None,'choice':a['choice']})
        if (n+1)%40==0: print(name,n+1,round(time.time()-t,1),flush=True)
    rec=[r for r in rows if r['kind']=='recall']; pre=[r for r in rows if r['kind']!='recall']
    m={'recall_top1':round(sum(r['choice']==r['gold'] for r in rec)/len(rec),4),
       'precision_none':round(sum(r['choice']=='none' for r in pre)/len(pre),4),
       'wall_s':round(time.time()-t,1),'s_per_item':round((time.time()-t)/len(items),3)}
    print(name,m,flush=True); res[name]={'metrics':m,'rows':rows}
json.dump(res,open('c33_tournament_results.json','w'),indent=1)
