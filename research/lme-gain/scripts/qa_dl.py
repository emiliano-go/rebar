import sys, torch
sys.path.insert(0,'/data/agent-work/tmp/lme-gain-py')
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
name="deepset/roberta-base-squad2"
tok=AutoTokenizer.from_pretrained(name); mdl=AutoModelForQuestionAnswering.from_pretrained(name)
q="What is my cat's name?"; c="My cat's name is Luna and she is grey."
enc=tok(q,c,return_tensors='pt',truncation=True,max_length=384)
with torch.no_grad(): out=mdl(**enc)
s,e=out.start_logits[0],out.end_logits[0]
best=(float('-inf'),0,0)
null=float(s[0]+e[0])
for i in range(len(s)):
    for j in range(i,min(i+12,len(e))):
        v=float(s[i]+e[j])
        if v>best[0]: best=(v,i,j)
print('best',best,'null',null)
if best[0]>null:
    print('answer:', tok.decode(enc['input_ids'][0][best[1]:best[2]+1]))
else: print('abstain')
