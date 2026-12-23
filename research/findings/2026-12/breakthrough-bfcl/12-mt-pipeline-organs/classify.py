import json, ast, sys, os, re
from collections import Counter, defaultdict
sys.path.insert(0,'tool_system')

def parse(call):
    s=str(call).strip()
    m=re.match(r'^([A-Za-z_][\w\.]*)\s*\((.*)\)$', s, re.S)
    if not m: return (s, ())
    name, body = m.group(1), m.group(2)
    try:
        node=ast.parse('f('+body+')', mode='eval').body
        args=[]
        for kw in node.keywords:
            args.append((kw.arg, ast.dump(kw.value)))
        for a in node.args:
            args.append(('#', ast.dump(a)))
        return (name, tuple(sorted(args)))
    except Exception:
        return (name, (('raw', body),))

def main(path):
    d=json.load(open(path)); rows=d.get('rows') or {}
    kinds=Counter(); err_by_kind=Counter(); first=Counter(); n=0
    exact_but_invalid=0
    for cat,eps in rows.items():
        for ep in eps:
            n+=1
            if ep.get('valid'): continue
            marks=ep.get('turn_marks') or []
            ff=None
            for i,m in enumerate(marks):
                got=[parse(x) for st in (m.get('steps') or []) for x in st]
                want=[parse(x) for x in (m.get('want') or [])]
                if got!=want:
                    ff=(i,got,want); break
            if ff is None:
                exact_but_invalid+=1; kinds['checker_only']+=1; continue
            i,got,want=ff; first[i]+=1
            gc,wc=Counter(x[0] for x in got),Counter(x[0] for x in want)
            if not got: k='empty'
            elif not set(gc)&set(wc): k='disjoint'
            elif gc-wc and wc-gc: k='mixed'
            elif wc-gc: k='missing'
            elif gc-wc: k='extra'
            else: k='same_names_args'
            kinds[k]+=1
            err_by_kind[(k,ep.get('error_type'))]+=1
    print('episodes',n,'exact_but_invalid',exact_but_invalid)
    print('kinds',dict(kinds))
    print('first turn',dict(sorted(first.items())))
    for k,v in err_by_kind.most_common(20): print('  ',k,v)
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else '/data/agent-work/tmp/wt-mt-run/baseline.json')
