"""The chat page served at /ui, as data.

Split out of rebar_api so the server file stays the server; the page is
static HTML/JS that renders message.ui affordances as buttons.
"""


UI_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>REBAR</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:24px auto;padding:0 12px}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;background:#1c1c1c;border-radius:10px;padding:10px 14px;margin:10px 0}
.msg.user{background:#243447;margin-left:60px}
.msg.assistant{margin-right:60px}
.uirow{margin-top:10px;display:flex;gap:10px;flex-wrap:wrap}
button,a.dl{background:#2e6da4;color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer;text-decoration:none;font-size:15px;font-weight:600;min-height:44px;display:inline-flex;align-items:center}
button:hover,a.dl:hover{background:#3a84c2}
button:active,a.dl:active{transform:translateY(1px)}
button:focus-visible,a.dl:focus-visible{outline:3px solid #9cf;outline-offset:2px}
button:disabled{opacity:.55;cursor:wait;transform:none}
a.dl{background:#2c7a3f}
a.dl:hover{background:#379a4f}
input#key{width:180px;max-width:100%;box-sizing:border-box}
#bar{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
#text{flex:1;min-width:0;padding:10px;border-radius:8px;border:1px solid #444;background:#1c1c1c;color:#eee}
.cite{color:#9ab;font-size:12px;margin-top:6px}
@media (max-width:600px){body{margin:12px auto}.msg.user{margin-left:0}.msg.assistant{margin-right:0}}
</style></head><body>
<h2>REBAR</h2>
<div><label>API key <input id="key" type="password"></label></div>
<div id="log" role="log" aria-live="polite" aria-relevant="additions"></div>
<div id="bar"><input id="text" placeholder="Ask, or: connect database /path/to/file.db"
 autofocus><button id="send">Send</button></div>
<script>
const log=document.getElementById('log'), txt=document.getElementById('text');
const hist=[];
function bubble(role,content,ui){
  const d=document.createElement('div'); d.className='msg '+role;
  let shown=content||'';
  try{ const j=JSON.parse(shown);
    if(j&&typeof j==='object'&&(j.answer||j.reply)) shown=j.answer||j.reply;
  }catch(e){}
  d.textContent=shown;
  if(ui&&ui.length){
    const row=document.createElement('div'); row.className='uirow';
    for(const u of ui){
      if(u.kind==='button'){
        const b=document.createElement('button'); b.textContent=u.label;
        b.onclick=()=>send(u.send);
        row.appendChild(b);
      }else if(u.kind==='download'){
        const b=document.createElement('button'); b.className='dl';
        b.textContent='\\u2b07 '+u.label;
        b.onclick=async()=>{
          const key=document.getElementById('key').value;
          const fn=String(u.path||'').split('/').pop()||u.label;
          try{
            const r=await fetch('/ui/download?file='+encodeURIComponent(fn),
              {headers:key?{'Authorization':'Bearer '+key}:{}});
            if(!r.ok) throw new Error('HTTP '+r.status);
            const blob=await r.blob(); const a=document.createElement('a');
            a.href=URL.createObjectURL(blob); a.download=fn;
            document.body.appendChild(a); a.click(); a.remove();
            setTimeout(()=>URL.revokeObjectURL(a.href),1000);
          }catch(e){ bubble('assistant','Download failed: '+e.message); }};
        row.appendChild(b);
      }else if(u.kind==='cite'||u.kind==='hint'){
        const s=document.createElement('span'); s.className='cite';
        s.textContent=u.label; row.appendChild(s);
      }
    }
    d.appendChild(row);
  }
  log.appendChild(d); d.scrollIntoView();
}
async function ask(){
  const key=document.getElementById('key').value;
  const r=await fetch('/v1/chat/completions',{method:'POST',
    headers:{'Content-Type':'application/json',
      ...(key?{'Authorization':'Bearer '+key}:{})},
    body:JSON.stringify({model:'rebar',stream:false,
      messages:hist})});
  if(!r.ok) throw new Error('HTTP '+r.status);
  const j=await r.json();
  const m=j.choices[0].message;
  hist.push({role:'assistant',content:m.content||''});
  bubble('assistant',m.content,m.ui);
}
async function send(text){
  if(!text) return;
  const btn=document.getElementById('send');
  btn.disabled=true; btn.textContent='Working\\u2026';
  hist.push({role:'user',content:text});
  bubble('user',text);
  try{ await ask(); }catch(e){ bubble('assistant','Error: '+e.message); }
  btn.disabled=false; btn.textContent='Send';
}
document.getElementById('send').onclick=()=>{const t=txt.value.trim();txt.value='';send(t);};
txt.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.isComposing){document.getElementById('send').click();}});
</script></body></html>"""

ALIASES_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rebar — aliases</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;
 margin:2rem auto;max-width:44rem;padding:0 1rem;overflow-wrap:anywhere}
h1{font-size:1.3rem} h2{font-size:1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #333;padding:.45rem .6rem;text-align:left}
button{background:#2456a6;color:#fff;border:0;border-radius:.3rem;
 padding:.25rem .6rem;cursor:pointer}
button.del{background:#7a2d2d}
input{background:#222;color:#eee;border:1px solid #444;border-radius:.3rem;
 padding:.35rem .5rem}
input#key{width:180px;max-width:100%;box-sizing:border-box}
.err{color:#f88}.ok{color:#8d8}
@media (max-width:600px){body{margin:1rem auto}td,th{padding:.35rem .3rem}}
</style></head><body>
<h1>Aliases &amp; relationships</h1>
<p>Names the resolver already knows. Facts are taught records
(<code>Solar is Solaris LTD</code>); learned aliases come from
“X means Y” teaching. Deleting removes that record.</p>
<p><label>API key <input id="key" type="password" autocomplete="off"></label></p>
<form id="create">
 <input name="from" placeholder="from (e.g. Solar)" required>
 <input name="to" placeholder="to (e.g. Solaris LTD)" required>
 <button type="submit">Save permanently</button>
</form>
<p id="msg" role="status" aria-live="polite"></p>
<h2>Facts</h2><table id="facts"></table>
<h2>Learned aliases</h2><table id="learned"></table>
<script>
const msg=t=>{const m=document.getElementById('msg');m.textContent=t;
 m.className=t.startsWith('Error')?'err':'ok';};
const keyOf=()=>document.getElementById('key').value;
const authHeaders=()=>{const key=keyOf();return key?{'Authorization':'Bearer '+key}:{};};
async function post(path,body){
  const r=await fetch(path,{method:'POST',
    headers:{'Content-Type':'application/json',...authHeaders()},
    body:JSON.stringify(body)});
  if(!r.ok) throw new Error('HTTP '+r.status);
  return r.json();}
async function load(){
  const r=await fetch('/v1/rebar/aliases',{headers:authHeaders()});
  if(!r.ok) throw new Error('HTTP '+r.status);
  const d=await r.json();
  const rows=(el,items,kind)=>{
    el.innerHTML='<tr><th>from</th><th>to</th><th></th></tr>'+items.map(a=>
      '<tr><td></td><td></td><td><button class="del">delete</button></td></tr>'
    ).join('');
    [...el.querySelectorAll('tr')].slice(1).forEach((tr,i)=>{
      tr.children[0].textContent=items[i].from;
      tr.children[1].textContent=items[i].to??'';
      tr.querySelector('button').onclick=async()=>{
        if(!confirm('Delete '+items[i].from+'?')) return;
        try{
          await post('/v1/rebar/aliases/delete',
                     {from:items[i].from,kind});
          msg('Deleted '+items[i].from); await load();
        }catch(err){ msg('Error: '+err.message); }};});};
  rows(document.getElementById('facts'), d.facts||[], 'fact');
  rows(document.getElementById('learned'), d.learned||[], 'learned');
}
document.getElementById('create').onsubmit=async e=>{
  e.preventDefault(); const f=new FormData(e.target);
  try{ await post('/v1/rebar/aliases',
    {from:f.get('from').trim(), to:f.get('to').trim()});
    msg('Saved permanently'); e.target.reset(); load();
  }catch(err){ msg('Error: '+err.message); }};
load().catch(e=>msg('Error: '+e.message));
</script></body></html>"""
