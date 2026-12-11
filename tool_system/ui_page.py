"""The chat page served at /ui, as data.

Split out of rebar_api so the server file stays the server; the page is
static HTML/JS that renders message.ui affordances as buttons.
"""


UI_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>REBAR</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:24px auto;padding:0 12px}
.msg{white-space:pre-wrap;background:#1c1c1c;border-radius:10px;padding:10px 14px;margin:10px 0}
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
input#key{width:180px}
#bar{display:flex;gap:8px;margin-top:12px}
#text{flex:1;padding:10px;border-radius:8px;border:1px solid #444;background:#1c1c1c;color:#eee}
.cite{color:#9ab;font-size:12px;margin-top:6px}
</style></head><body>
<h2>REBAR</h2>
<div><label>API key <input id="key" type="password"></label></div>
<div id="log"></div>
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
          const fn=u.path.split('/').pop();
          const r=await fetch('/ui/download?file='+encodeURIComponent(fn),
            {headers:key?{'Authorization':'Bearer '+key}:{}});
          if(!r.ok) return;
          const blob=await r.blob(); const a=document.createElement('a');
          a.href=URL.createObjectURL(blob); a.download=fn; a.click();
          URL.revokeObjectURL(a.href);};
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
async function ask(text){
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
  try{ await ask(text); }catch(e){ bubble('assistant','Error: '+e.message); }
  btn.disabled=false; btn.textContent='Send';
}
document.getElementById('send').onclick=()=>{const t=txt.value.trim();txt.value='';send(t);};
txt.addEventListener('keydown',e=>{if(e.key==='Enter'){document.getElementById('send').click();}});
</script></body></html>"""
