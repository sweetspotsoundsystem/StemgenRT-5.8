"""Build a local, self-contained blind player for paired stereo model outputs.

Supply authorized stereo float32 waveforms in channel-major order. Each
case contains an aligned reference and two versions of the same fader move.
The page needs no server, account, network access or external dependencies.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path


def prepare_case(group,action,reference,baseline,candidate):
    """Retain every sample. A single playback gain applies to all three sources."""
    import numpy as np
    if any(type(text) is not str or not text.strip() or len(text)>96 for text in (group,action)):
        raise ValueError("A short group and action label are required")
    data = (reference,baseline,candidate)
    if (any(not isinstance(x,np.ndarray) or x.dtype!=np.float32 or x.ndim!=2 for x in data)
            or reference.shape[0]!=2 or not 128<=reference.shape[1]<=441000
            or any(x.shape!=reference.shape or not np.isfinite(x).all() for x in data)):
        raise ValueError("Expected three aligned stereo float32 recordings")
    peak = max(float(np.max(np.abs(x))) for x in data)
    if not peak>0.:
        raise ValueError("The entire comparison is silent")
    frames = reference.shape[1]
    rms = float(np.sqrt(np.mean(reference.astype(np.float64)**2)))
    gain = min(.88/peak,.15/max(rms,1.e-9),8.)
    if not math.isfinite(gain) or not gain>0.:
        raise ValueError("Unsafe playback level")
    def encode(x):
        return base64.b64encode(np.ascontiguousarray(x,dtype="<f4")).decode("ascii")
    return dict(group=group.strip(),action=action.strip(),frames=frames,scale=gain,tracks=[encode(x) for x in data])


def document(cases,labels=("Release","Candidate")):
    """Return an offline listening page. Human answers stay in the active browser tab."""
    if (len(labels)!=2 or any(type(x) is not str or not x.strip() or len(x)>64 for x in labels)
            or labels[0].strip()==labels[1].strip()):
        raise ValueError("Two distinct anonymized system names are required")
    if not 1<=len(cases)<=64:
        raise ValueError("Expected one to sixty-four comparisons")
    for c in cases:
        if (set(c)!={"group","action","frames","scale","tracks"} or len(c["tracks"])!=3
                or type(c["frames"]) is not int or not 128<=c["frames"]<=441000
                or not 0.<c["scale"]<=8. or any(len(base64.b64decode(w,validate=True))!=8*c["frames"]
                                                for w in c["tracks"])):
            raise ValueError("Pass only results from prepare_case")
    meta = json.dumps(dict(rate=44100,cases=cases,labels=labels),separators=(",",":"),allow_nan=False)
    # Prevent HTML parsing of text inside the JSON island.
    safe = meta.replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
    return PAGE.replace("{{AUDIO_DATA}}",safe)


def save(destination,cases,labels=("Release","Candidate")):
    output = Path(destination)
    if output.suffix.lower()!=".html":
        raise ValueError("Use a new HTML file")
    data = document(cases,labels)
    with output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(data)


PAGE = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Blind listening · Stereo separation</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--line:#323735;--ink:#f1f5f2;--muted:#afb9b4;--accent:#b2f59b;--blue:#a2d9fb}
body{margin:0 auto;max-width:1020px;color:var(--ink);background:#101312;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums;padding:24px 30px 50px}
header,.spread,.row,.picks,.labels{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{padding-bottom:19px;border-bottom:1px solid var(--line)}
strong{color:var(--ink)}
.mark{display:inline-block;width:16px;height:17px;margin:0 12px -2px 0;border-left:4px solid var(--accent);border-right:4px solid var(--accent);transform:skewX(-14deg)}
.eyebrow,#status{font-size:.78rem;font-weight:650;letter-spacing:.095em;text-transform:uppercase}
.eyebrow{color:var(--accent)}
#status{color:var(--muted)}
h1{font-size:clamp(1.85rem,5vw,3rem);letter-spacing:-.042em;line-height:1.1;margin:.28em 0 .4em}
h2{font-size:1.28rem;letter-spacing:-.015em;margin:0 0 .25em}
p{margin:.35em 0;color:var(--muted)}
main{margin:30px 0 22px}
section,.box{margin-top:20px;padding:24px;background:#191e1c;border:1px solid var(--line);border-radius:16px}
button,input{font:inherit;cursor:pointer}
button{background:#222925;border:1px solid #424a46;border-radius:9px;color:var(--ink);padding:11px 18px;font-weight:600;transition:background .1s;min-height:44px}
button:hover:not(:disabled){background:#344038;border-color:#758279}
button:disabled{opacity:.38;cursor:default}
:focus-visible{outline:3px solid var(--blue);outline-offset:4px}
button[aria-pressed=true],button.main{background:var(--accent);color:#101711;border-color:var(--accent)}
button[aria-pressed=true]:hover:not(:disabled),button.main:hover:not(:disabled){background:#cafbb9}
#play{min-width:112px}
code,kbd,.mono{font:500 .86rem/1.5 ui-monospace,Consolas,monospace}
kbd{border:1px solid currentColor;border-radius:4px;padding:1px 5px;opacity:.8}
.labels{font-size:.8rem;color:var(--muted);margin:18px 0 6px}
#scope{background:#0f1311;border-radius:9px;position:relative;overflow:hidden}
canvas{display:block;width:100%;height:104px}
#cursor{position:absolute;top:0;bottom:0;left:0;width:2px;background:var(--ink);transform:translateX(-1px)}
#tracks,#votes{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
#tracks{margin-top:17px}
#tracks button{display:flex;align-items:center;justify-content:center;gap:15px;font-size:1.05rem;min-height:56px}
#tracks button[aria-pressed=true]{background:var(--blue);border-color:var(--blue)}
#level{accent-color:var(--accent);width:118px}
label{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:.93rem}
#votes{margin:16px 0}
#votes button{padding:10px}
#nav{display:flex;flex-wrap:wrap;gap:7px;margin:15px 0 19px}
#nav button{font-size:.85rem;min-width:36px;min-height:34px;padding:6px 10px}
#nav button.rated{background:#294429;color:#c0f6b6;border-color:#406c41}
#nav button[aria-current=step]{outline:2px solid var(--blue);outline-offset:1px}
#report{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:left;font-size:.92rem}
th,td{padding:9px 12px;border-bottom:1px solid var(--line)}
th{color:var(--muted)}
#warning{color:#ffc594}#issue{color:#ffd39d}
.note{font-size:.88rem;color:var(--muted)}
footer{padding-top:18px;border-top:1px solid var(--line);font-size:.87rem;color:var(--muted)}
[hidden]{display:none!important}
@media(max-width:610px){body{padding:17px 14px 32px}section{padding:16px}main{margin-top:22px}#tracks,#votes{gap:6px}#tracks button{font-size:.9rem;padding:6px}#tracks button:first-child{grid-column:1/-1}#tracks{grid-template-columns:1fr 1fr}#votes button{font-size:.84rem;padding:7px}#level{width:90px}kbd{display:none}#reveal{width:100%}#play{min-width:82px;padding:10px}header{font-size:.94rem}}
</style></head><body>
<header><strong><span class="mark"></span>Blind listening</strong><span id="status">Stereo · 44.1 kHz</span></header>
<main>
<div class="eyebrow" id="group"></div><h1 id="action"></h1>
<p>Play the reference, then switch between A and B. Listen for bleed, missing notes and changes in the stereo image.</p>
<section aria-label="Playback">
<div class="spread"><div class="row"><button class="main" id="play">Play</button><button id="start" aria-label="Restart current excerpt">Restart</button></div>
<label>Volume <input type="range" min="0" max="100" value="25" id="level"><output for="level" id="percent">25%</output></label></div>
<div class="labels"><span>Reference waveform</span><span id="time" class="mono"></span></div>
<div id="scope"><canvas id="wave" width="1400" height="190" aria-label="Reference waveform"></canvas><div id="cursor"></div></div>
<div id="tracks" role="group" aria-label="Switch audio"><button id="ref" aria-pressed="true"><kbd>R</kbd>Reference</button><button id="a" aria-pressed="false"><kbd>A</kbd>Listen A</button><button id="b" aria-pressed="false"><kbd>B</kbd>Listen B</button></div>
<p class="note" id="help">Space plays or pauses. The three versions share one level adjustment and loop in sync.</p>
<p role="alert" id="issue" hidden></p>
</section>
<section aria-label="Preference">
<div class="spread"><h2 id="question">Which is closer to the reference?</h2><span id="progress" class="mono"></span></div>
<div id="votes"><button id="voteA">A</button><button id="tie">No clear difference</button><button id="voteB">B</button></div>
<p class="note" id="guide">Listen to all three versions before voting. You can change your choice until you reveal the results.</p>
<div id="nav" aria-label="Examples"></div>
<div class="spread"><div class="row"><button id="prev">Previous</button><button id="next">Next</button></div><button id="reveal" disabled>Reveal results</button></div>
</section>
<section id="report" hidden><h2>Listening results</h2><p id="counts"></p><p class="note">These preferences describe this session on short excerpts. They do not establish a release decision.</p><table><thead><tr><th>Case</th><th>A</th><th>B</th><th>Preference</th></tr></thead><tbody id="scores"></tbody></table><p><button id="download">Save results</button></p></section>
</main>
<footer>Private session · All audio is embedded. Answers stay in this tab unless you save them. Reloading clears your choices and shuffles the labels. Start at a comfortable volume.</footer>
<script id="source" type="application/json">{{AUDIO_DATA}}</script>
<script>
"use strict";
const $=id=>document.getElementById(id),payload=JSON.parse($("source").textContent);
const {cases,labels,rate}=payload;
$("source").remove();
const format=n=>String(n).padStart(2,"0");
const soundControls=[$("ref"),$("a"),$("b")],choiceControls=[$("voteA"),$("tie"),$("voteB")];
const picks=cases.map(()=>null),heard=cases.map(()=>new Set());
const placement=cases.map((_,i)=>1+(i%2));
function rand(n){
  const u=new Uint32Array(1);
  do{crypto.getRandomValues(u)}while(u[0]>=Math.floor(4294967296/n)*n);
  return u[0]%n
}
if(placement.length%2) placement[placement.length-1]=1+rand(2);
for(let i=placement.length-1;i>0;i--){
  const j=rand(i+1);[placement[i],placement[j]]=[placement[j],placement[i]]
}
const route=(i,t)=>[0,placement[i],3-placement[i]][t];
let item=0,track=0,revealed=false,active=false,position=0,origin=0,epoch=0;
let context=null,output=null,sources=[],links=[],pcm=[],buffers=[];
const GAP=Math.round(.08*rate);
function samples(encoded,n){
  const data=atob(encoded),raw=new Uint8Array(data.length);
  for(let i=0;i<raw.length;i++)raw[i]=data.charCodeAt(i);
  const view=new DataView(raw.buffer),result=new Float32Array(n*2);
  if(raw.length!==8*n)throw Error("Unexpected audio length");
  for(let i=0;i<result.length;i++)result[i]=view.getFloat32(i*4,true);
  return result
}
function draw(){
  const surface=$("wave"),ctx=surface.getContext("2d"),w=surface.width,h=surface.height;
  const ref=pcm[0],n=cases[item].frames;
  ctx.clearRect(0,0,w,h);
  const bars=375,levels=new Float32Array(bars);
  let ceiling=.000001;
  for(let k=0;k<n;k++){
    const v=Math.max(Math.abs(ref[k]),Math.abs(ref[k+n])),i=Math.floor(k*bars/n);
    levels[i]=Math.max(v,levels[i]);ceiling=Math.max(ceiling,v)
  }
  ctx.fillStyle="#99b9af";
  for(let i=0;i<bars;i++){
    let height=Math.max(1,Math.sqrt(levels[i]/ceiling)*h*.84);
    ctx.fillRect(w*i/bars,(h-height)/2,2.3,height)
  }
}
function build(){
  const row=cases[item],n=row.frames;
  buffers=pcm.map(wave=>{
    const b=context.createBuffer(2,n+GAP,rate);
    for(let ch=0;ch<2;ch++){
      const data=b.getChannelData(ch);
      for(let i=0;i<n;i++){
        const ramp=Math.min(1,i/32,(n-1-i)/Math.min(320,n/4));
        data[i]=wave[i+ch*n]*row.scale*ramp
      }
    }
    return b
  })
}
function cycle(){return (cases[item].frames+GAP)/rate}
function locationSec(){
  return active?Math.max(0,context.currentTime-origin)%cycle():position
}
function progress(){
  const duration=cases[item].frames/rate,now=Math.min(duration,locationSec());
  $("cursor").style.left=(100*now/duration)+"%";
  $("time").textContent=now.toFixed(2)+" / "+duration.toFixed(2)+" s";
  if(active)requestAnimationFrame(progress)
}
function smooth(param,x,t,seconds=.016){
  if(typeof param.cancelAndHoldAtTime==="function")param.cancelAndHoldAtTime(t);
  else{const previous=param.value;param.cancelScheduledValues(t);param.setValueAtTime(previous,t)}
  param.linearRampToValueAtTime(x,t+seconds)
}
function stop(reset=true){
  epoch++;
  if(active){
    position=locationSec();
    const t=context.currentTime;
    for(const gain of links)smooth(gain.gain,0,t,.008);
    for(const src of sources)src.stop(t+.01)
  }
  if(reset)position=0;
  sources=[];links=[];active=false;
  $("play").textContent="Play";
  progress()
}
function listen(index){
  track=index;
  if(active){
    const t=context.currentTime;
    links.forEach((gain,i)=>smooth(gain.gain,i===track?1:0,t))
  }
  soundControls.forEach((b,i)=>b.setAttribute("aria-pressed",String(i===track)));
  if(active){
    const id=epoch,key=item,selected=track;
    setTimeout(()=>{
      if(active&&id===epoch&&item===key&&track===selected&&context.state==="running"){
        heard[key].add(selected);update()
      }
    },180)
  }
}
async function start(){
  if(active)return;
  const life=++epoch;
  try{
    if(!context){
      context=new AudioContext({latencyHint:"interactive"});
      output=context.createGain();
      output.gain.value=Number($("level").value)/100;
      output.connect(context.destination)
    }
    await context.resume();
    if(life!==epoch)return;
    if(!buffers.length)build();
    const when=context.currentTime+.018;
    origin=when-position;
    for(let i=0;i<3;i++){
      const source=context.createBufferSource(),g=context.createGain();
      source.buffer=buffers[route(item,i)];source.loop=true;
      g.gain.value=0;source.connect(g).connect(output);
      source.onended=()=>{source.disconnect();g.disconnect()};
      sources.push(source);links.push(g);
      source.start(when,position)
    }
    active=true;
    $("play").textContent="Pause";
    $("issue").hidden=true;listen(track);progress()
  }catch(e){
    for(const src of sources){try{src.stop()}catch{}}
    active=false;stop();
    $("issue").textContent="Playback failed. "+e.message;$("issue").hidden=false
  }
}
function update(){
  const counts=picks.filter(x=>x!==null).length;
  $("group").textContent=format(item+1)+" / "+format(cases.length)+" · "+cases[item].group;
  $("action").textContent=cases[item].action;
  $("progress").textContent=counts+" of "+cases.length+" rated";
  $("prev").disabled=item===0;$("next").disabled=item===cases.length-1;
  $("reveal").disabled=revealed||counts!==cases.length;
  choiceControls.forEach((b,i)=>{
    b.setAttribute("aria-pressed",String(picks[item]===i));
    b.disabled=revealed||heard[item].size<3
  });
  document.querySelectorAll("#nav button").forEach((b,i)=>{
    b.classList.toggle("rated",picks[i]!==null);
    b.setAttribute("aria-current",item===i?"step":"false")
  });
  if(revealed){
    $("question").textContent="Your choice";
    $("guide").textContent="A is "+labels[route(item,1)-1]+". B is "+labels[route(item,2)-1]+"."
  }else{
    $("guide").textContent=heard[item].size===3?
      "Choose a version or mark no clear difference. Change your vote any time before revealing.":
      "Listen to the reference, A and B before voting. "+heard[item].size+" of 3 heard."
  }
}
function loadCase(i){
  if(i<0||i>=cases.length)return;
  stop();
  item=i;
  pcm=cases[i].tracks.map(k=>samples(k,cases[i].frames));
  buffers=[];
  listen(0);draw();progress();update()
}
function report(){
  return cases.map((v,i)=>{
    const a=labels[route(i,1)-1],b=labels[route(i,2)-1],response=picks[i];
    return {index:i+1,group:v.group,action:v.action,a,b,response:["A","Same","B"][response],
            choice:[a,null,b][response]}
  })
}
function reveal(){
  if(revealed||picks.includes(null))return;
  stop();revealed=true;
  const rows=report(),box=$("scores");
  for(const row of rows){
    const line=document.createElement("tr");
    for(const x of [format(row.index)+" · "+row.action,row.a,row.b,row.choice??"No difference"]){
      const cell=document.createElement("td");
      cell.textContent=x;line.append(cell)
    }
    box.append(line)
  }
  const counts=[...labels,null].map(name=>(name??"No clear difference")+"  "+rows.filter(x=>x.choice===name).length);
  $("counts").textContent=counts.join("   ·   ");
  $("report").hidden=false;update();$("report").scrollIntoView({behavior:"smooth"})
}
cases.forEach((_,i)=>{
  const button=document.createElement("button");button.textContent=format(i+1);
  button.setAttribute("aria-label","Example "+(i+1));button.onclick=()=>loadCase(i);
  $("nav").append(button)
});
soundControls.forEach((b,i)=>b.onclick=()=>{listen(i);if(!active)start()});
choiceControls.forEach((b,i)=>b.onclick=()=>{
  if(revealed||heard[item].size<3)return;
  picks[item]=i;update()
});
$("play").onclick=()=>active?stop(false):start();
$("start").onclick=()=>{stop();start()};
$("prev").onclick=()=>loadCase(item-1);$("next").onclick=()=>loadCase(item+1);
$("reveal").onclick=reveal;
$("level").oninput=()=>{
  const v=Number($("level").value);$("percent").value=v+"%";
  if(output)smooth(output.gain,v/100,context.currentTime)
};
$("download").onclick=()=>{
  if(!revealed)return;
  const file=new Blob([JSON.stringify({version:1,systems:labels,responses:report()},null,2)],{type:"application/json"});
  const link=document.createElement("a");link.href=URL.createObjectURL(file);
  link.download="blind-listening.json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),10000)
};
document.addEventListener("keydown",event=>{
  if(event.repeat||event.altKey||event.ctrlKey||event.metaKey||event.target.tagName==="INPUT")return;
  const key=event.key.toLowerCase();
  if(key===" "){event.preventDefault();$("play").click()}
  else if(["a","b","r"].includes(key)){event.preventDefault();$(key==="r"?"ref":key).click()}
  else if(key==="arrowleft"||key==="arrowright"){event.preventDefault();$(key==="arrowleft"?"prev":"next").click()}
});
document.addEventListener("visibilitychange",()=>{if(document.hidden&&active)stop(false)});
loadCase(0);
</script></body></html>'''
