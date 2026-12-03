#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""servidor_simulacion.py — Servidor web LIVE para simulación interactiva ESN.

Ejecutar desde experimentacion/ con:
    PYTHONPATH=src venv/bin/python -m src.servidor_simulacion [--puerto 8000] [--publico]

Sirve la página interactiva con controles para ejecutar corridas REALES del pipeline.
Sin dependencias externas (Python stdlib + las que ya tiene el proyecto).
"""

import os
import sys
import json
import signal
import argparse
import traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from threading import Lock

# Agregar el directorio actual al path para imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulacion_web import construir_datos

# Configuración
TAREAS_VALIDAS = ['mackeyglass', 'narma10', 'lorenz']
DANIOS_VALIDOS = [0.1, 0.2, 0.3]
SEMILLA_MIN, SEMILLA_MAX = 1, 2000

# Lock para prevenir ejecuciones concurrentes
corrida_lock = Lock()


class SimulacionHandler(BaseHTTPRequestHandler):
    """Handler HTTP para la simulación interactiva."""
    
    def log_message(self, format, *args):
        """Logging personalizado."""
        sys.stdout.write(f"[{self.log_date_time_string()}] {format % args}\n")
        sys.stdout.flush()
    
    def send_json(self, data, status=200):
        """Envía una respuesta JSON."""
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    
    def send_html(self, html):
        """Envía una respuesta HTML."""
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))
    
    def do_GET(self):
        """Maneja peticiones GET."""
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/':
            # Página principal interactiva
            self.enviar_pagina_principal()
        
        elif path == '/api/corrida':
            # API para ejecutar corrida real
            self.ejecutar_corrida(parsed.query)
        
        else:
            # 404
            self.send_error(404, 'Ruta no encontrada')
    
    def enviar_pagina_principal(self):
        """Genera y envía la página HTML interactiva con diseño slide-based."""
        html = '''<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Una red que se vuelve a conectar — Servidor LIVE</title>
<style>
:root{--bg:#07131a;--panel:#0d1f29;--line:#1d3a47;--ink:#e8f1ee;--mut:#8ba6ac;--sano:#4cc3ff;--dan:#ff6b6b;--rep:#9dec6a;--obj:#f3ead2}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-x:hidden}
main,header{max-width:1240px;margin:0 auto;padding:0 20px}
header{padding-top:34px}
h1{font:700 clamp(28px,4.6vw,52px)/1.05 system-ui,sans-serif;letter-spacing:-.02em;max-width:24ch}
h2{font:700 21px system-ui,sans-serif;margin-bottom:8px}
.sub,.hint{color:var(--mut)}.sub{margin-top:10px;max-width:68ch}.hint{font-size:13px}
.control-bar{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:18px;margin:22px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.control-bar label{display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--mut)}
.control-bar select,.control-bar input[type="number"]{padding:7px 12px;background:var(--bg);border:1px solid var(--line);color:var(--ink);border-radius:999px;font-size:14px;min-width:120px}
.control-bar button{padding:9px 20px;background:#238636;border:none;color:white;border-radius:999px;cursor:pointer;font:600 14px system-ui,sans-serif;transition:.2s}
.control-bar button:hover{background:#2ea043}
.control-bar button:disabled{background:#30363d;color:var(--mut);cursor:not-allowed}
.status{flex:1;min-width:220px;padding:9px 16px;background:var(--bg);border-radius:999px;font-size:13px;text-align:center;border:1px solid var(--line)}
.status.running{background:#1f6feb;color:white;border-color:#1f6feb}
.status.error{background:#da3633;color:white;border-color:#da3633}
.spinner{display:inline-block;width:12px;height:12px;border:2px solid rgba(255,255,255,0.3);border-top-color:white;border-radius:50%;animation:spin 0.6s linear infinite;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}
nav{position:sticky;top:0;z-index:5;background:rgba(7,19,26,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);margin-top:16px}
nav div{max-width:1240px;margin:0 auto;padding:0 20px;display:flex;gap:4px;overflow-x:auto}
button{font:inherit;color:var(--ink);cursor:pointer;background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:7px 16px;transition:.2s}
button:hover{border-color:var(--mut)}
button:focus-visible{outline:2px solid var(--obj);outline-offset:2px}
nav button{background:none;border:0;border-bottom:3px solid transparent;border-radius:0;padding:13px 15px;color:var(--mut);white-space:nowrap}
nav button.on{color:var(--ink);border-color:var(--rep)}
main{padding-top:24px}.panel{display:none}.panel.on{display:block;animation:in .4s}@keyframes in{from{opacity:0}}
.box{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:18px;margin-bottom:18px}
.stage{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px}
.net{position:relative;height:min(72vh,660px);min-height:380px;border-radius:18px;overflow:hidden;border:1px solid var(--line);background:radial-gradient(circle at 50% 50%,#12303b 0,#091a23 55%,#06111a 100%)}
canvas{display:block;width:100%;touch-action:none}.net canvas{height:100%;cursor:grab}
.float{position:absolute;left:14px;right:14px;display:flex;gap:8px;flex-wrap:wrap;pointer-events:none}.float>*{pointer-events:auto}
.float button{font-size:13px;padding:6px 14px}
#tip{position:absolute;display:none;pointer-events:none;background:#04090d;border:1px solid var(--line);border-radius:10px;padding:7px 11px;font-size:13px;white-space:nowrap;z-index:2}
aside{display:flex;flex-direction:column;gap:12px}
.big{font:700 62px/1 system-ui,sans-serif;transition:color .4s}
.explain{background:rgba(13,31,41,0.6);backdrop-filter:blur(4px);border:1px solid var(--line);border-radius:12px;padding:14px;margin-top:12px;font-size:14px;line-height:1.5}
dl{display:grid;grid-template-columns:1fr auto;gap:6px 10px;font-size:14px}dt{color:var(--mut)}dd{text-align:right;font-weight:600}
.slide-nav{display:flex;gap:8px;margin-top:12px;justify-content:center}
.slide-nav button{width:10px;height:10px;padding:0;border-radius:50%;background:var(--line);border:none}
.slide-nav button.on{background:var(--rep)}
.pw{position:relative}
canvas#pred{height:360px;cursor:crosshair}
.chip{display:inline-flex;gap:8px;align-items:center;border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:13px}
.chip:before{content:"";width:10px;height:10px;border-radius:50%;background:var(--c)}
.chip[aria-pressed=false]{opacity:.4}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:12px}
.card{border-left:4px solid var(--c);background:#091820;border-radius:6px;padding:9px 13px}.card b{display:block;font-size:24px}
.two{display:grid;grid-template-columns:1.2fr 1fr;gap:18px}
canvas#bars{height:380px}canvas#trend{height:380px}
.heatmap-img{max-width:720px;margin:16px auto;border-radius:10px;display:block}
pre{background:#050d12;border-radius:10px;padding:14px;max-height:440px;overflow:auto;white-space:pre-wrap;word-break:break-word;font:12px/1.5 ui-monospace,Consolas,monospace}
footer{max-width:1240px;margin:0 auto;padding:20px 20px 40px;color:var(--mut);font-size:13px}
@media(max-width:900px){.stage,.two{grid-template-columns:minmax(0,1fr)}}
</style></head><body>
<header><h1>Una red que se vuelve a conectar</h1>
<p class="sub">Reservorio ESN de 500 neuronas reparado con ANA (anastomosis por coactividad). Ejecuta corridas reales en el servidor.</p>
</header>

<div class="control-bar">
<label>Tarea:<select id="select-tarea">
<option value="mackeyglass" selected>Mackey-Glass</option>
<option value="narma10">NARMA-10</option>
<option value="lorenz">Lorenz</option>
</select></label>
<label>Daño:<select id="select-danio">
<option value="0.1">10%</option>
<option value="0.2" selected>20%</option>
<option value="0.3">30%</option>
</select></label>
<label>Semilla:<input type="number" id="input-semilla" min="1" max="2000" value="1001"></label>
<button id="btn-ejecutar">▶ Ejecutar corrida real</button>
<div id="status" class="status">Listo — esperando parámetros</div>
</div>

<nav><div id="tabs">
<button class="on" data-p="grafo">Reservorio</button>
<button data-p="predicciones">Predicciones</button>
<button data-p="comparacion">Comparación</button>
<button data-p="coactividad">Coactividad</button>
<button data-p="terminales">Terminales</button>
</div></nav>

<main>
<section id="grafo" class="panel on"><div class="stage">
<div class="net"><canvas id="net" aria-label="Grafo del reservorio"></canvas>
<div class="float" style="top:14px">
<button data-s="0" class="on">Sano</button>
<button data-s="1">Dañado</button>
<button data-s="2">Reparado</button>
<button id="story">▶ Ver la secuencia</button>
</div>
<div id="tip"></div>
</div>
<aside>
<div class="box" style="margin:0">
<p class="hint" id="stName">Red sana</p>
<div class="big" id="big" style="color:var(--sano)">—</div>
<p class="hint">NRMSE en prueba, menor es mejor</p>
<div class="explain" id="explain">El reservorio es una red recurrente aleatoria de 500 neuronas. Sus pesos son fijos: nunca se entrenan. Solo la capa de salida (readout) aprende a interpretar sus estados internos.</div>
</div>
<div class="box" style="margin:0">
<dl>
<dt>Neuronas activas</dt><dd id="nA">—</dd>
<dt>Conexiones</dt><dd id="nE">—</dd>
<dt>Añadidas por ANA</dt><dd id="nN">—</dd>
<dt>τ<sub>rec</sub></dt><dd id="tau">—</dd>
<dt>t<sub>rep</sub></dt><dd id="trep">—</dd>
<dt>ρ dañado → reparado</dt><dd id="rho">—</dd>
<dt>Timestamp</dt><dd id="ts" style="font-size:11px">—</dd>
</dl>
</div>
<div class="slide-nav">
<button data-s="0" class="on"></button>
<button data-s="1"></button>
<button data-s="2"></button>
</div>
<p class="hint">Arrastra para mover, usa la rueda para acercar. Pasa el cursor sobre una neurona. Las señales y la disposición son ilustrativas.</p>
</aside>
</div></section>

<section id="predicciones" class="panel"><div class="box">
<h2>Predicción en el segmento de prueba</h2>
<p class="hint">3000 pasos. Alterna las series para comparar.</p>
<div style="display:flex;gap:8px;flex-wrap:wrap;margin:12px 0" id="chips"></div>
<div class="pw"><canvas id="pred"></canvas></div>
<p class="hint" style="margin-top:12px">NRMSE calculado en toda la ventana de prueba (normalizado con la desviación estándar)</p>
<div class="cards" id="cards"></div>
</div></section>

<section id="comparacion" class="panel">
<div class="box">
<h2>ANA frente a otros mecanismos</h2>
<p class="hint">Medias factoriales de NRMSE, menor es mejor.</p>
<div style="display:flex;gap:8px;margin:12px 0" id="tasks"></div>
<div style="display:flex;gap:8px;margin:12px 0" id="dmg"></div>
<p id="verdict" style="margin-top:12px"></p>
</div>
<div class="two">
<div class="box"><h2>Ranking</h2><canvas id="bars"></canvas></div>
<div class="box"><h2>Según el nivel de daño</h2><canvas id="trend"></canvas></div>
</div>
</section>

<section id="coactividad" class="panel"><div class="box">
<h2>Matriz de coactividad, la entrada de ANA</h2>
<p class="hint">Correlación parcial entre neuronas supervivientes. Prioridad s<sub>ij</sub> = |c<sub>ij</sub>| · exp(−λ·κ<sub>ij</sub>), con κ la distancia topológica.</p>
<div class="explain">La coactividad mide qué neuronas tienden a activarse juntas. ANA prioriza reconectar pares con alta coactividad Y cercanía topológica: conexiones cortas que restauran patrones funcionales perdidos.</div>
<img id="heatmap" src="" class="heatmap-img" alt="Coactividad" style="display:none">
</div></section>

<section id="terminales" class="panel"><div class="box">
<h2>Corrida en vivo</h2>
<pre id="term">Ejecuta una corrida para ver el output...</pre>
</div></section>
</main>

<footer>Proyecto ANA — Reparación de Redes Neuronales por Coactividad. Servidor LIVE: todas las corridas son reales, ejecutadas en este servidor.</footer>

<script>
const $=id=>document.getElementById(id);
const C={sano:'#4cc3ff',dan:'#ff6b6b',rep:'#9dec6a',obj:'#f3ead2',mut:'#8ba6ac',line:'#1d3a47'};
let DATA=null,tab='grafo',st=0,dmgT=0,repT=0;

const EXPLANATIONS=[
'El reservorio es una red recurrente aleatoria de 500 neuronas. Sus pesos son fijos: nunca se entrenan. Solo la capa de salida (readout) aprende a interpretar sus estados internos.',
'El daño elimina neuronas al azar y todas sus conexiones. El radio espectral ρ cae, desestabilizando la dinámica. El error de predicción sube porque se pierde información recurrente crítica.',
'ANA reconecta pares de supervivientes con alta coactividad (activación correlacionada) Y cercanía topológica. Restaura el ρ objetivo y recupera patrones funcionales. El error baja, a veces por debajo del sano.'
];

// Tabs
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{
tab=b.dataset.p;
document.querySelectorAll('#tabs button').forEach(t=>t.classList.toggle('on',t===b));
document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('on',p.id===tab));
if(tab==='predicciones'&&DATA)drawP();
if(tab==='comparacion'&&DATA)drawC();
if(tab==='coactividad'&&DATA)showHeat();
});

// Ejecutar corrida
$('btn-ejecutar').onclick=async()=>{
const tarea=$('select-tarea').value;
const danio=$('select-danio').value;
const semilla=$('input-semilla').value;
const statusEl=$('status');
const btnEl=$('btn-ejecutar');

statusEl.innerHTML='<span class="spinner"></span>Ejecutando pipeline real (puede tardar unos segundos)...';
statusEl.className='status running';
btnEl.disabled=true;

try{
const resp=await fetch(`/api/corrida?tarea=${tarea}&danio=${danio}&semilla=${semilla}`);
const data=await resp.json();
if(!resp.ok)throw new Error(data.error||'Error desconocido');
DATA=data;
renderAll();
statusEl.textContent=`✓ Corrida completada — ${data.meta.tarea} / ${data.meta.danio_pct}% / semilla ${data.meta.seed}`;
statusEl.className='status';
}catch(err){
statusEl.textContent=`✗ Error: ${err.message}`;
statusEl.className='status error';
}finally{
btnEl.disabled=false;
}
};

function renderAll(){
if(!DATA)return;
const m=DATA.metricas;
$('big').textContent=m.nrmse_sano.toFixed(4);
$('nA').textContent=DATA.meta.N;
$('nE').textContent=DATA.meta.E_base;
$('nN').textContent='0';
$('tau').textContent=m.tau_rec.toFixed(1)+' pasos';
$('trep').textContent=m.t_rep.toFixed(3)+' s';
$('rho').textContent=m.rho_danado.toFixed(3)+' → '+m.rho_reparado.toFixed(3);
$('ts').textContent=DATA.meta.fecha;
setState(0);
initGrafo();
drawNet();
if(tab==='predicciones')drawP();
if(tab==='comparacion')drawC();
if(tab==='coactividad')showHeat();
if(tab==='terminales')$('term').textContent=DATA.terminales.simulacion.join('\\n');
}

// Grafo
let nodes=[],view={x:0,y:0,s:1},hover=-1,drag=null;
function initGrafo(){
if(!DATA)return;
const N=500;
nodes=[];
let seed=7;
const rnd=()=>(seed=(seed*16807)%2147483647)/2147483647;
for(let i=0;i<N;i++){
const a=rnd()*6.283,r=Math.sqrt(rnd())*300;
nodes.push({x:Math.cos(a)*r,y:Math.sin(a)*r,vx:0,vy:0,alive:DATA.alive[i]});
}
for(let it=0;it<220;it++){
const t=1-it/220;
for(let i=0;i<N;i++)for(let j=i+1;j<N;j++){
const a=nodes[i],b=nodes[j],dx=b.x-a.x,dy=b.y-a.y,f=420/(dx*dx+dy*dy+20);
a.vx-=dx*f;a.vy-=dy*f;b.vx+=dx*f;b.vy+=dy*f;
}
for(const[i,j]of DATA.base_edges){
const a=nodes[i],b=nodes[j],dx=b.x-a.x,dy=b.y-a.y;
a.vx+=dx*.0025;a.vy+=dy*.0025;b.vx-=dx*.0025;b.vy-=dy*.0025;
}
for(const p of nodes){
p.vx-=p.x*.02;p.vy-=p.y*.02;
const s=Math.hypot(p.vx,p.vy),m=14*t+.5,k=s>m?m/s:1;
p.x+=p.vx*k;p.y+=p.vy*k;p.vx*=.5;p.vy*=.5;
}
}
}

function setState(s){
st=s;
const names=['Red sana','Red dañada','Red reparada'];
const cols=[C.sano,C.dan,C.rep];
const vals=[DATA.metricas.nrmse_sano,DATA.metricas.nrmse_danado,DATA.metricas.nrmse_reparado];
document.querySelectorAll('button[data-s]').forEach(e=>{
const on=+e.dataset.s===s;
e.classList.toggle('on',on);
});
$('stName').textContent=names[s];
$('big').style.color=cols[s];
$('big').textContent=vals[s].toFixed(4);
$('explain').textContent=EXPLANATIONS[s];
if(s===0){
$('nA').textContent=DATA.meta.N;
$('nE').textContent=DATA.meta.E_base;
$('nN').textContent='0';
}else if(s===1){
$('nA').textContent=DATA.meta.N_prime;
$('nE').textContent=DATA.meta.E_prime;
$('nN').textContent='0';
}else{
$('nA').textContent=DATA.meta.N_prime;
$('nE').textContent=DATA.meta.E_prime+DATA.meta.E_added;
$('nN').textContent=DATA.meta.E_added;
}
drawNet();
}

document.querySelectorAll('button[data-s]').forEach(b=>b.onclick=()=>setState(+b.dataset.s));

$('story').onclick=()=>{
setState(0);
setTimeout(()=>setState(1),1800);
setTimeout(()=>setState(2),5600);
};

const nc=$('net');
nc.onwheel=e=>{
e.preventDefault();
const r=nc.getBoundingClientRect();
const mx=e.clientX-r.left-r.width/2;
const my=e.clientY-r.top-r.height/2;
const s=Math.max(.6,Math.min(6,view.s*(e.deltaY>0?.89:1.12)));
const k=s/view.s;
view={x:mx-(mx-view.x)*k,y:my-(my-view.y)*k,s};
drawNet();
};

nc.onpointerdown=e=>{
drag={x:e.clientX-view.x,y:e.clientY-view.y};
nc.setPointerCapture(e.pointerId);
};
nc.onpointerup=nc.onpointercancel=()=>{drag=null;drawNet()};

let mouse=null;
nc.onpointermove=e=>{
const r=nc.getBoundingClientRect();
mouse=[e.clientX-r.left,e.clientY-r.top];
if(drag){
view.x=e.clientX-drag.x;
view.y=e.clientY-drag.y;
drawNet();
}else{
drawNet();
}
};
nc.onpointerleave=()=>{mouse=null;drawNet()};

function drawNet(){
if(!DATA||nodes.length===0)return;
const c=nc;
const r=c.getBoundingClientRect();
const d=devicePixelRatio||1;
c.width=Math.round(r.width*d);
c.height=Math.round(r.height*d);
const x=c.getContext('2d');
x.setTransform(d,0,0,d,0,0);
x.clearRect(0,0,r.width,r.height);

const R=Math.max(...nodes.map(p=>Math.hypot(p.x,p.y)));
const sc=Math.min(r.width,r.height-90)/2/R*view.s;
const pts=nodes.map(p=>[
r.width/2+view.x+p.x*sc,
r.height/2+view.y+p.y*sc
]);

const liveE=DATA.base_edges.filter(([i,j])=>DATA.alive[i]&&DATA.alive[j]);
const deadE=DATA.base_edges.filter(([i,j])=>!(DATA.alive[i]&&DATA.alive[j]));

x.globalAlpha=.09;
x.strokeStyle=C.sano;
x.lineWidth=.6;
x.beginPath();
for(const[i,j]of(st===0?DATA.base_edges:liveE)){
x.moveTo(...pts[i]);
x.lineTo(...pts[j]);
}
x.stroke();

if(st>0&&deadE.length>0){
x.globalAlpha=.5;
x.strokeStyle=C.dan;
x.lineWidth=.8;
x.beginPath();
for(const[i,j]of deadE){
x.moveTo(...pts[i]);
x.lineTo(...pts[j]);
}
x.stroke();
}

if(st===2){
x.globalAlpha=.42;
x.strokeStyle=C.rep;
x.lineWidth=1.1;
x.beginPath();
for(const[i,j]of DATA.added_edges){
x.moveTo(...pts[i]);
x.lineTo(...pts[j]);
}
x.stroke();
}

hover=-1;
if(mouse&&!drag){
let best=100;
pts.forEach((p,i)=>{
const d=(p[0]-mouse[0])**2+(p[1]-mouse[1])**2;
if(d<best){best=d;hover=i;}
});
}

if(hover>=0){
const E=(st?liveE:DATA.base_edges).filter(e=>e[0]===hover||e[1]===hover);
x.globalAlpha=.8;
x.strokeStyle=C.obj;
x.lineWidth=1;
x.beginPath();
for(const[i,j]of E){
x.moveTo(...pts[i]);
x.lineTo(...pts[j]);
}
x.stroke();
if(st===2){
const AE=DATA.added_edges.filter(e=>e[0]===hover||e[1]===hover);
x.globalAlpha=1;
x.strokeStyle=C.rep;
x.lineWidth=2.5;
x.beginPath();
for(const[i,j]of AE){
x.moveTo(...pts[i]);
x.lineTo(...pts[j]);
}
x.stroke();
}
}

nodes.forEach((n,i)=>{
const gone=!n.alive;
const p=pts[i];
let r=2.5;
if(gone&&st>0){
x.globalAlpha=1;
x.strokeStyle=C.dan;
x.lineWidth=1.2;
x.beginPath();
x.arc(...p,r,0,7);
x.stroke();
}else{
x.globalAlpha=.16;
x.fillStyle=C.sano;
x.beginPath();
x.arc(...p,r*2.3,0,7);
x.fill();
x.globalAlpha=1;
x.beginPath();
x.arc(...p,r,0,7);
x.fill();
}
});

const tp=$('tip');
if(hover>=0){
tp.style.display='block';
tp.style.left=Math.min(r.width-190,pts[hover][0]+12)+'px';
tp.style.top=pts[hover][1]+12+'px';
tp.textContent=`Neurona ${hover}${st&&!DATA.alive[hover]?', eliminada':''}`;
}else{
tp.style.display='none';
}
}

// Predicciones
function drawP(){
if(!DATA)return;
const Y=DATA.predictions;
const S=[
['Objetivo','Y_test',C.obj,true],
['Sano','Yp_sana',C.sano,true],
['Dañado','Yp_danada',C.dan,true],
['Reparado','Yp_rep',C.rep,true]
];
const chips=$('chips');
chips.innerHTML='';
S.forEach(s=>{
const b=document.createElement('button');
b.className='chip';
b.style.setProperty('--c',s[2]);
b.textContent=s[0];
b.setAttribute('aria-pressed',s[3]);
b.onclick=()=>{
s[3]=!s[3];
b.setAttribute('aria-pressed',s[3]);
drawPredCanvas();
};
chips.append(b);
});

drawPredCanvas();

function drawPredCanvas(){
const c=$('pred');
const r=c.getBoundingClientRect();
const d=devicePixelRatio||1;
c.width=Math.round(r.width*d);
c.height=Math.round(r.height*d);
const x=c.getContext('2d');
x.setTransform(d,0,0,d,0,0);
x.clearRect(0,0,r.width,r.height);

const T=Y.Y_test.length;
const all=S.filter(s=>s[3]).flatMap(s=>Y[s[1]]);
if(all.length===0)return;
const lo=Math.min(...all)-.05;
const hi=Math.max(...all)+.05;
const mg={l:60,r:20,t:30,b:40};
const w=r.width-mg.l-mg.r;
const h=r.height-mg.t-mg.b;
const X=i=>mg.l+w*i/(T-1);
const Yf=v=>r.height-mg.b-(v-lo)/(hi-lo)*h;

x.strokeStyle=C.line;
x.lineWidth=1;
x.beginPath();
x.moveTo(mg.l,mg.t);
x.lineTo(mg.l,r.height-mg.b);
x.lineTo(r.width-mg.r,r.height-mg.b);
x.stroke();

x.fillStyle=C.mut;
x.font='11px system-ui,sans-serif';
x.textAlign='right';
for(let i=0;i<=4;i++){
const v=lo+(hi-lo)*i/4;
const y=Yf(v);
x.fillText(v.toFixed(2),mg.l-10,y+4);
}

[1,2,3,0].forEach(m=>{
const s=S[m];
if(!s[3])return;
x.strokeStyle=s[2];
x.lineWidth=m?1.4:2.2;
x.beginPath();
for(let i=0;i<T;i++){
const px=X(i);
const py=Yf(Y[s[1]][i]);
i?x.lineTo(px,py):x.moveTo(px,py);
}
x.stroke();
});
}

const mean=Y.Y_test.reduce((a,b)=>a+b)/Y.Y_test.length;
const vari=Y.Y_test.reduce((a,b)=>a+(b-mean)**2,0)/Y.Y_test.length;
const cards=$('cards');
cards.innerHTML='';
S.slice(1).forEach(s=>{
let q=0;
for(let i=0;i<Y.Y_test.length;i++)q+=(Y[s[1]][i]-Y.Y_test[i])**2;
const nrmse=Math.sqrt(q/Y.Y_test.length/vari);
const card=document.createElement('div');
card.className='card';
card.style.setProperty('--c',s[2]);
card.innerHTML=s[0]+'<b>'+nrmse.toFixed(4)+'</b>';
cards.append(card);
});
}

// Comparación
function drawC(){
if(!DATA)return;
const tasks=$('tasks');
const dmg=$('dmg');
const TN={mackeyglass:'Mackey-Glass',narma10:'NARMA-10',lorenz:'Lorenz'};
let task='mackeyglass',lvl='0.2';

tasks.innerHTML='';
Object.entries(TN).forEach(([k,n])=>{
const b=document.createElement('button');
b.textContent=n;
b.classList.toggle('on',k===task);
b.onclick=()=>{
task=k;
[...tasks.children].forEach(c=>c.classList.toggle('on',c===b));
drawBars();
drawTrend();
verdict();
};
tasks.append(b);
});

dmg.innerHTML='';
[['0.1','10%'],['0.2','20%'],['0.3','30%']].forEach(([k,n])=>{
const b=document.createElement('button');
b.textContent='Daño '+n;
b.classList.toggle('on',k===lvl);
b.onclick=()=>{
lvl=k;
[...dmg.children].forEach(c=>c.classList.toggle('on',c===b));
drawBars();
drawTrend();
verdict();
};
dmg.append(b);
});

function verdict(){
const v=DATA.comparacion[task][lvl];
const MC=['SR','RAFT','ENS','CAO','ALE','ANA'];
const o=[...MC].sort((a,b)=>v[a]-v[b]);
const r=o.indexOf('ANA')+1;
$('verdict').innerHTML=`En ${TN[task]} con ${lvl*100} % de daño, <b>${o[0]}</b> tiene el menor error (${v[o[0]].toFixed(4)}). <b style="color:${C.rep}">ANA</b> queda en el puesto ${r} de ${MC.length} (${v.ANA.toFixed(4)}).`;
}

function drawBars(){
const c=$('bars');
const r=c.getBoundingClientRect();
const d=devicePixelRatio||1;
c.width=Math.round(r.width*d);
c.height=Math.round(r.height*d);
const x=c.getContext('2d');
x.setTransform(d,0,0,d,0,0);
x.clearRect(0,0,r.width,r.height);

const MC={SR:'#8ba6ac',RAFT:'#ff6b6b',ENS:'#ffb454',CAO:'#c59bff',ALE:'#4cc3ff',ANA:'#9dec6a'};
const M=Object.keys(MC);
const v=DATA.comparacion[task][lvl];
const o=[...M].sort((a,b)=>v[a]-v[b]);
const max=Math.max(...M.map(m=>v[m]));
const rh=r.height/M.length;

o.forEach((m,i)=>{
const y=i*rh+8;
const bw=Math.max(0,v[m]/max*(r.width-120));
x.fillStyle=MC[m];
x.globalAlpha=m==='ANA'?1:.7;
x.beginPath();
x.roundRect?x.roundRect(52,y,bw,rh-16,6):x.fillRect(52,y,bw,rh-16);
x.fill();
x.globalAlpha=1;
x.font=(m==='ANA'?'700':'500')+' 13px system-ui,sans-serif';
x.fillStyle=C.obj;
x.textAlign='left';
x.fillText(m,4,y+rh/2-4);
x.fillText(v[m].toFixed(4),58+bw,y+rh/2-4);
});
}

function drawTrend(){
const c=$('trend');
const r=c.getBoundingClientRect();
const d=devicePixelRatio||1;
c.width=Math.round(r.width*d);
c.height=Math.round(r.height*d);
const x=c.getContext('2d');
x.setTransform(d,0,0,d,0,0);
x.clearRect(0,0,r.width,r.height);

const MC={SR:'#8ba6ac',RAFT:'#ff6b6b',ENS:'#ffb454',CAO:'#c59bff',ALE:'#4cc3ff',ANA:'#9dec6a'};
const M=Object.keys(MC);
const L=['0.1','0.2','0.3'];
const sh=M.filter(m=>m!=='RAFT'||task==='lorenz');
const vs=L.flatMap(l=>sh.map(m=>DATA.comparacion[task][l][m]));
const a=Math.min(...vs);
const b=Math.max(...vs);
const p=(b-a)*.1;
const Yf=q=>r.height-48-(q-a+p)/(b-a+2*p)*(r.height-62);
const X=i=>56+i*(r.width-80)/2;

x.strokeStyle=C.line;
x.lineWidth=1;
x.beginPath();
x.moveTo(50,Yf(a-p));
x.lineTo(50,Yf(b+p));
x.lineTo(r.width-20,Yf(b+p));
x.stroke();

x.fillStyle=C.mut;
x.font='11px system-ui,sans-serif';
x.textAlign='center';
L.forEach((l,i)=>{
x.fillStyle=l===lvl?C.obj:C.mut;
x.fillText(l*100+' %',X(i),r.height-30);
});

sh.forEach(m=>{
x.strokeStyle=MC[m];
x.lineWidth=m==='ANA'?3.5:1.6;
x.beginPath();
for(let i=0;i<3;i++){
const px=X(i);
const py=Yf(DATA.comparacion[task][L[i]][m]);
i?x.lineTo(px,py):x.moveTo(px,py);
}
x.stroke();
x.fillStyle=MC[m];
L.forEach((l,i)=>{
x.beginPath();
x.arc(X(i),Yf(DATA.comparacion[task][l][m]),m==='ANA'?5:3,0,7);
x.fill();
});
});
}

verdict();
drawBars();
drawTrend();
}

function showHeat(){
if(!DATA)return;
const img=$('heatmap');
img.src='data:image/png;base64,'+DATA.coactividad_heatmap;
img.style.display='block';
}

// Cargar corrida por defecto
window.addEventListener('load',()=>{
setTimeout(()=>$('btn-ejecutar').click(),300);
});
</script>
</body></html>'''
        self.send_html(html)
    
    def ejecutar_corrida(self, query_string):
        """Ejecuta una corrida real del pipeline y devuelve JSON."""
        # Parsear parámetros
        params = parse_qs(query_string)
        
        try:
            tarea = params.get('tarea', [''])[0]
            danio_str = params.get('danio', [''])[0]
            semilla_str = params.get('semilla', [''])[0]
            
            # Validar tarea
            if tarea not in TAREAS_VALIDAS:
                self.send_json({
                    'error': f'Tarea inválida: {tarea}. Opciones: {", ".join(TAREAS_VALIDAS)}'
                }, status=400)
                return
            
            # Validar daño
            try:
                danio = float(danio_str)
                if danio not in DANIOS_VALIDOS:
                    self.send_json({
                        'error': f'Daño inválido: {danio}. Opciones: 0.1, 0.2, 0.3'
                    }, status=400)
                    return
            except ValueError:
                self.send_json({
                    'error': f'Daño debe ser un número: {danio_str}'
                }, status=400)
                return
            
            # Validar semilla
            try:
                semilla = int(semilla_str)
                if not (SEMILLA_MIN <= semilla <= SEMILLA_MAX):
                    self.send_json({
                        'error': f'Semilla fuera de rango: {semilla}. Rango: {SEMILLA_MIN}-{SEMILLA_MAX}'
                    }, status=400)
                    return
            except ValueError:
                self.send_json({
                    'error': f'Semilla debe ser un entero: {semilla_str}'
                }, status=400)
                return
            
            # Verificar si otra corrida está en progreso
            if not corrida_lock.acquire(blocking=False):
                self.send_json({
                    'error': 'Corrida en curso. Espera a que termine la actual.'
                }, status=503)
                return
            
            try:
                # Ejecutar pipeline REAL
                self.log_message(f"Ejecutando corrida: {tarea}/{danio}/{semilla}")
                datos = construir_datos(tarea, danio, semilla)
                self.log_message(f"Corrida completada: NRMSE={datos['metricas']['nrmse_reparado']:.4f}")
                
                # Convertir arrays NumPy a listas para JSON
                def to_serializable(obj):
                    """Convierte arrays NumPy a listas recursivamente."""
                    import numpy as np
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {k: to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [to_serializable(item) for item in obj]
                    elif isinstance(obj, (np.integer, np.floating)):
                        return obj.item()
                    else:
                        return obj
                
                datos_serializables = to_serializable(datos)
                
                # Enviar respuesta
                self.send_json(datos_serializables)
                
            finally:
                corrida_lock.release()
        
        except Exception as e:
            self.log_message(f"ERROR en corrida: {e}")
            traceback.print_exc()
            self.send_json({
                'error': f'Error en el pipeline: {str(e)}'
            }, status=500)


def main():
    parser = argparse.ArgumentParser(description='Servidor web LIVE para simulación ESN')
    parser.add_argument('--puerto', type=int, default=8000, help='Puerto (default: 8000)')
    parser.add_argument('--publico', action='store_true', help='Bind a 0.0.0.0 (acceso público)')
    args = parser.parse_args()
    
    # Determinar host
    host = '0.0.0.0' if args.publico else '127.0.0.1'
    
    # Crear servidor
    server = ThreadingHTTPServer((host, args.puerto), SimulacionHandler)
    
    # Banner de inicio
    print('═' * 70)
    print(' SERVIDOR DE SIMULACIÓN ESN — MODO LIVE')
    print('═' * 70)
    print(f'  Puerto:         {args.puerto}')
    print(f'  Bind:           {host}')
    print()
    
    if args.publico:
        print(f'  🌐 URL pública:  http://146.181.42.48:{args.puerto}')
        print('     (Asegúrate de que el puerto esté abierto en la lista de seguridad)')
    else:
        print(f'  🏠 URL local:    http://localhost:{args.puerto}')
        print(f'  🔒 Túnel SSH:    ssh -L {args.puerto}:localhost:{args.puerto} ubuntu@146.181.42.48')
        print(f'                   luego abre http://localhost:{args.puerto} en tu navegador')
    
    print()
    print('  Presiona Ctrl+C para detener el servidor')
    print('═' * 70)
    print()
    
    # Manejador de señales para limpieza
    def signal_handler(sig, frame):
        print('\n\n[Deteniendo servidor...]')
        server.shutdown()
        print('[Servidor detenido]')
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Iniciar servidor
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
