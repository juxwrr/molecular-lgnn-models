"""Local control page for the desktop study: live progress plus Pause / Resume.

  python control_server.py            # then open http://127.0.0.1:8765

Listens on 127.0.0.1 only. Pause and Resume run study_control.py, which
suspends every training and evaluation process (Windows CPU and WSL GPU)
without losing progress. Progress comes from study_progress.py.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "local_study"
PORT = 8765
lock = threading.Lock()
cache = {}


def run(script, *args, timeout=120):
    done = subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE,
                          capture_output=True, text=True, timeout=timeout)
    return done.stdout


def cached(key, seconds, compute):
    with lock:
        hit = cache.get(key)
        if hit and time.time() - hit[0] < seconds:
            return hit[1]
    value = compute()
    with lock:
        cache[key] = (time.time(), value)
    return value


def control_status():
    lines = [l for l in run("study_control.py", "status").splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def progress():
    run("study_progress.py", str(OUT))
    rows = json.loads((OUT / "progress" / "runs.json").read_text(encoding="utf-8"))["rows"]
    return rows


def gpu_use():
    script = ("$s = (Get-Counter '\\GPU Engine(*engtype_Compute*)\\Utilization Percentage',"
              "'\\GPU Engine(*engtype_3D)\\Utilization Percentage' -SampleInterval 1 -MaxSamples 2 "
              "-ErrorAction SilentlyContinue).CounterSamples; "
              "$m = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue)"
              ".CounterSamples | Measure-Object CookedValue -Maximum; "
              "'{0:N1} {1:N2}' -f (($s | Measure-Object CookedValue -Sum).Sum / 2), ($m.Maximum / 1GB)")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return {"util_pct": float(out[0].replace(",", "")), "memory_GB": float(out[1].replace(",", ""))}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def state():
    return {"control": cached("control", 8, control_status), "runs": cached("runs", 30, progress),
            "gpu": cached("gpu", 8, gpu_use), "time": time.strftime("%a %H:%M:%S")}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self.send(200, state())
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        # Only this page may pause the study: same-origin JSON requests only, so
        # another website open in the browser cannot trigger it.
        origin = self.headers.get("Origin", "")
        if origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}") \
                or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.send(403, {"error": "forbidden"})
        if self.path not in ("/api/pause", "/api/resume"):
            return self.send(404, {"error": "not found"})
        output = run("study_control.py", self.path.rsplit("/", 1)[1])
        with lock:
            cache.pop("control", None)
        self.send(200, {"ok": True, "output": output[-2000:]})

    def log_message(self, *args):
        pass


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LGNN study control</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e4df;--accent:#2f5d8a;--warn:#b5532a;--ok:#2f7d4f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201e;--ink:#ecece8;--mute:#9a9a93;--line:#34342f;--accent:#7fb0de;--warn:#e08a62;--ok:#6cc08f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 20px 48px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 10px}
.sub{color:var(--mute);margin:0 0 18px}
.bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.state{font-weight:600;font-size:16px}.state.paused{color:var(--warn)}.state.running{color:var(--ok)}
button{font:inherit;font-weight:600;border-radius:8px;border:1px solid var(--accent);padding:8px 18px;cursor:pointer;background:var(--accent);color:#fff}
button.secondary{background:transparent;color:var(--accent)}button:disabled{opacity:.5;cursor:wait}
.spacer{flex:1}.kpis{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}
.kpi b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:12px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums;white-space:nowrap}
th{color:var(--mute);font-weight:600;font-size:12px}tr:last-child td{border-bottom:0}
.prog{width:140px;height:8px;background:var(--line);border-radius:4px;overflow:hidden;display:inline-block;vertical-align:middle;margin-right:8px}
.prog i{display:block;height:100%;background:var(--accent)}
.yes{color:var(--ok)}.no{color:var(--mute)}.fail{color:var(--warn)}
#msg{color:var(--mute);font-size:12px}
</style></head><body><main>
<h1>LGNN desktop study</h1><p class="sub">Local control page &middot; this PC only &middot; updates every 15 s</p>
<div class="bar"><span id="state" class="state">Loading&hellip;</span><span id="since" class="sub" style="margin:0"></span>
<span class="spacer"></span><span id="msg"></span>
<button id="pause">Pause all runs</button><button id="resume" class="secondary">Resume</button></div>
<div class="kpis" id="kpis"></div>
<h2>Running</h2><table><thead><tr><th>Run</th><th>Device</th><th>Progress</th><th>K</th><th>Loss / ballistic</th><th>Hours</th></tr></thead><tbody id="running"></tbody></table>
<h2>Finished</h2><table><thead><tr><th>Run</th><th>Status</th><th>Test K16 (&Aring;)</th><th>Force cos</th><th>Energy R&sup2;</th><th>m(H)</th><th>m(O)</th><th>c1</th><th>c2</th><th>c3</th></tr></thead><tbody id="done"></tbody></table>
</main><script>
const $=id=>document.getElementById(id);
const cell=(tr,text,cls)=>{const td=document.createElement('td');td.textContent=text??'–';if(cls)td.className=cls;tr.appendChild(td);return td};
const mark=v=>v===true?['yes','yes']:v===false?['no','no']:['–',''];
async function load(){
  let s;try{s=await (await fetch('/api/state')).json()}catch(e){$('msg').textContent='Server not answering';return}
  const c=s.control||{},paused=!!c.paused;
  $('state').textContent=paused?'Paused':'Running';$('state').className='state '+(paused?'paused':'running');
  $('since').textContent=paused&&c.since?'since '+c.since.replace('T',' ').slice(0,16):'';
  $('pause').disabled=paused;$('resume').disabled=!paused;
  const r=s.runs||[],n=st=>r.filter(x=>x.status===st).length;
  const k=$('kpis');k.replaceChildren();
  for(const [label,val] of [['completed',n('completed')],['failed',n('failed')],['running',n('running')],['queued',n('queued')],
      ['GPU busy',s.gpu&&s.gpu.util_pct!=null?Math.round(s.gpu.util_pct)+'%':'–'],['GPU memory',s.gpu&&s.gpu.memory_GB!=null?s.gpu.memory_GB.toFixed(1)+' GB':'–']]){
    const d=document.createElement('div');d.className='kpi';const b=document.createElement('b');b.textContent=val;
    const sp=document.createElement('span');sp.textContent=label;d.append(b,sp);k.appendChild(d)}
  const run=$('running');run.replaceChildren();
  for(const x of r.filter(x=>x.status==='running')){const tr=document.createElement('tr');cell(tr,x.run);cell(tr,x.device);
    const td=cell(tr,'');const p=document.createElement('span');p.className='prog';const i=document.createElement('i');
    i.style.width=Math.min(100,100*(x.step||0)/x.steps)+'%';p.appendChild(i);td.append(p,document.createTextNode(((x.step||0)/1000).toFixed(0)+'k / '+(x.steps/1000)+'k'));
    cell(tr,x.horizon);cell(tr,x.loss!=null?x.loss.toFixed(3):null);cell(tr,x.hours!=null?x.hours.toFixed(1):null);run.appendChild(tr)}
  if(!run.children.length){const tr=document.createElement('tr');cell(tr,paused?'All runs paused':'Nothing running');run.appendChild(tr)}
  const done=$('done');done.replaceChildren();
  for(const x of r.filter(x=>x.status==='completed'||x.status==='failed')){const tr=document.createElement('tr');cell(tr,x.run);
    cell(tr,x.status,x.status==='failed'?'fail':'');cell(tr,x.test_k16_A!=null?x.test_k16_A.toFixed(3):null);
    cell(tr,x.force_cos!=null?x.force_cos.toFixed(3):null);cell(tr,x.energy_r2!=null?x.energy_r2.toFixed(3):null);
    cell(tr,x.mass_h);cell(tr,x.mass_o);for(const v of [x.c1,x.c2,x.c3]){const [t,cl]=mark(v);cell(tr,t,cl)}done.appendChild(tr)}
  $('msg').textContent='Updated '+s.time;
}
async function act(what){
  $('pause').disabled=$('resume').disabled=true;$('msg').textContent=(what==='pause'?'Pausing':'Resuming')+'…';
  try{const r=await fetch('/api/'+what,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    if(!r.ok)throw new Error(r.status)}catch(e){$('msg').textContent='Failed: '+e.message}
  load()}
$('pause').onclick=()=>act('pause');$('resume').onclick=()=>act('resume');
load();setInterval(load,15000);
</script></body></html>
"""


if __name__ == "__main__":
    print(f"Study control page: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
