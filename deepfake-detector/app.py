"""
Web demo: Explainable Deepfake / Synthetic Media Detector.

Run:  python app.py            (binds 0.0.0.0:$PORT, default 5000)
Page is fully self-contained (inline CSS/JS, no CDN) so it renders in any
sandboxed preview. The demo model is the lightweight forensic detector
(src/train_lightweight.py); the production deep pipeline (EfficientNet/ViT
+ Grad-CAM, src/train_deep.py) exposes the same interface contract:
probability + conformal prediction set + explanation heatmap.
"""
import json
import os
import sys

import cv2
from flask import Flask, jsonify, request, send_file

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from predictor import Predictor, bgr_to_data_uri, load_image_rgb  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

PREDICTOR = Predictor()
SYNTHETIC = os.path.join(ROOT, "data", "synthetic")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")

# Curated FaceForensics++ TEST-split frames (identities unseen in training):
# original vs manipulations of identity 227, plus a harder 953 case.
# Outcomes under the shipped FF++ model: REAL / FAKE / FAKE / UNCERTAIN.
SAMPLES = [
    {"name": "ffpp_s1__original_227.jpg", "label": "FF++ TEST frame \u2014 original video (real)"},
    {"name": "ffpp_s2__Deepfakes_227_169.jpg", "label": "FF++ TEST \u2014 Deepfakes manipulation, same identity"},
    {"name": "ffpp_s3__FaceSwap_227_169.jpg", "label": "FF++ TEST \u2014 FaceSwap manipulation, same identity"},
    {"name": "ffpp_s4__Deepfakes_953_974.jpg", "label": "FF++ TEST \u2014 Deepfakes, a harder case"},
]

with open(os.path.join(MODELS, "conformal.json")) as fh:
    CONFORMAL = json.load(fh)
try:
    with open(os.path.join(REPORTS, "metrics.json")) as fh:
        METRICS = json.load(fh)
except FileNotFoundError:
    METRICS = {}
try:
    with open(os.path.join(REPORTS, "ffpp_metrics.json")) as fh:
        FFPP_METRICS = json.load(fh)
except FileNotFoundError:
    FFPP_METRICS = {}


def run_prediction(img_bgr):
    r = PREDICTOR.predict(img_bgr, heatmap=True)
    crop = r.pop("_crop_bgr"); overlay = r.pop("_heatmap_bgr"); r.pop("_heatmap_raw", None)
    # original upload (downscaled) + face crop + heatmap overlay as data URIs
    small = img_bgr
    h, w = small.shape[:2]
    if max(h, w) > 512:
        s = 512 / max(h, w)
        small = cv2.resize(small, (int(w * s), int(h * s)))
    r["image_uri"] = bgr_to_data_uri(small)
    r["crop_uri"] = bgr_to_data_uri(crop)
    r["heatmap_uri"] = bgr_to_data_uri(overlay)
    return r


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/healthz")
def healthz():
    return jsonify(ok=True, model=PREDICTOR.model_name)


@app.route("/api/meta")
def meta():
    if PREDICTOR.model_name.startswith("ffpp") and FFPP_METRICS:
        cd = FFPP_METRICS.get("conformal", {}).get("test_frame_diagnostics", {})
        metrics = {
            "auc": FFPP_METRICS.get("test_video_level", {}).get("auc"),
            "coverage": cd.get("coverage"),
            "review_rate": cd.get("frac_both_review"),
            "mean_set_size": cd.get("mean_set_size"),
        }
    else:
        cd = METRICS.get("conformal", {}).get("diagnostics_oof", {})
        metrics = {
            "auc": (METRICS.get("candidates_oof_identity_heldout", {})
                    .get(PREDICTOR.model_name, {}).get("auc")),
            "coverage": cd.get("coverage"),
            "review_rate": cd.get("frac_both_review"),
            "mean_set_size": cd.get("mean_set_size"),
        }
    return jsonify({
        "model_name": PREDICTOR.model_name,
        "alpha": CONFORMAL["alpha"],
        "thresholds": {("REAL" if k in ("0", 0) else "FAKE"): round(float(v), 3)
                       for k, v in CONFORMAL["thresholds"].items()},
        "metrics": metrics,
        "samples": SAMPLES,
    })


@app.route("/api/sample/<name>")
def sample_image(name):
    if name not in {s["name"] for s in SAMPLES}:
        return jsonify(error="unknown sample"), 404
    return send_file(os.path.join(SYNTHETIC, name), mimetype="image/jpeg")


@app.route("/api/predict", methods=["POST"])
def predict_upload():
    f = request.files.get("image")
    if f is None or f.filename == "":
        return jsonify(error="no image uploaded"), 400
    try:
        img = load_image_rgb(f.read())
    except Exception as e:
        return jsonify(error=f"could not decode image: {e}"), 400
    return jsonify(run_prediction(img))


@app.route("/api/predict_sample", methods=["POST"])
def predict_sample():
    name = (request.get_json(silent=True) or {}).get("name", "")
    if name not in {s["name"] for s in SAMPLES}:
        return jsonify(error="unknown sample"), 404
    img = cv2.imread(os.path.join(SYNTHETIC, name))
    return jsonify(run_prediction(img))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Explainable Deepfake Detector — CAIR × Reagvis Labs prototype</title>
<style>
  :root{--bg:#0b0f17;--panel:#111827;--panel2:#1a2436;--line:#26334d;--txt:#e8eef7;
        --mut:#93a4bd;--real:#2fbf71;--fake:#ef4b5b;--warn:#f5a524;--acc:#4f8cff}
  *{box-sizing:border-box} body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;
    background:var(--bg);color:var(--txt)}
  header{padding:22px 28px 8px} h1{margin:0;font-size:24px}
  .sub{color:var(--mut);margin-top:4px;max-width:980px}
  .badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
  .badge{background:var(--panel2);border:1px solid var(--line);border-radius:999px;
    padding:4px 12px;font-size:12.5px;color:var(--mut)}
  .badge b{color:var(--txt)}
  main{display:grid;grid-template-columns:400px 1fr;gap:18px;padding:18px 28px 28px;align-items:start}
  @media(max-width:900px){main{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}
  h2{font-size:16px;margin:0 0 10px} h3{font-size:13.5px;margin:16px 0 8px;color:var(--mut);
    text-transform:uppercase;letter-spacing:.06em}
  #drop{border:2px dashed var(--line);border-radius:12px;padding:26px;text-align:center;
    cursor:pointer;color:var(--mut)} #drop:hover,#drop.over{border-color:var(--acc);color:var(--txt)}
  button{background:var(--acc);color:#fff;border:0;border-radius:9px;padding:9px 14px;
    font-size:14px;cursor:pointer} button:disabled{opacity:.5;cursor:wait}
  .samples{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
  .sample{text-align:left;background:var(--panel2);border:1px solid var(--line);color:var(--txt);
    padding:8px;border-radius:10px} .sample img{width:100%;height:92px;object-fit:cover;border-radius:6px;display:block}
  .sample span{font-size:12px;color:var(--mut);display:block;margin-top:6px}
  .sample:hover{border-color:var(--acc)}
  #empty{color:var(--mut);border:1px dashed var(--line);border-radius:12px;padding:44px;text-align:center}
  .verdict{border-radius:12px;padding:16px;text-align:center;margin-bottom:14px}
  .verdict .big{font-size:26px;font-weight:800;letter-spacing:.03em}
  .verdict .small{color:var(--mut);font-size:13.5px;margin-top:2px}
  .v-real{background:#0e2b1d;border:1px solid var(--real)} .v-real .big{color:var(--real)}
  .v-fake{background:#2e1218;border:1px solid var(--fake)} .v-fake .big{color:var(--fake)}
  .v-warn{background:#2e2308;border:1px solid var(--warn)} .v-warn .big{color:var(--warn)}
  .barwrap{position:relative;height:18px;border-radius:9px;overflow:hidden;display:flex;margin:6px 0 4px}
  .barwrap .r{background:var(--real)} .barwrap .f{background:var(--fake)}
  .tick{position:absolute;top:-2px;width:2px;height:22px;background:#fff;opacity:.85}
  .barlabels{display:flex;justify-content:space-between;font-size:12px;color:var(--mut)}
  .imgs{display:grid;grid-template-columns:1fr 1fr;gap:12px}
  .imgs figure{margin:0} .imgs img{width:100%;border-radius:10px;border:1px solid var(--line);display:block}
  figcaption{font-size:12.5px;color:var(--mut);margin-top:6px;text-align:center}
  table{width:100%;border-collapse:collapse;font-size:13.5px}
  td{padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:middle}
  .zbar{position:relative;height:10px;background:var(--panel2);border-radius:5px;min-width:110px}
  .zbar i{position:absolute;left:50%;top:0;height:10px;border-radius:5px}
  .zbar .zero{position:absolute;left:50%;top:-2px;width:1px;height:14px;background:var(--mut)}
  .pos{background:var(--fake)} .neg{background:var(--acc)}
  .note{font-size:12.5px;color:var(--mut)} code{background:var(--panel2);padding:1px 6px;border-radius:5px}
  .warnbox{background:#2e2308;border:1px solid var(--warn);border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:13.5px}
  #loading{display:none;text-align:center;color:var(--mut);padding:22px}
  .spin{width:34px;height:34px;border:3px solid var(--line);border-top-color:var(--acc);
    border-radius:50%;margin:0 auto 10px;animation:sp 0.9s linear infinite}
  @keyframes sp{to{transform:rotate(360deg)}}
  footer{padding:0 28px 26px;color:var(--mut);font-size:12.5px;max-width:1100px}
</style></head><body>
<header>
  <h1>Explainable Deepfake / Synthetic Media Detector</h1>
  <div class="sub">Not just <b>Real vs Fake</b> — a <b>where</b> (occlusion heatmap),
  <b>why</b> (forensic-cue anomalies) and <b>how sure</b> (conformal prediction set
  with a coverage guarantee; borderline cases are routed to a human analyst
  instead of being guessed). Prototype tuned for CAIR + Reagvis Labs
  (digital forensics / KYC / BFSI).</div>
  <div class="badges" id="badges"></div>
</header>
<main>
  <section class="card">
    <h2>1 · Add an image</h2>
    <div id="drop">Drop a face image here, or click to browse<br>
      <span class="note">JPG / PNG — analysed locally by this demo server</span></div>
    <input type="file" id="file" accept="image/*" hidden>
    <h3>Or try held-out FaceForensics++ test frames</h3>
    <div class="samples" id="samples"></div>
    <p class="note">These are frames from the official FaceForensics++ <b>test</b> split —
    identities this model never trained on. The first three share one identity
    (original + two manipulations). Uploaded photos are the real test — the
    conformal set will tell you when the model is out of its depth.</p>
    <h3>How to read the score bar</h3>
    <p class="note">White ticks are the conformal thresholds. Left of the first tick →
    confident <b>REAL</b>; right of the second → confident <b>FAKE</b>; between them
    the honest answer is <b>“could be either — send to a human”</b>. That width is
    the model's ignorance made visible, with a 90% coverage guarantee.</p>
  </section>
  <section class="card">
    <h2>2 · Verdict, evidence &amp; uncertainty</h2>
    <div id="loading"><div class="spin"></div>Extracting forensic cues and probing
      every face region (occlusion heatmap)…</div>
    <div id="empty">Upload an image or pick a sample.<br>You'll get a verdict <i>with
      a prediction set</i>, a heatmap of the regions driving it, and the specific
      forensic cues that look anomalous.</div>
    <div id="result" hidden>
      <div class="warnbox" id="noface" hidden>⚠ No frontal face was detected — features were
        computed on the centre crop. Treat this result with extra caution.</div>
      <div class="verdict" id="verdict"><div class="big" id="verdictBig"></div>
        <div class="small" id="verdictSmall"></div></div>
      <div class="barwrap" id="barwrap"><div class="r" id="barR"></div><div class="f" id="barF"></div>
        <div class="tick" id="tickF"></div><div class="tick" id="tickR"></div></div>
      <div class="barlabels"><span id="labR"></span><span id="labF"></span></div>
      <h3>Where the model is looking — occlusion sensitivity</h3>
      <div class="imgs">
        <figure><img id="imgCrop" alt="Face crop"><figcaption>Face crop analysed</figcaption></figure>
        <figure><img id="imgHeat" alt="Heatmap"><figcaption>Hotter = blurring this region most reduces the FAKE score (region drives the verdict)</figcaption></figure>
      </div>
      <h3>Why — most anomalous forensic cues (vs. real-image reference)</h3>
      <table id="anom"></table>
      <p class="note">Bars show how many standard deviations (z) each cue sits from the
      real-image mean: <span style="color:var(--fake)">red</span> = in the
      “manipulated” direction for that cue, <span style="color:var(--acc)">blue</span> = in the
      real direction. The deep backbone replaces this table with per-feature
      attributions (SHAP) and Grad-CAM — same contract.</p>
    </div>
  </section>
</main>
<footer>
  <b>Honest scope:</b> this live demo now runs a forensic-feature model trained on a
  <b>real FaceForensics++ (c23) subset</b> with official identity-disjoint splits
  (<code>src/fetch_ffpp_subset.py</code>, <code>src/evaluate_ffpp.py</code>):
  held-out test <b>video-level AUC ≈ 0.68</b>, conformal coverage 91.2% at a 90% target,
  and ≈78% of frames routed to human review — hand-crafted cues are weak on real
  generators, and the conformal layer says so instead of faking confidence.
  The proxy-manipulation model remains in the repo as an ablation
  (<code>models/proxy_*</code>; zero-shot on FF++ it scored AUC ≈ 0.56).
  The production deep path (EfficientNet/ViT + Grad-CAM, <code>src/train_deep.py</code>)
  is the next step to shrink that review rate. Heatmap here is occlusion
  sensitivity — the model-agnostic analogue of Grad-CAM for this classifier family.
</footer>
<script>
const $=id=>document.getElementById(id);
let META=null;
fetch('/api/meta').then(r=>r.json()).then(m=>{META=m;
  const b=$('badges'); const mk=(k,v)=>{const s=document.createElement('span');s.className='badge';
    s.innerHTML=k+' <b>'+v+'</b>';b.appendChild(s)};
  mk('demo model',m.model_name); mk('coverage guarantee',Math.round((1-m.alpha)*100)+'%');
  if(m.metrics.auc) mk('identity-held-out AUC',m.metrics.auc.toFixed(2));
  if(m.metrics.review_rate!=null) mk('routed to human review',Math.round(m.metrics.review_rate*100)+'%');
  const sc=$('samples');
  m.samples.forEach(s=>{const btn=document.createElement('button');btn.className='sample';
    btn.innerHTML='<img src="/api/sample/'+s.name+'" alt=""><span>'+s.label+'</span>';
    btn.onclick=()=>predictSample(s.name,btn);sc.appendChild(btn)});
});
function showLoading(on){$('loading').style.display=on?'block':'none';
  $('empty').style.display=on?'none':($('result').hidden?'block':'none')}
function render(r){
  $('empty').style.display='none'; $('loading').style.display='none'; $('result').hidden=false;
  $('noface').hidden=r.face_found;
  const c=r.conformal, v=$('verdict');
  v.className='verdict '+(c.action==='human_review'?'v-warn':(c.verdict==='FAKE'?'v-fake':'v-real'));
  $('verdictBig').textContent = c.action==='human_review' ? 'UNCERTAIN — HUMAN REVIEW'
    : (c.verdict==='FAKE' ? 'SYNTHETIC / MANIPULATED' : 'AUTHENTIC (REAL)');
  $('verdictSmall').textContent = 'Conformal prediction set { '+c.set.join(', ')+' } · '
    + Math.round(c.coverage_target*100)+'% coverage guarantee · P(fake)='
    + Math.round(r.p_fake*100)+'% · model: '+r.model;
  $('barR').style.width=(r.p_real*100)+'%'; $('barF').style.width=(r.p_fake*100)+'%';
  const thrF=META.thresholds.FAKE, thrR=META.thresholds.REAL;
  $('tickF').style.left=(thrF*100)+'%'; $('tickR').style.left=((1-thrR)*100)+'%';
  $('labR').textContent='P(real) '+Math.round(r.p_real*100)+'%';
  $('labF').textContent='P(fake) '+Math.round(r.p_fake*100)+'%';
  $('imgCrop').src=r.crop_uri; $('imgHeat').src=r.heatmap_uri;
  const t=$('anom'); t.innerHTML='';
  const maxZ=Math.max(5,...r.top_anomalies.map(a=>Math.abs(a.z_vs_real)));
  r.top_anomalies.forEach(a=>{
    const pct=Math.min(50,Math.abs(a.z_vs_real)/maxZ*50);
    const tr=document.createElement('tr');
    tr.innerHTML='<td style="width:46%">'+a.label+'</td><td style="width:16%">'+a.value+'</td>'+
      '<td><div class="zbar"><span class="zero"></span><i class="'+(a.z_vs_real>=0?'pos':'neg')+
      '" style="width:'+pct+'%;'+(a.z_vs_real>=0?'left:50%':'right:50%')+'"></i></div></td>'+
      '<td style="width:10%">z '+a.z_vs_real+'</td>';
    t.appendChild(tr)});
}
async function predictSample(name,btn){
  showLoading(true);
  const r=await fetch('/api/predict_sample',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name})}).then(x=>x.json());
  if(r.error){alert(r.error);showLoading(false);return}
  render(r);
}
async function predictFile(file){
  showLoading(true);
  const fd=new FormData(); fd.append('image',file);
  const r=await fetch('/api/predict',{method:'POST',body:fd}).then(x=>x.json());
  if(r.error){alert(r.error);showLoading(false);return}
  render(r);
}
const drop=$('drop'), fileIn=$('file');
drop.onclick=()=>fileIn.click();
fileIn.onchange=()=>{if(fileIn.files[0])predictFile(fileIn.files[0])};
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>{const f=ev.dataTransfer.files[0];if(f)predictFile(f)});
</script></body></html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
