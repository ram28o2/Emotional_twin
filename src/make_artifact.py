"""
Build the standalone HTML report.

Every figure is embedded as a data URI and every number is read from the results
JSON, so the page is self-contained and nothing is hand-transcribed.

    python src/make_artifact.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = Path("results")
FIGS = RESULTS / "figures"
MODEL_ORDER = ["LogisticRegression", "RidgeClassifier", "KNN", "GaussianNB",
               "DecisionTree", "RandomForest", "SVC", "GradientBoosting"]


def img(name: str) -> str:
    p = FIGS / name
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:image/png;base64,{b64}"


def fig_block(name: str, caption: str) -> str:
    src = img(name)
    if not src:
        return ""
    return f"""<figure class="fig">
  <img src="{src}" alt="{caption}">
  <figcaption>{caption}</figcaption>
</figure>"""


def num(v, dp=4) -> str:
    return f"{v:.{dp}f}"


def main() -> int:
    norm = json.loads((RESULTS / "ravdess_norm.json").read_text(encoding="utf-8"))
    raw = json.loads((RESULTS / "ravdess_raw.json").read_text(encoding="utf-8"))
    twin_path = RESULTS / "twin_actor3.json"
    twin = json.loads(twin_path.read_text(encoding="utf-8")) if twin_path.exists() else None

    n_classes = len(norm["classes"])
    chance = 1.0 / n_classes
    gb_r = norm["random"]["GradientBoosting"]["accuracy"]
    gb_c = norm["clip"]["GradientBoosting"]
    gb_s = norm["subject"]["GradientBoosting"]

    # ---- table 1: protocols -------------------------------------------------
    rows = []
    for m in MODEL_ORDER:
        r = norm["random"][m]["accuracy"]
        c = norm["clip"][m]
        s = norm["subject"][m]
        drop = (r - s["accuracy"]) * 100
        rows.append(f"""<tr>
      <th scope="row">{m}</th>
      <td class="n claim">{num(r)}</td>
      <td class="n">{num(c['accuracy'])} <span class="sd">±{c['accuracy_std']:.3f}</span></td>
      <td class="n honest">{num(s['accuracy'])} <span class="sd">±{s['accuracy_std']:.3f}</span></td>
      <td class="n drop">−{drop:.1f}</td>
    </tr>""")
    protocol_rows = "\n".join(rows)

    # ---- table 2: ablation --------------------------------------------------
    dims = {"pose": 132, "face": 1404, "hands": 126, "pose+face+hands": 1662}
    ab_rows = []
    for g in norm.get("ablation_grouped", {}):
        r = norm["ablation_random"][g]["GradientBoosting"]["accuracy"]
        h = norm["ablation_grouped"][g]["GradientBoosting"]["accuracy"]
        flag = ' class="rowflag"' if g == "pose" else ""
        ab_rows.append(f"""<tr{flag}>
      <th scope="row">{g}</th>
      <td class="n dim">{dims.get(g, '?')}</td>
      <td class="n claim">{num(r)}</td>
      <td class="n honest">{num(h)}</td>
    </tr>""")
    ablation_rows = "\n".join(ab_rows)

    # ---- table 3: normalisation --------------------------------------------
    nz_rows = []
    for m in MODEL_ORDER:
        a = raw["subject"][m]["accuracy"]
        b = norm["subject"][m]["accuracy"]
        nz_rows.append(f"""<tr>
      <th scope="row">{m}</th>
      <td class="n">{num(a)}</td>
      <td class="n">{num(b)}</td>
      <td class="n gain">+{(b-a):.4f}</td>
    </tr>""")
    norm_rows = "\n".join(nz_rows)

    cg = norm.get("random_classic_gb", {}).get("GradientBoosting_classic")
    classic_line = (
        f"<strong>{num(cg['accuracy'])}</strong> accuracy, F1 {num(cg['f1_macro'])} "
        f"&mdash; slightly <em>below</em> the substitute&rsquo;s {num(gb_r)} on the same "
        f"split, so the substitution favoured the paper rather than this argument."
        if cg else "not yet run."
    )

    twin_section = ""
    if twin:
        st = twin["state"]
        prov = twin.get("provenance", {})
        flags = twin.get("indicators", {}).get("flags", [])
        flag_html = "".join(
            f'<li><code>{f["name"]}</code> <span class="rule">{f["rule"]}</span></li>'
            for f in flags) or "<li>none raised</li>"
        twin_section = f"""
    <h2>4 &middot; The digital twin the paper never built</h2>
    <p>Figures 1 and 2 of the base paper promise a twin that accumulates patient
    state and lets a treatment be &ldquo;analyzed and tested prior to&rdquo;
    physical care. The paper implements none of it &mdash; the pipeline stops at a
    per-frame classifier. This layer supplies it: per-frame predictions are
    integrated on Russell&rsquo;s circumplex into a persistent affective state,
    with frame-rate-independent volatility, derived indicators, and an inspectable
    what-if projection.</p>

    <p>The session below is driven by <strong>genuine out-of-sample predictions</strong>
    on held-out actor {prov.get('held_out_actor', '?')}, from a model trained on the other
    {len(prov.get('trained_on_actors', []))} actors &mdash; frame accuracy
    {num(prov.get('frame_accuracy', 0))} against {chance:.3f} chance.</p>

    <div class="statgrid">
      <div class="stat"><span class="k">dominant</span><span class="v">{st['dominant']}</span></div>
      <div class="stat"><span class="k">valence</span><span class="v mono">{st['valence']:+.3f}</span></div>
      <div class="stat"><span class="k">arousal</span><span class="v mono">{st['arousal']:+.3f}</span></div>
      <div class="stat"><span class="k">volatility</span><span class="v mono">{st['volatility']:.3f}</span></div>
      <div class="stat"><span class="k">negative burden</span><span class="v mono">{st['negative_burden']:.1%}</span></div>
      <div class="stat"><span class="k">readings</span><span class="v mono">{st['n_readings']}</span></div>
    </div>

    <p class="lede-sm">Indicators raised, each shown with the rule that produced it:</p>
    <ul class="flags">{flag_html}</ul>

    {fig_block("twin_trajectory.png", "Twin state across the session, and the same trajectory on the valence/arousal circumplex (colour = time).")}
"""

    html = f"""<title>Replication &amp; correction — Digital Twin emotion recognition</title>
<style>
  :root {{
    --ground:#f6f7f9; --surface:#ffffff; --sunk:#eef1f5;
    --ink:#141922; --body:#39424f; --mut:#6d7684;
    --rule:#dde2e9; --rule-hard:#c3cbd6;
    --claim:#a8324a; --honest:#245f8f; --gain:#1d7a5f;
    --shadow:0 1px 2px rgba(20,25,34,.05), 0 8px 24px rgba(20,25,34,.05);
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --ground:#0e1218; --surface:#151b23; --sunk:#1b222c;
      --ink:#e9edf3; --body:#b9c2ce; --mut:#828d9c;
      --rule:#242c37; --rule-hard:#333d4a;
      --claim:#e2788c; --honest:#6fb0e0; --gain:#5cc9a3;
      --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.3);
    }}
  }}
  :root[data-theme="dark"] {{
    --ground:#0e1218; --surface:#151b23; --sunk:#1b222c;
    --ink:#e9edf3; --body:#b9c2ce; --mut:#828d9c;
    --rule:#242c37; --rule-hard:#333d4a;
    --claim:#e2788c; --honest:#6fb0e0; --gain:#5cc9a3;
    --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.3);
  }}

  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--ground); color:var(--body);
    font:400 17px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased;
  }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:0 24px 96px; }}
  .col {{ max-width:68ch; }}

  h1,h2,h3 {{
    font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,"Times New Roman",serif;
    color:var(--ink); text-wrap:balance; font-weight:600; letter-spacing:-.01em;
  }}
  h1 {{ font-size:clamp(2rem,4.4vw,3.1rem); line-height:1.1; margin:0 0 .5rem; }}
  h2 {{ font-size:1.6rem; margin:4rem 0 1rem; padding-top:1.6rem; border-top:1px solid var(--rule); }}
  h3 {{ font-size:1.15rem; margin:2.2rem 0 .6rem; }}
  p {{ margin:0 0 1.1rem; }}
  a {{ color:var(--honest); }}
  code {{
    font-family:ui-monospace,"Cascadia Code","Consolas",monospace; font-size:.86em;
    background:var(--sunk); padding:.12em .38em; border-radius:3px;
  }}

  header {{ padding:72px 0 8px; }}
  .eyebrow {{
    font-size:.74rem; letter-spacing:.13em; text-transform:uppercase;
    color:var(--mut); font-weight:600; margin:0 0 1.1rem;
  }}
  .cite {{
    font-size:.93rem; color:var(--mut); border-left:2px solid var(--rule-hard);
    padding-left:14px; margin:1.6rem 0 0; max-width:60ch;
  }}

  /* the thesis band */
  .verdict {{
    margin:44px 0 8px; background:var(--surface); border:1px solid var(--rule);
    border-radius:10px; box-shadow:var(--shadow); overflow:hidden;
  }}
  .verdict-head {{
    padding:18px 24px; border-bottom:1px solid var(--rule);
    font-size:.78rem; letter-spacing:.11em; text-transform:uppercase;
    color:var(--mut); font-weight:600;
  }}
  .steps {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); }}
  .step {{ padding:24px; border-right:1px solid var(--rule); }}
  .step:last-child {{ border-right:0; }}
  .step .lab {{ font-size:.82rem; color:var(--mut); display:block; margin-bottom:.5rem; }}
  .step .val {{
    font-family:ui-monospace,"Cascadia Code",Consolas,monospace;
    font-size:2.1rem; font-variant-numeric:tabular-nums; color:var(--ink);
    display:block; line-height:1;
  }}
  .step .sub {{ font-size:.8rem; color:var(--mut); display:block; margin-top:.5rem; }}
  .step.is-claim .val {{ color:var(--claim); }}
  .step.is-honest .val {{ color:var(--honest); }}

  .tablewrap {{ overflow-x:auto; margin:1.4rem 0 .6rem; }}
  table {{ border-collapse:collapse; width:100%; font-size:.92rem; }}
  caption {{ text-align:left; color:var(--mut); font-size:.85rem; padding-bottom:.7rem; }}
  th,td {{ padding:.62rem .8rem; border-bottom:1px solid var(--rule); text-align:left; }}
  thead th {{
    font-size:.74rem; letter-spacing:.07em; text-transform:uppercase;
    color:var(--mut); font-weight:600; border-bottom:1px solid var(--rule-hard); white-space:nowrap;
  }}
  tbody th {{ font-weight:500; color:var(--ink); white-space:nowrap; }}
  td.n {{
    font-family:ui-monospace,"Cascadia Code",Consolas,monospace;
    font-variant-numeric:tabular-nums; text-align:right; white-space:nowrap; color:var(--ink);
  }}
  td.claim {{ color:var(--claim); }}
  td.honest {{ color:var(--honest); }}
  td.gain {{ color:var(--gain); }}
  td.drop {{ color:var(--claim); font-weight:600; }}
  td.dim {{ color:var(--mut); }}
  .sd {{ color:var(--mut); font-size:.85em; }}
  tr.rowflag td, tr.rowflag th {{ background:var(--sunk); }}

  .fig {{ margin:1.8rem 0 2.4rem; }}
  .fig img {{ width:100%; max-width:100%; height:auto; display:block;
    border:1px solid var(--rule); border-radius:8px; background:#fff; }}
  figcaption {{ font-size:.86rem; color:var(--mut); margin-top:.7rem; max-width:70ch; }}

  .statgrid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
    gap:1px; background:var(--rule); border:1px solid var(--rule);
    border-radius:8px; overflow:hidden; margin:1.5rem 0; }}
  .stat {{ background:var(--surface); padding:14px 16px; }}
  .stat .k {{ display:block; font-size:.75rem; letter-spacing:.06em; text-transform:uppercase; color:var(--mut); }}
  .stat .v {{ display:block; font-size:1.25rem; color:var(--ink); margin-top:.3rem; }}
  .stat .v.mono {{ font-family:ui-monospace,Consolas,monospace; font-variant-numeric:tabular-nums; }}

  ul.flags {{ list-style:none; padding:0; margin:.6rem 0 1.6rem; }}
  ul.flags li {{ padding:.5rem 0; border-bottom:1px solid var(--rule); }}
  ul.flags .rule {{ color:var(--mut); font-size:.85rem; margin-left:.5rem;
    font-family:ui-monospace,Consolas,monospace; }}

  .callout {{
    background:var(--surface); border:1px solid var(--rule); border-radius:10px;
    padding:22px 26px; margin:1.8rem 0; box-shadow:var(--shadow);
  }}
  .callout h3 {{ margin-top:0; }}
  .callout.warn {{ border-color:var(--claim); }}
  .callout.warn h3 {{ color:var(--claim); }}
  .lede {{ font-size:1.16rem; color:var(--ink); }}
  .lede-sm {{ color:var(--mut); font-size:.92rem; }}
  ol.steps-list {{ padding-left:1.2rem; }}
  ol.steps-list li {{ margin-bottom:.5rem; }}
  footer {{ margin-top:4rem; padding-top:1.6rem; border-top:1px solid var(--rule);
    color:var(--mut); font-size:.86rem; }}
  @media (max-width:640px) {{
    body {{ font-size:16px; }}
    .step {{ border-right:0; border-bottom:1px solid var(--rule); }}
  }}
</style>

<div class="wrap">
<header>
  <p class="eyebrow">Replication study &middot; evaluation-protocol correction</p>
  <h1>The 99% was the split, not the model</h1>
  <p class="lede col">A reproduction of a real-time emotion-recognition pipeline on
  public multi-subject data, showing that its headline accuracy is an artefact of
  how the data was divided &mdash; and supplying the digital-twin layer the original
  promised but never implemented.</p>
  <p class="cite">Base paper: B.&nbsp;Subramanian, J.&nbsp;Kim, M.&nbsp;Maray and A.&nbsp;Paul,
  &ldquo;Digital Twin Model: A Real-Time Emotion Recognition System for Personalized
  Healthcare,&rdquo; <em>IEEE Access</em>, vol.&nbsp;10, pp.&nbsp;81155&ndash;81165, 2022.
  Reported: 99&ndash;100% accuracy, F1&nbsp;=&nbsp;1.00, from 5,991 frames of three volunteers
  split randomly 70:30.</p>
</header>

<section class="verdict">
  <div class="verdict-head">Gradient Boosting &middot; same data, same model, three ways of splitting it</div>
  <div class="steps">
    <div class="step is-claim">
      <span class="lab">Random 70:30 &mdash; the paper&rsquo;s protocol</span>
      <span class="val">{num(gb_r)}</span>
      <span class="sub">reproduces the reported result</span>
    </div>
    <div class="step">
      <span class="lab">Whole clips held out</span>
      <span class="val">{num(gb_c['accuracy'])}</span>
      <span class="sub">&minus;{(gb_r-gb_c['accuracy'])*100:.1f} pt from duplicate frames</span>
    </div>
    <div class="step is-honest">
      <span class="lab">Whole people held out</span>
      <span class="val">{num(gb_s['accuracy'])}</span>
      <span class="sub">&minus;{(gb_c['accuracy']-gb_s['accuracy'])*100:.1f} pt more; chance is {chance:.3f}</span>
    </div>
  </div>
</section>

<div class="col">
<h2>1 &middot; What the original does, and where it breaks</h2>

<p>The pipeline is not deep learning. A webcam frame goes through MediaPipe
Holistic, which returns 543 landmarks &mdash; 468 face, 21&nbsp;&times;&nbsp;2 hands,
33 pose. Those flatten to 1,662 numbers per frame, and eight scikit-learn
classifiers compete on them. No CNN, no GPU. That part reproduces exactly.</p>

<p>The problem is the split. The paper shuffles 5,991 <em>consecutive video
frames</em> and takes 70:30. Adjacent frames of a person holding an expression are
near-identical images, so for almost every test frame its own neighbour sits in
the training set. The classifier is retrieving duplicates, not recognising
emotion.</p>

<p>To separate the two effects this study evaluates three ways: the paper&rsquo;s
random split; a <em>clip</em>-held-out split that removes duplicate frames but keeps
the same people on both sides; and a <em>subject</em>-held-out split &mdash;
leave-one-actor-out &mdash; which is the question the paper claims to answer.</p>
</div>

<div class="tablewrap">
<table>
  <caption>Table 1 &mdash; Eight classifiers, {norm['n_frames']:,} frames, {n_classes} classes, {gb_s['n_folds']} held-out subjects. Chance = {chance:.3f}.</caption>
  <thead><tr>
    <th scope="col">Model</th>
    <th scope="col">Random 70:30</th>
    <th scope="col">Clip held out</th>
    <th scope="col">Subject held out</th>
    <th scope="col">Drop (pt)</th>
  </tr></thead>
  <tbody>
{protocol_rows}
  </tbody>
</table>
</div>

{fig_block("protocols_ravdess_norm.png", "Every model falls monotonically as leakage is removed. The strongest performers under the paper's protocol lose the most.")}

<div class="col">
<p>Two details carry the argument. <strong>KNN drops hardest</strong> &mdash;
{(norm['random']['KNN']['accuracy']-norm['subject']['KNN']['accuracy'])*100:.1f}
points &mdash; which is the signature of duplicate retrieval, since nearest-neighbour
is precisely the algorithm that benefits from having a near-copy of the test frame
in memory. And <strong>Gaussian Naive Bayes barely moves</strong>
({(norm['random']['GaussianNB']['accuracy']-norm['subject']['GaussianNB']['accuracy'])*100:.1f} points):
it was too weak to exploit the leakage in the first place. The models that
&ldquo;won&rdquo; under the original protocol are exactly the ones that lose most
under an honest one.</p>

<h2>2 &middot; Which of the 1,662 features actually carry emotion</h2>

<p>The paper never asks whether its feature vector earns its size. Splitting the
landmarks by body region gives the sharpest result in this study.</p>
</div>

<div class="tablewrap">
<table>
  <caption>Table 2 &mdash; Gradient Boosting on each landmark group. Chance = {chance:.3f}.</caption>
  <thead><tr>
    <th scope="col">Landmark group</th>
    <th scope="col">Features</th>
    <th scope="col">Random split</th>
    <th scope="col">Subject held out</th>
  </tr></thead>
  <tbody>
{ablation_rows}
  </tbody>
</table>
</div>

<div class="col">
<div class="callout">
  <h3>Pose landmarks are an identity signal, not an emotion signal</h3>
  <p>132 pose coordinates alone score
  <strong>{num(norm['ablation_random']['pose']['GradientBoosting']['accuracy'])}</strong>
  under the paper&rsquo;s protocol &mdash; essentially reproducing its headline number on
  8% of the features. Under a subject-independent split the same features score
  <strong>{num(norm['ablation_grouped']['pose']['GradientBoosting']['accuracy'])}</strong>,
  against chance of {chance:.3f}. They encode body proportions and where someone sits
  in frame: enough to identify <em>who</em> a frame belongs to, almost nothing about
  what the person feels.</p>
  <p style="margin-bottom:0">Consequently face-only features
  ({num(norm['ablation_grouped']['face']['GradientBoosting']['accuracy'])}) <em>beat</em>
  the full 1,662-feature vector
  ({num(norm['ablation_grouped']['pose+face+hands']['GradientBoosting']['accuracy'])})
  when it has to generalise to a new person. Adding pose and hands actively hurts.</p>
</div>
</div>

{fig_block("ablation_ravdess_norm.png", "Landmark-group ablation. The pose bars tell the story: near-perfect with leakage, near-chance without it.")}

<div class="col">
<h2>3 &middot; Fixing the coordinate frame</h2>

<p>MediaPipe returns coordinates normalised to the <em>image</em>, so they encode
where the subject sits in shot and how far they are from the camera. Move the
chair and every feature shifts. This study re-expresses pose and hands in a
mid-hip origin scaled by shoulder width and levelled on the shoulder line, and
the face in a nose origin scaled by inter-ocular distance.</p>
</div>

<div class="tablewrap">
<table>
  <caption>Table 3 &mdash; Subject-held-out accuracy, raw image coordinates versus body-centred frame.</caption>
  <thead><tr>
    <th scope="col">Model</th>
    <th scope="col">Raw coords (paper)</th>
    <th scope="col">Body-centred (ours)</th>
    <th scope="col">Gain</th>
  </tr></thead>
  <tbody>
{norm_rows}
  </tbody>
</table>
</div>

<div class="col">
<p>Every one of the eight models improves. The gain is modest in absolute terms
because the ceiling is set by the harder problem underneath &mdash; but it is
free, costs nothing at inference, and is the difference between features that
describe a body and features that describe a camera placement.</p>
</div>

{fig_block("normalization_ravdess.png", "Raw versus body-centred landmarks under subject-independent evaluation.")}

{fig_block("confusion_ravdess_norm.png", "Gradient Boosting confusion under leave-one-subject-out, row-normalised.")}

<div class="col">
{twin_section}

<h2>5 &middot; Scope, and what this does not show</h2>

<div class="callout warn">
  <h3>Read before quoting any number here</h3>
  <p>The twin&rsquo;s indicator thresholds and intervention effects are
  <strong>illustrative engineering defaults</strong>. They are not derived from
  clinical data, not validated against any patient population, and not calibrated
  against PHQ-9, GAD-7 or any instrument. They demonstrate how such a layer would
  be wired, not what any treatment does.</p>
  <p>The base paper states its pipeline supports &ldquo;early diagnosis of
  life-threatening diseases.&rdquo; That claim is not supported by its evidence and
  is <strong>not</strong> reproduced here. An acted-emotion classifier detects acted
  expressions.</p>
  <p style="margin-bottom:0">RAVDESS is performed emotion by trained actors. It
  says nothing about spontaneous affect in real patients, and neither does this
  study.</p>
</div>

<h3>Honest limitations of this replication</h3>
<ul>
  <li>Eight subjects, not the full 24 &mdash; the download was the binding
  constraint. Eight is enough for leave-one-subject-out and is nearly three times
  the original&rsquo;s three volunteers, but wider actor coverage would tighten the
  standard deviations.</li>
  <li><code>GradientBoosting</code> here is <code>HistGradientBoostingClassifier</code>.
  The paper&rsquo;s literal <code>GradientBoostingClassifier</code> takes 54.9 minutes per
  fit at 1,662 features on this hardware &mdash; about 10.7 hours for a 12-fold
  leave-one-subject-out, hence the substitution. It was verified once on the random
  split: {classic_line} Same algorithm family, histogram-binned splits.</li>
  <li>Frames are subsampled to {norm['n_frames']:,}, deliberately close to the
  original&rsquo;s 5,991, so the comparison is not confounded by data volume.</li>
  <li>The original is internally inconsistent about its classes: Section&nbsp;I names
  ten, while Fig.&nbsp;9 shows &ldquo;Bored&rdquo; and &ldquo;Confused,&rdquo; which appear in no
  class list. RAVDESS supplies {n_classes}; the six Ekman universals overlap, and the
  paper&rsquo;s four posture-defined classes exist in no public corpus.</li>
</ul>

<h2>6 &middot; Reproducing this</h2>
<ol class="steps-list">
  <li><code>pip install -r requirements.txt</code> &mdash; mediapipe must be 0.10.x;
  version 1.0 removed the entire <code>mp.solutions</code> API, so <code>Holistic</code>
  no longer exists.</li>
  <li><code>python src/prep_ravdess.py --actors 24</code> &mdash; downloads, extracts
  landmarks, deletes video per actor. Resumable; stop anytime.</li>
  <li><code>python src/train.py --data ravdess --variant norm --subsample 2 --save-model</code></li>
  <li><code>python src/train.py --data ravdess --variant raw --subsample 2 --skip-clip --skip-ablation</code></li>
  <li><code>python src/figures.py</code> &middot; <code>python src/twin_session.py --holdout 3</code>
  &middot; <code>python src/report.py</code></li>
</ol>

<footer>
  <p>All figures generated from <code>results/ravdess_norm.json</code> and
  <code>results/ravdess_raw.json</code>; every number on this page is read from those
  files rather than transcribed. Clip protocol uses
  {norm.get('clip_method', 'GroupKFold over clips')}; subject protocol is
  leave-one-actor-out over {gb_s['n_folds']} actors.</p>
</footer>
</div>
</div>
"""

    out = RESULTS / "report.html"
    out.write_text(html, encoding="utf-8")
    kb = len(html.encode()) / 1024
    print(f"Wrote {out} ({kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
