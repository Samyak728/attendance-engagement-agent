"""Self-contained HTML report (charts embedded as base64 PNG, no external assets -> works offline)."""
import base64
import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template

from .agent import fmt_t

BLUE, ORANGE, GREY, RED, GREEN = "#2a6fdb", "#e07b00", "#8a94a6", "#c8372d", "#1f9d55"


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def chart_timeline(res):
    tl, cfg = res.timeline, res.cfg
    x = (tl.window_start + tl.window_end) / 120.0
    fig, ax = plt.subplots(figsize=(9, 3.4))
    if "speech_ratio" in tl.columns:
        ax.fill_between(x, tl.speech_ratio, color=GREY, alpha=0.18, label="Speech activity (audio)")
    ax.plot(x, tl.class_engagement, color=BLUE, lw=2.4, marker="o", ms=4, label="Class engagement (fused)")
    ax.axhline(cfg.high_level, color=GREEN, ls="--", lw=1, alpha=0.7)
    ax.axhline(cfg.low_level, color=RED, ls="--", lw=1, alpha=0.7)
    ax.text(x.iloc[-1], cfg.high_level + 0.01, "high", color=GREEN, fontsize=8, ha="right")
    ax.text(x.iloc[-1], cfg.low_level + 0.01, "low", color=RED, fontsize=8, ha="right")
    for s in res.suggestions:
        if s.category in ("attention_drop", "sustained_low", "long_monologue"):
            ax.axvspan(s.start_s / 60, s.end_s / 60, color=ORANGE, alpha=0.10)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Minutes into session")
    ax.set_ylabel("Score (0-1)")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    _style(ax)
    return _png(fig)


def chart_attendance(res):
    att = res.attendance[res.attendance.status != "Absent"]
    fig, ax = plt.subplots(figsize=(9, max(2.2, 0.32 * len(att) + 0.8)))
    col = {"Present": BLUE, "Late": ORANGE, "Partial": GREY}
    for i, (_, r) in enumerate(att.iterrows()):
        for a, b in r["runs"]:
            ax.barh(i, (b - a) / 60, left=a / 60, color=col.get(r.status, BLUE), height=0.6)
    ax.set_yticks(range(len(att)))
    ax.set_yticklabels(att["name"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Minutes into session")
    for k, c in col.items():
        ax.barh([], [], color=c, label=k)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    _style(ax)
    return _png(fig)


def chart_heatmap(res):
    sw = res.student_windows
    pv = sw.pivot(index="track_id", columns="window_start", values="score")
    names = {r.track_id: r["name"] for _, r in res.students.iterrows()}
    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.3 * len(pv) + 1)))
    im = ax.imshow(pv.values, aspect="auto", cmap="RdYlBu", vmin=0.2, vmax=1.0)
    ax.set_yticks(range(len(pv)))
    ax.set_yticklabels([names.get(i, f"Student {i}") for i in pv.index], fontsize=8)
    cols = [fmt_t(c) for c in pv.columns]
    step = max(1, len(cols) // 10)
    ax.set_xticks(range(0, len(cols), step))
    ax.set_xticklabels(cols[::step], fontsize=8)
    ax.set_xlabel("Session time (mm:ss)")
    fig.colorbar(im, ax=ax, fraction=0.025, label="Engagement")
    return _png(fig)


def chart_students(res):
    st = res.students.sort_values("avg_engagement")
    fig, ax = plt.subplots(figsize=(9, max(2.2, 0.3 * len(st) + 0.8)))
    colors = [RED if v < res.cfg.checkin_score else BLUE for v in st.avg_engagement]
    ax.barh(st["name"], st.avg_engagement, color=colors, height=0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average engagement")
    ax.tick_params(axis="y", labelsize=8)
    _style(ax)
    return _png(fig)


TEMPLATE = Template("""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Attendance & Engagement Report</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--ink:#1c2233;--mut:#5d667a;--line:#e3e6ef;--blue:#2a6fdb;--orange:#e07b00;--red:#c8372d;--green:#1f9d55}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px}.sub{color:var(--mut);margin:0 0 20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.k{font-size:26px;font-weight:700}.l{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;overflow:auto}
img{max-width:100%;height:auto;display:block;margin:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:600}
.s{border-left:4px solid var(--blue);background:var(--card);border:1px solid var(--line);border-left-width:4px;border-radius:8px;padding:10px 14px;margin:8px 0}
.s.important{border-left-color:var(--red)}.s.notice{border-left-color:var(--orange)}
.tag{font-size:11px;text-transform:uppercase;color:var(--mut);letter-spacing:.05em}.t{font-variant-numeric:tabular-nums;font-weight:600}
.note{color:var(--mut);font-size:13px}.pill{padding:1px 8px;border-radius:99px;font-size:12px;background:#eef2fb}
.Late{background:#fdf0dd}.Partial{background:#eceef3}.Absent{background:#fbe4e2}
</style></head><body><div class="wrap">
<h1>Multimodal Attendance &amp; Engagement Report</h1>
<p class="sub">Session length {{ dur }} · vision backend: {{ backend }} · audio {{ 'used' if audio else 'not available' }} · generated {{ now }}</p>
<div class="cards">
<div class="card"><div class="k">{{ s.students_confirmed }}</div><div class="l">Students confirmed</div></div>
<div class="card"><div class="k">{{ att_present }}</div><div class="l">Present on time</div></div>
<div class="card"><div class="k">{{ att_late }}</div><div class="l">Late / partial</div></div>
<div class="card"><div class="k">{{ eng }}</div><div class="l">Avg class engagement</div></div>
<div class="card"><div class="k">{{ s.false_positive_tracks_rejected }}</div><div class="l">False positives filtered</div></div>
</div>
<h2>Class engagement over time</h2><div class="panel"><img src="data:image/png;base64,{{ c_tl }}"></div>
<p class="note">Shaded bands mark periods the agent flagged. Engagement fuses head pose, movement and inactivity (per student) with audio activity (class).</p>
<h2>Teaching suggestions (decision support)</h2>
{% for g in sugg %}<div class="s {{ g.severity }}"><span class="tag">{{ g.category.replace('_',' ') }} · {{ g.severity }}</span> · <span class="t">{{ g.time }}</span><br><b>{{ g.observation }}</b><br>{{ g.suggestion }}</div>
{% else %}<p>No notable patterns detected.</p>{% endfor %}
<p class="note">Suggestions are assistive. The instructor decides what, if anything, to change.</p>
<h2>Attendance</h2><div class="panel"><img src="data:image/png;base64,{{ c_att }}"></div>
<div class="panel" style="margin-top:12px"><table><tr><th>Name</th><th>Status</th><th>First seen</th><th>Last seen</th><th>Present</th><th>Presence</th></tr>
{% for r in rows %}<tr><td>{{ r.name }}</td><td><span class="pill {{ r.status }}">{{ r.status }}</span></td><td>{{ r.first }}</td><td>{{ r.last }}</td><td>{{ r.present }}</td><td>{{ r.ratio }}</td></tr>{% endfor %}</table></div>
{% if c_heat %}<h2>Engagement by student and time</h2><div class="panel"><img src="data:image/png;base64,{{ c_heat }}"></div>
<h2>Student session analytics</h2><div class="panel"><img src="data:image/png;base64,{{ c_st }}"></div>
<div class="panel" style="margin-top:12px"><table><tr><th>Name</th><th>Avg engagement</th><th>Avg attention</th><th>Time looking away</th><th>Longest inactivity</th><th>Low windows</th><th>Level</th></tr>
{% for r in studs %}<tr><td>{{ r.name }}</td><td>{{ r.avg_engagement }}</td><td>{{ r.avg_attention }}</td><td>{{ r.away }}</td><td>{{ r.longest_inactivity_s }} s</td><td>{{ r.low_windows }}</td><td>{{ r.level }}</td></tr>{% endfor %}</table></div>{% endif %}
<h2>Privacy</h2><p class="note">Processed fully offline. No video frames, images or face embeddings are stored; students are anonymous track IDs unless the instructor supplies a roster. Engagement scores are behavioural indicators, not judgements about individuals.</p>
</div></body></html>""")


def _pct(v):
    return "n/a" if v is None or v != v else f"{v:.0%}"


def build_report(res, path):
    s = res.summary()
    att = res.attendance
    rows = [dict(name=r["name"], status=r.status,
                 first="-" if r.first_seen_s is None or r.first_seen_s != r.first_seen_s else fmt_t(r.first_seen_s),
                 last="-" if r.last_seen_s is None or r.last_seen_s != r.last_seen_s else fmt_t(r.last_seen_s),
                 present=fmt_t(r.present_s), ratio=f"{r.presence_ratio:.0%}") for _, r in att.iterrows()]
    have_students = len(res.students) > 0
    studs = []
    if have_students:
        for _, r in res.students.iterrows():
            studs.append(dict(name=r["name"], avg_engagement=f"{r.avg_engagement:.2f}",
                              avg_attention="n/a" if r.avg_attention is None or r.avg_attention != r.avg_attention else f"{r.avg_attention:.2f}",
                              away=_pct(r.pct_time_looking_away), longest_inactivity_s=int(r.longest_inactivity_s),
                              low_windows=r.low_windows, level=r.level))
    html = TEMPLATE.render(
        dur=fmt_t(res.t1 - res.t0), backend=res.backend, audio=res.audio is not None,
        now=datetime.now().strftime("%Y-%m-%d %H:%M"), s=type("S", (), s)(),
        att_present=s["attendance"].get("Present", 0),
        att_late=s["attendance"].get("Late", 0) + s["attendance"].get("Partial", 0),
        eng="n/a" if s["avg_class_engagement"] is None else f"{s['avg_class_engagement']:.2f}",
        c_tl=chart_timeline(res), c_att=chart_attendance(res),
        c_heat=chart_heatmap(res) if have_students else "", c_st=chart_students(res) if have_students else "",
        sugg=[g.to_dict() for g in res.suggestions], rows=rows, studs=studs)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
