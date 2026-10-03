"""Collections360 architecture diagram (A4 landscape) -> docs/architecture.png + docs/architecture.pdf.

Run from anywhere:
    uv run --with matplotlib python docs/architecture_src/draw.py

Everything is laid out in millimetres on a 297 x 210 canvas (y grows downwards). After drawing, the script measures
every text object and reports any text that leaves its box or overlaps another text, so a layout change that breaks
legibility is caught here and not by eye.

Layer status chips come from STATUS below: flip a layer to "built" when it lands.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- status (edit when a layer lands)
STATUS = {
    "L1": ("BUILT", "built"),
    "L2": ("BUILT", "built"),
    "L3": ("IN PROGRESS  Naman", "wip"),
    "L4": ("IN PROGRESS  Shardul", "wip"),
}

# ----------------------------------------------------------------------------- style
W, H = 297.0, 210.0
INK = "#1F2933"
MUTED = "#5B6675"
FLOW = "#4A5563"
FEEDBACK = "#9B1C1C"
AI_C = "#4F46E5"
HUMAN_C = "#D9480F"
BUILT_C = "#2F855A"
WIP_C = "#B7791F"
THEMES = {
    "L1": dict(ec="#2B6CB0", fc="#EBF3FB"),
    "L2": dict(ec="#1F8A63", fc="#E8F6EF"),
    "L3": dict(ec="#C27A12", fc="#FDF4E3"),
    "L4": dict(ec="#6D3FA6", fc="#F2ECF9"),
    "GOV": dict(ec="#455A64", fc="#ECEFF1"),
    "SRC": dict(ec="#8A94A0", fc="#F6F7F9"),
    "USR": dict(ec="#2D3748", fc="#FFFFFF"),
}
F_TITLE, F_BODY, F_FOOT, F_TAB, F_BADGE = 6.5, 5.6, 5.2, 6.6, 4.2
DASH = (0, (3.0, 1.6))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

NODES: dict[str, tuple[float, float, float, float]] = {}
FITS: list[tuple] = []  # (text artist, (x, y, w, h)) must stay inside the box
ALL_TEXTS: list = []
BADGES: list = []


def rbox(x, y, w, h, fc, ec, lw=0.6, ls="-", r=1.3, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, y, s, size=F_BODY, color=INK, weight="normal", style="normal", ha="center", va="top", z=5, rot=0, ls=1.28):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, fontstyle=style, ha=ha, va=va,
                zorder=z, rotation=rot, linespacing=ls)
    ALL_TEXTS.append(t)
    return t


def badge(x_right, y_center, label, color):
    """A small pill, right-aligned at x_right; returns its left edge (data units)."""
    t = ax.text(x_right, y_center, label, fontsize=F_BADGE, color="white", fontweight="bold", ha="right", va="center",
                zorder=7, bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6", fc=color, ec="white", lw=0.5))
    BADGES.append(t)
    fig.canvas.draw()
    bb = t.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return min(x0, x1)


def node(key, x, y, w, h, title, body=None, foot=None, theme="L1", badges=(), dashed=False, ec=None, fc="white",
         title_color=None, body_size=F_BODY, align="center"):
    th = THEMES[theme]
    rbox(x, y, w, h, fc=fc, ec=ec or th["ec"], lw=0.7 if not dashed else 0.8, ls=DASH if dashed else "-")
    NODES[key] = (x, y, w, h)
    cx = x + w / 2
    t_title = text(cx, y + 1.1, title, size=F_TITLE, weight="bold", color=title_color or INK)
    FITS.append((t_title, (x, y, w, h)))
    if body:
        t_body = text(cx, y + 4.15, body, size=body_size)
        FITS.append((t_body, (x, y, w, h)))
    if foot:
        t_foot = text(cx, y + h - 0.9, foot, size=F_FOOT, color=MUTED, style="italic", va="bottom")
        FITS.append((t_foot, (x, y, w, h)))
    xr = x + w - 1.2
    for lab, col in reversed(badges):  # rightmost first
        xr = badge(xr, y, lab, col) - 0.8
    return key


def layer_frame(key, x, y, w, h, label, sub=None, status=None, tab_dx=3.0):
    th = THEMES[key]
    rbox(x, y, w, h, fc=th["fc"], ec=th["ec"], lw=0.9, r=2.0, z=1)
    t = ax.text(x + tab_dx, y, label, fontsize=F_TAB, color="white", fontweight="bold", ha="left", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.7", fc=th["ec"], ec="white", lw=0.6))
    ALL_TEXTS.append(t)
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bb = t.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    xr = max(x0, x1) + 2.0
    if status:
        lab, kind = status
        col = BUILT_C if kind == "built" else WIP_C
        st = ax.text(xr, y, lab, fontsize=F_BADGE + 0.6, color="white", fontweight="bold", ha="left", va="center",
                     zorder=6, bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.6", fc=col, ec="white", lw=0.5))
        ALL_TEXTS.append(st)
        fig.canvas.draw()
        bb = st.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
        (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        xr = max(x0, x1) + 2.0
    if sub:
        text(xr, y + 2.7, sub, size=F_BODY, color=MUTED, style="italic", ha="left", va="center")
    return xr


# ----------------------------------------------------------------------------- arrows
def line(pts, color=FLOW, lw=0.7, dashed=False, z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=DASH if dashed else "-", solid_capstyle="butt", zorder=z)


def arrow(p0, p1, color=FLOW, lw=0.7, dashed=False, z=4, head=3.2):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head / 7:.2f},head_width={head / 14:.2f}", lw=lw,
                                color=color, ls=DASH if dashed else "-", shrinkA=0, shrinkB=0))


def path_arrow(pts, color=FLOW, lw=0.7, dashed=False):
    if len(pts) > 2:
        line(pts[:-1], color=color, lw=lw, dashed=dashed)
    arrow(pts[-2], pts[-1], color=color, lw=lw, dashed=dashed)
    if len(pts) > 2:
        line([pts[-2], pts[-1]], color=color, lw=lw, dashed=dashed, z=3)


def top(k, f=0.5):
    x, y, w, h = NODES[k]
    return (x + w * f, y)


def bot(k, f=0.5):
    x, y, w, h = NODES[k]
    return (x + w * f, y + h)


def left(k, f=0.5):
    x, y, w, h = NODES[k]
    return (x, y + h * f)


def right(k, f=0.5):
    x, y, w, h = NODES[k]
    return (x + w, y + h * f)


def label(x, y, s, ha="left", size=4.8, color=MUTED, rot=0):
    t = text(x, y, s, size=size, color=color, ha=ha, va="center", style="italic", rot=rot)
    return t


AI = ("AI", AI_C)
HUMAN = ("HUMAN", HUMAN_C)

# ============================================================================= title + legend
text(4, 0.7, "Collections360", size=13.5, weight="bold", color="#17365D", ha="left")
text(52, 3.2, "System architecture, as built  |  TooManyCooks  |  snapshot date 2026-09-28", size=6.0, color=MUTED,
     ha="left", va="center")
lx = 146
def pill(x, lab, col):
    ax.text(x, 4.2, lab, fontsize=F_BADGE + 0.4, color="white", fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6", fc=col, ec="white", lw=0.5), zorder=7)
pill(lx, "AI", AI_C)
text(lx + 6.0, 4.2, "AI/ML used", size=5.2, ha="left", va="center")
pill(lx + 25, "HUMAN", HUMAN_C)
text(lx + 37.5, 4.2, "person reviews or overrides", size=5.2, ha="left", va="center")
arrow((lx + 71, 4.2), (lx + 79, 4.2))
text(lx + 80.5, 4.2, "data flow", size=5.2, ha="left", va="center")
line([(lx + 96, 4.2), (lx + 102, 4.2)], color=FEEDBACK, dashed=True)
arrow((lx + 100, 4.2), (lx + 104, 4.2), color=FEEDBACK, head=2.4)
text(lx + 105.5, 4.2, "feedback", size=5.2, ha="left", va="center")
ax.add_patch(FancyBboxPatch((lx + 120, 3.0), 6.5, 2.4, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=THEMES["L3"]["ec"], lw=0.8, ls=DASH))
text(lx + 127.8, 4.2, "in progress", size=5.2, ha="left", va="center")

# ============================================================================= sources
XL, XR = 4.0, 286.0
Y_SRC = 11.0
text(XL, 8.9, "Source systems: 31 synthetic tables, 68M rows. Each product system uses its own customer key.", size=5.3,
     color=MUTED, ha="left", style="italic", va="center")
sources = [
    ("Cards", "card accounts,\nstatements"),
    ("Lending", "loan accounts,\ninstalments"),
    ("Core banking (CIF)", "deposits, txns,\nsalary credits"),
    ("CRM", "customers,\nconsents"),
    ("Policy & Ops docs", "policies, hardship,\nQA, incidents"),
    ("External bureau", "pulls + history"),
    ("Notes & transcripts", "agent notes,\ncall transcripts"),
    ("Collections", "cases, PTPs,\noffers, routing"),
    ("Contacts", "every attempt,\nall channels"),
]
gap = 2.0
sw = (XR - XL - gap * (len(sources) - 1)) / len(sources)
for i, (ti, bo) in enumerate(sources):
    node(f"src{i}", XL + i * (sw + gap), Y_SRC, sw, 10.0, ti, bo, theme="SRC", fc="#FFFFFF")

# ============================================================================= layer 1
GAP = 5.6
L1_Y, L1_H = 26.5, 42.5
layer_frame("L1", XL, L1_Y, XR - XL, L1_H, "LAYER 1  DATA PRODUCT FACTORY",
            sub="raw to curated to golden C360, one ID per customer", status=STATUS["L1"], tab_dx=22.0)
ix0, ix1 = XL + 3, XR - 3
r1y, r1h = L1_Y + 4.8, 17.5
widths = [44, 50, 60, 50, 50]
g = (ix1 - ix0 - sum(widths)) / 4
xs = [ix0]
for wv in widths[:-1]:
    xs.append(xs[-1] + wv + g)
node("ing", xs[0], r1y, widths[0], r1h, "Ingest & Bronze",
     "raw CSV/Parquet to Parquet,\nimmutable + replayable;\n68M rows, 31 tables",
     "batch_id, record_hash, extract_ts", theme="L1")
node("sil", xs[1], r1y, widths[1], r1h, "Silver: standardise",
     "types, de-duplication, schema drift\nmapped, dq_flags on every row;\nbad rows quarantined, not dropped",
     "dbt-duckdb, external Parquet", theme="L1")
node("idr", xs[2], r1y, widths[2], r1h, "Identity resolution (precision-first)",
     "exact keys, then probabilistic match, then clusters;\n3.2M records -> 1,017,474 golden ids;\nauto-link precision 99.961%, recall 99.739%",
     "Splink 5 on DuckDB, match confidence per link", theme="L1", badges=(HUMAN, AI))
node("gld", xs[3], r1y, widths[3], r1h, "Gold: Collections 360",
     "golden_customer_id, field lineage,\nfreshness, crosswalk to source keys;\nc360 1.02M, case_360 367k rows",
     "dbt-duckdb", theme="L1")
node("prd", xs[4], r1y, widths[4], r1h, "Data products + contract",
     "c360_customer, case_360, contact_events\n(2.56M); DC-COLL-360 contract;\nrules Q1 to Q10 all pass",
     "text_insights joins in from Layer 3", theme="L1")
for a, b in [("ing", "sil"), ("sil", "idr"), ("idr", "gld"), ("gld", "prd")]:
    arrow(right(a), left(b))
r2y, r2h = r1y + r1h + 4.2, 14.2
w2 = (ix1 - ix0 - 4 * 4.0) / 5
x2 = [ix0 + i * (w2 + 4.0) for i in range(5)]
node("dq", x2[0], r2y, w2, r2h, "Data quality + contracts",
     "58-check issue register with record counts;\ndbt tests, quarantine; report generated\nfrom the pipeline", theme="L1")
node("drift", x2[1], r2y, w2, r2h, "Drift + anomaly monitor",
     "own PSI on row counts, null rates\nand distributions;\nsee docs/drift_report.md", theme="L1")
node("stew", x2[2], r2y, w2, r2h, "Data-steward review",
     "6,103 uncertain pairs: same / different\n/ unsure; decisions feed back into\nmatching as overrides", theme="L1",
     badges=(HUMAN,))
node("copilot", x2[3], r2y, w2, r2h, "AI build copilot",
     "Claude Code drafted dbt SQL, tests and\nmappings; every change reviewed\nby the team", theme="L1",
     badges=(HUMAN, AI))
node("orch", x2[4], r2y, w2, r2h, "Orchestration + CI",
     "Makefile targets (bootstrap, rebuild), uv;\nGitHub Actions: governance blocker\n+ API + unit tests", theme="L1")
# steward <-> identity (down solid, back up dashed)
sx = NODES["stew"][0]
arrow((sx + 14, r1y + r1h), (sx + 14, r2y))
arrow((sx + 30, r2y), (sx + 30, r1y + r1h), color=FEEDBACK, dashed=True)

# sources -> bus -> bronze
bus_y = 24.0
for i in range(len(sources)):
    sx_, sy_, sw_, sh_ = NODES[f"src{i}"]
    line([(sx_ + sw_ / 2, sy_ + sh_), (sx_ + sw_ / 2, bus_y)])
x_first = NODES["src0"][0] + sw / 2
x_last = NODES[f"src{len(sources) - 1}"][0] + sw / 2
line([(x_first, bus_y), (x_last, bus_y)])
ing_x = x_first
arrow((ing_x, bus_y), (ing_x, r1y))

# ============================================================================= layer 2
L2_Y, L2_H = L1_Y + L1_H + GAP, 60.0
L2_X0, L2_X1 = XL, 175.0
L3_X0, L3_X1 = 178.0, XR
layer_frame("L2", L2_X0, L2_Y, L2_X1 - L2_X0, L2_H, "LAYER 2  INSIGHT AND NLP", status=STATUS["L2"])
a0, a1 = L2_X0 + 3, L2_X1 - 3
rAy, rAh = L2_Y + 4.6, 16.0
node("ref", a0, rAy, 41, rAh, "Refuse with a reason",
     "legal advice, protected grounds\nand proxies (FSA), bulk PII,\nwrite actions, out of scope", theme="L2",
     ec="#B45309")
node("grd", a0 + 47, rAy, 52, rAh, "1. Scope guard",
     "hard rules, then an LLM router,\nthen a heuristic fallback:\nmetric / policy / case / refuse",
     "gpt-oss-120b (DeepInfra) + rules", theme="L2", badges=(AI,))
node("int", a0 + 105, rAy, a1 - (a0 + 105), rAh, "2. Editable intent chips",
     "metric, filters, dimensions, time shown\nas chips; the user fixes a misread and\nrecompile() re-runs it with no LLM",
     None, theme="L2", badges=(HUMAN, AI))
arrow(left("grd"), right("ref"))
arrow(right("grd"), left("int"))
rBy, rBh = rAy + rAh + 4.2, 17.0
wB = (a1 - a0 - 3 * 4.0) / 4
xB = [a0 + i * (wB + 4.0) for i in range(4)]
node("case", xB[0], rBy, wB, rBh, "3a. Case look-up",
     "latest call transcript, names\nand phones masked, then facts\nand a fixed-template summary",
     "rules + LLM with few-shot", theme="L2", badges=(AI,))
node("rag", xB[1], rBy, wB, rBh, "3b. Policy RAG",
     "BM25 over current policy sections,\nQA checklist, hardship programmes;\ncited answer (POL-COLL-001 5.2)",
     "rank-bm25, no vector index", theme="L2", badges=(AI,))
node("met", xB[2], rBy, wB, rBh, "3c. Certified metrics",
     "14 of 15 metrics compile from\nthe intent straight to SQL;\nthe same answer every time",
     "metric compiler, no LLM", theme="L2")
node("sql", xB[3], rBy, wB, rBh, "3d. NL to SQL",
     "LLM plan = chips + SQL over the\nviews; retry on error; certified\ntemplate preferred when it applies",
     "gpt-oss-120b via DeepInfra", theme="L2", badges=(AI,))
# routing buses
midA = rAy + rAh + 2.1
gx = NODES["grd"][0] + NODES["grd"][2] / 2
c_case = NODES["case"][0] + wB / 2
c_rag = NODES["rag"][0] + wB / 2
line([(gx, rAy + rAh), (gx, midA)])
line([(c_case, midA), (gx, midA)])
arrow((c_case, midA), (c_case, rBy))
arrow((c_rag, midA), (c_rag, rBy))
ix = NODES["int"][0] + NODES["int"][2] / 2
c_met = NODES["met"][0] + wB / 2
c_sql = NODES["sql"][0] + wB / 2
line([(ix, rAy + rAh), (ix, midA)])
line([(c_met, midA), (c_sql, midA)])
arrow((c_met, midA), (c_met, rBy))
arrow((c_sql, midA), (c_sql, rBy))
rCy, rCh = rBy + rBh + 4.2, 12.5
node("val", a0, rCy, a1 - a0, rCh, "4. Validate, execute, answer card",
     "sqlglot allow-list (one SELECT, approved views only, no blocked columns) -> per-role secure views on DuckDB -> small-group suppression (k = 5)\n"
     "answer card: number or table + the SQL shown + sources + freshness + grounded summary + follow-ups; served by FastAPI /ask and Streamlit",
     None, theme="L2", badges=(AI,))
for k in ("case", "rag", "met", "sql"):
    cx_ = NODES[k][0] + wB / 2
    arrow((cx_, rBy + rBh), (cx_, rCy))

# ============================================================================= layer 3
layer_frame("L3", L3_X0, L2_Y, L3_X1 - L3_X0, L2_H, "LAYER 3  FEATURE STORE", sub="one definition, train = serve",
            status=STATUS["L3"])
b0, b1 = L3_X0 + 3, L3_X1 - 3
wC = (b1 - b0 - 4.0) / 2
node("sf", b0, rAy, wC, rAh, "Structured features",
     "delinquency trend, payments, PTP\nhistory, cash flow, bureau, contact\nhistory; as-of dates only",
     None, theme="L3", dashed=True)
node("tf", b0 + wC + 4, rAy, wC, rAh, "Text features",
     "hardship likelihood + evidence quote,\nstated reason, promise, dispute,\ncomplaint, sentiment",
     "rules + low-cost LLM (planned)", theme="L3", dashed=True, badges=(AI,))
reg_y, reg_h = rBy, 14.5
node("reg", b0, reg_y, b1 - b0, reg_h, "Feature registry: one definition for training and serving",
     "owner, family, sources; decision_allowed = yes / safeguard_only / no\n"
     "protected attributes + proxies = no (CI blocks the build);\nhardship-derived = safeguard_only",
     None, theme="L3", dashed=True)
on_y, on_h = reg_y + reg_h + 4.2, 14.0
node("off", b0, on_y, wC, on_h, "Offline store",
     "Parquet / DuckDB, as-of history\nfor training and backtests", None, theme="L3", dashed=True)
node("onl", b0 + wC + 4, on_y, wC, on_h, "Online store",
     "SQLite (demo), Redis (production);\nnightly test: online = offline", None, theme="L3", dashed=True)
for k in ("sf", "tf"):
    cx_ = NODES[k][0] + NODES[k][2] / 2
    arrow((cx_, rAy + rAh), (cx_, reg_y))
for k in ("off", "onl"):
    cx_ = NODES[k][0] + NODES[k][2] / 2
    arrow((cx_, reg_y + reg_h), (cx_, on_y))

# inter-layer arrows (L1 -> L2, L1 -> L3)
l1_bot = L1_Y + L1_H
x_l2 = 112.0
arrow((x_l2, l1_bot), (x_l2, L2_Y))
label(x_l2 + 1.8, (l1_bot + L2_Y) / 2 - 1.0, "gold views + metric definitions")
x_l3 = 262.0
arrow((x_l3, l1_bot), (x_l3, L2_Y))
label(x_l3 - 1.8, (l1_bot + L2_Y) / 2 - 1.0, "c360, case_360, contact_events, text_insights", ha="right")

# ============================================================================= layer 4
L4_Y, L4_H = L2_Y + L2_H + GAP, 40.3
layer_frame("L4", XL, L4_Y, XR - XL, L4_H, "LAYER 4  MODELS AND DECISIONING",
            sub="use case: Next Best Action: what to do, which channel, when, and why", status=STATUS["L4"])
c0, c1 = XL + 3, XR - 3
cg = 4.0
cw = (c1 - c0 - 5 * cg) / 6
cx6 = [c0 + i * (cw + cg) for i in range(6)]
q1y, q1h = L4_Y + 5.2, 16.8
node("trg", cx6[0], q1y, cw, q1h, "Trigger",
     "nightly plan for every open\ncase; real time when an agent\nopens a case or a call arrives", None,
     theme="L4", dashed=True)
node("gr", cx6[1], q1y, cw, q1h, "1. Policy guardrail",
     "versioned rules: stay, cease,\nconsent, hours, caps, language,\nrepresentatives", "rules engine, no AI", theme="L4",
     dashed=True)
node("mdl", cx6[2], q1y, cw, q1h, "2. Predictive models",
     "P(cure), P(roll forward), P(PTP\nkept), P(contact | slot);\nisotonic-calibrated", "LightGBM", theme="L4",
     dashed=True, badges=(AI,))
node("opt", cx6[3], q1y, cw, q1h, "3. NBA optimiser",
     "value = expected recovery minus\ncost and friction, within agent\nand channel capacity", "greedy, then OR-Tools",
     theme="L4", dashed=True, badges=(AI,))
node("exp", cx6[4], q1y, cw, q1h, "4. Explanation card",
     "top-3 reason codes (SHAP) as\nplain-English templates, rule\ntrace, hardship evidence quote",
     "optional LLM sentence", theme="L4", dashed=True, badges=(AI,))
node("log", cx6[5], q1y, cw, q1h, "Decision log",
     "feature snapshot, model and rule\nversions, human decision;\nany decision can be replayed",
     "append-only, replayable", theme="L4", dashed=True)
for a, b in [("trg", "gr"), ("gr", "mdl"), ("mdl", "opt"), ("opt", "exp")]:
    arrow(right(a), left(b))
q2y, q2h = q1y + q1h + 3.6, 13.0
node("saf", cx6[0], q2y, 2 * cw + cg, q2h, "Hardship safeguard",
     "financial-hardship signals can only lower pressure: supportive actions,\n"
     "rule-checked hardship programmes, specialist agent. Never raise it.",
     None, theme="L4", dashed=True, badges=(HUMAN,))
node("hum", cx6[2], q2y, 3 * cw + 2 * cg, q2h, "5. Human review (Streamlit / FastAPI)",
     "Agent: accept / modify / reject with a reason (real time)\n"
     "Team lead: signs off the nightly plan before any SMS or email\n"
     "Supervisor: settlements, hardship plans, legal, stop-contact",
     None, theme="L4", dashed=True, badges=(HUMAN,))
node("exe", cx6[5], q2y, cw, q2h, "6. Execute",
     "dialler, SMS, email, app push\n(approved actions only)", None, theme="L4", dashed=True)
# guardrail -> safeguard, safeguard -> human review, explanation -> human review, human -> execute, execute -> log
gxc = NODES["gr"][0] + cw / 2
arrow((gxc, q1y + q1h), (gxc, q2y))
arrow(right("saf"), left("hum"))
exc = NODES["exp"][0] + cw / 2
arrow((exc, q1y + q1h), (exc, q2y))
arrow(right("hum"), left("exe"))
lgc = NODES["log"][0] + cw / 2
arrow((lgc, q2y), (lgc, q1y + q1h))

# L3 -> L4 and L1/L3 -> guardrail
l3_bot = L2_Y + L2_H
arrow((x_l3, l3_bot), (x_l3, L4_Y))
label(x_l3 - 1.8, (l3_bot + L4_Y) / 2 - 1.0, "features + text_insights; guardrail reads gold c360 + case_360", ha="right")

# feedback: decision log -> up the right margin -> contacts source, plus rotated label
fx = 290.4
yc = NODES[f"src{len(sources) - 1}"][1] + 5.0
yl = NODES["log"][1] + NODES["log"][3] / 2
line([(NODES["log"][0] + cw, yl), (fx, yl), (fx, yc)], color=FEEDBACK, dashed=True)
arrow((fx, yc), (XR, yc), color=FEEDBACK, dashed=True)
text(293.6, (yl + yc) / 2, "outcomes + overrides + steward labels: retraining, rule fixes, new contacts and PTPs",
     size=5.0, color=FEEDBACK, style="italic", va="center", rot=90)

# ============================================================================= users + governance
U_Y, U_H = L4_Y + L4_H + 2.2, 10.0
lab_w = 27.0
rbox(XL, U_Y, lab_w, U_H, fc="#2D3748", ec="#2D3748")
text(XL + lab_w / 2, U_Y + U_H / 2, "USERS", size=6.2, color="white", weight="bold", va="center")
users = [
    ("Collections agents", "NBA card, customer 360, ask box"),
    ("Team leads", "approvals, overrides, plan sign-off"),
    ("Strategy analysts", "plain-English questions, A/B results"),
    ("Data stewards", "review uncertain identity matches"),
    ("Model risk + compliance", "audit, fairness, monitoring"),
]
ug = 3.0
uw = (XR - XL - lab_w - ug * 5) / 5
for i, (ti, bo) in enumerate(users):
    node(f"usr{i}", XL + lab_w + ug + i * (uw + ug), U_Y, uw, U_H, ti, bo, theme="USR")

G_Y, G_H = U_Y + U_H + 2.2, 13.6
rbox(XL, G_Y, XR - XL, G_H, fc=THEMES["GOV"]["fc"], ec=THEMES["GOV"]["ec"], lw=0.9, r=2.0, z=1)
rbox(XL, G_Y, lab_w, G_H, fc=THEMES["GOV"]["ec"], ec=THEMES["GOV"]["ec"], r=2.0, z=2)
text(XL + lab_w / 2, G_Y + G_H / 2 - 1.8, "GOVERNANCE", size=6.0, color="white", weight="bold", va="center")
text(XL + lab_w / 2, G_Y + G_H / 2 + 1.6, "runs through\nevery layer", size=4.6, color="white", va="center", ls=1.15)
gov = [
    ("Access", "7 roles with masked per-role views; 1,419 columns\ntagged: 18 protected, 47 proxies, 65 blocked\nfrom decisions"),
    ("Fairness", "no protected attribute or proxy in decisions:\na CI test blocks the build; protected\ncolumns used only in offline fairness tests"),
    ("Hardship", "flagged with evidence; it can lower\npressure, never raise it; routes to a\nspecialist agent"),
    ("LLM safety", "transcripts masked before the LLM sees\nthem, SQL allow-list (sqlglot), every LLM\ncall logged to JSONL"),
    ("Audit + monitoring", "decision log with replay, drift monitor,\nDQ register; kill-switch to the incumbent\nstrategy (Layer 4)"),
]
gx0 = XL + lab_w + 2.5
gw = (XR - gx0 - 2.0) / 5
for i, (ti, bo) in enumerate(gov):
    x0 = gx0 + i * gw
    t1 = text(x0 + 0.4, G_Y + 1.1, ti, size=5.6, weight="bold", color=THEMES["GOV"]["ec"], ha="left")
    t2 = text(x0 + 0.4, G_Y + 4.0, bo, size=5.0, ha="left", ls=1.2)
    FITS.append((t1, (x0 - 0.5, G_Y, gw, G_H)))
    FITS.append((t2, (x0 - 0.5, G_Y, gw, G_H)))


# ============================================================================= checks
def check() -> int:
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def data_bbox(t):
        bb = t.get_window_extent(rend)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    problems = 0
    pad = 0.7
    for t, (x, y, w, h) in FITS:
        x0, y0, x1, y1 = data_bbox(t)
        if x0 < x + pad - 0.2 or x1 > x + w - pad + 0.2 or y0 < y + 0.2 or y1 > y + h - 0.2:
            problems += 1
            print(f"OUTSIDE: {t.get_text()[:50]!r} text=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) box=({x:.1f},{y:.1f},{x + w:.1f},{y + h:.1f})")
    items = [(t, data_bbox(t)) for t in ALL_TEXTS + BADGES]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ta, a), (tb, b) = items[i], items[j]
            if a[0] < b[2] - 0.15 and b[0] < a[2] - 0.15 and a[1] < b[3] - 0.15 and b[1] < a[3] - 0.15:
                problems += 1
                print(f"OVERLAP: {ta.get_text()[:35]!r} x {tb.get_text()[:35]!r}")
    for t in ALL_TEXTS + BADGES:
        x0, y0, x1, y1 = data_bbox(t)
        if x0 < 0.5 or x1 > W - 0.5 or y0 < 0.3 or y1 > H - 0.3:
            problems += 1
            print(f"CLIPPED by page: {t.get_text()[:50]!r} ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")
    return problems


if __name__ == "__main__":
    n = check()
    fig.savefig(OUT_DIR / "architecture.png", dpi=300)
    fig.savefig(OUT_DIR / "architecture.pdf")
    print(f"wrote {OUT_DIR / 'architecture.png'} and {OUT_DIR / 'architecture.pdf'}; layout problems: {n}")
    sys.exit(1 if n else 0)
