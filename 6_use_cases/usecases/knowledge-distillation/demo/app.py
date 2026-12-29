"""Knowledge-Distillation live demo — "how well does each technique judge this shopper's need?"

Run:  streamlit run demo/app.py
Prereq: the shared base endpoint + arm adapters must be deployed (stage 2b, then 3/4/5/6).

1. Build a SCENARIO (one shopper need x several products): a random held-out scenario, a NEW one
   written by stage 1's need generator, or your own need (and optionally your own product).
2. Pick the techniques to test; they run one after another on the shared endpoint.
3. Every (need, product) pair has a ground-truth verdict — the stored judge label where one exists,
   otherwise labeled live by the pipeline's verdict judge — so each answer is scored correct or not,
   and each technique gets a scorecard.
"""
from __future__ import annotations

import textwrap

import pandas as pd
import streamlit as st

import kd_demo as D

st.set_page_config(page_title="KD Fit Demo", page_icon="🛒", layout="wide")

# Verdicts are plain text; the only icons are the correctness marks (✅ / ❌).
BADGE = {"good_fit": "good fit", "partial_fit": "partial fit", "poor_fit": "poor fit", None: "no verdict"}
MARK = {True: "✅", False: "❌", None: ""}
DEFAULT_ARMS = ["base", "seq-KD", "live", "onpolicy"]
ANY = "(random)"


def short(s: str, n: int) -> str:
    return textwrap.shorten(" ".join((s or "").split()), n, placeholder="…")


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner=False)
def _config(region):
    return D.load_config(region=region)


@st.cache_resource(show_spinner=False)
def _bedrock(region):
    import boto3
    from bedrock import make_bedrock_client
    return make_bedrock_client(boto3.session.Session(), region or boto3.Session().region_name or "us-west-2",
                               max_pool_connections=32)


@st.cache_data(show_spinner=False)
def _filters():
    rows = D._load_test_rows()
    return (sorted({r.get("meta", {}).get("tension") for r in rows if r.get("meta", {}).get("tension")}),
            sorted({r.get("meta", {}).get("persona") for r in rows if r.get("meta", {}).get("persona")}))


ss = st.session_state
ss.setdefault("scenario", None)
ss.setdefault("truth", {})       # scenario.sid -> {asin: Truth}
ss.setdefault("results", {})     # scenario.sid -> {arm_key: ArmResult}
ss.setdefault("history", [])     # scenario sids in the order they were run (for running totals)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛒 KD Fit Demo")
region = st.sidebar.text_input("AWS region", value="", placeholder="(from env / profile)") or None
try:
    cfg = _config(region)
except Exception as e:  # noqa: BLE001
    st.title("🛒 Knowledge-Distillation Fit Demo")
    st.warning(f"**The shared endpoint config isn't available.**\n\n{e}\n\nRun stage **2b** to deploy the "
               "shared endpoint, then stages 3-6 to attach the technique adapters.")
    st.stop()
@st.cache_data(ttl=60, show_spinner=False)
def _endpoint_status(name, region):
    import boto3
    try:
        return boto3.client("sagemaker", region_name=region).describe_endpoint(EndpointName=name)["EndpointStatus"]
    except Exception:  # noqa: BLE001  deleted / not created yet
        return "NotFound"


_eps = _endpoint_status(cfg.base_endpoint_name, cfg.region)
if _eps != "InService":
    st.title("🛒 Knowledge-Distillation Fit Demo")
    st.warning(f"**The model endpoint isn't available right now** (`{cfg.base_endpoint_name}`: {_eps}).\n\n"
               "A redeploy is waiting for GPU capacity and retries automatically; this page will work again "
               "once it's up. Refresh in a few minutes.")
    st.stop()
st.sidebar.success(f"Endpoint: `{cfg.base_endpoint_name}`")
if cfg.teacher_id:
    st.sidebar.caption(f"Teacher: `{cfg.teacher_id}` · student: `{cfg.student_model_id}`")
st.sidebar.subheader("Techniques")
picked = st.sidebar.multiselect("Techniques to test (run one after another)", [a.key for a in D.ARMS],
                                default=DEFAULT_ARMS, format_func=lambda k: D.ARMS_BY_KEY[k].label)
with_quality = st.sidebar.checkbox("Also score reasoning quality", value=True,
                                   help="The pipeline's shared quality judge grades every answer's reasoning "
                                        "(groundedness, completeness, calibration, overall). Adds one Bedrock call per answer.")
with st.sidebar.expander("What each technique is"):
    for a in D.ARMS:
        st.markdown(f"- **{a.label}** — {a.blurb}")
st.sidebar.subheader("Settings")
n_products = st.sidebar.slider("Products per scenario", 2, 12, 6)
concurrency = st.sidebar.slider("Request concurrency", 1, 32, 12, help="Parallel endpoint invokes per technique.")
st.sidebar.caption("Ground truth = the stored judge label for a held-out pairing, otherwise the pipeline's "
                   f"verdict judge (`{D.E.VERDICT_JUDGE_MODEL_ID}`) labels the pair live.")

st.title("🛒 Knowledge-Distillation Fit Demo")
st.markdown("Build a **scenario**, pick the **techniques** to test, and see which ones get the verdict right.")

# ------------------------------------------------------------------ running totals (all scenarios this session)
_cum = D.cumulative_scores(ss.results, ss.history)
_n_sc = len({sid.split("#")[0] for sid in ss.history})
if _cum:
    with st.expander(f"📊 Running totals — {_n_sc} scenario(s) this session", expanded=_n_sc > 1):
        lead = next((c for c in _cum if not c["arm"].reference), None)
        if _n_sc > 1 and lead and lead["accuracy"] is not None:
            st.markdown(f"**Leading after {_n_sc} scenarios:** {lead['arm'].label} — "
                        f"{lead['correct']}/{lead['scored']} correct ({lead['accuracy']:.0%})")
        tot = pd.DataFrame([{
            "Technique": c["arm"].label, "Correct": f"{c['correct']}/{c['scored']}", "Accuracy": c["accuracy"],
            "95% CI": (f"{c['ci'][0]:.0%}–{c['ci'][1]:.0%}" if c["ci"][0] is not None else "—"),
            "Scenarios won": "— (reference)" if c["arm"].reference else f"{c['wins']} of {c['scenarios']}",
            "Reasoning": c["reasoning"]} for c in _cum])
        st.dataframe(tot, hide_index=True, width="stretch", column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="percent"),
            "Reasoning": st.column_config.ProgressColumn("Reasoning (1–5)", min_value=1.0, max_value=5.0, format="%.1f")})
        st.caption("Each scenario counts once (its latest product set). Overlapping 95% intervals mean the "
                   "difference isn't settled yet — keep running scenarios. Totals reset when the page is reloaded.")
        c1, c2 = st.columns(2)
        _csv = pd.DataFrame([{   # numeric columns so spreadsheets don't turn "2/4" into dates
            "technique": c["arm"].label, "reference": c["arm"].reference, "correct": c["correct"],
            "answers_scored": c["scored"], "accuracy": c["accuracy"], "ci95_low": c["ci"][0], "ci95_high": c["ci"][1],
            "scenarios": c["scenarios"], "scenarios_won": None if c["arm"].reference else c["wins"],
            "reasoning_mean": c["reasoning"], "answers_graded": c["n_graded"]} for c in _cum])
        c1.download_button("⬇ Download totals (CSV)", _csv.to_csv(index=False).encode("utf-8-sig"),
                           "kd_demo_running_totals.csv", "text/csv")   # BOM so Excel reads λ / – correctly
        if c2.button("Reset running totals"):
            ss.history = []; st.rerun()

# ------------------------------------------------------------------ 1. scenario
st.header("1 · Scenario")
tensions, personas = _filters()
src = st.radio("Source", ["🎲 Random held-out", "✨ Generate new", "✍️ Write your own"], horizontal=True,
               label_visibility="collapsed")


def _set_scenario(builder):
    try:
        ss.scenario = builder()
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't build the scenario: {e}")


if src.startswith("🎲"):
    c1, c2 = st.columns(2)
    t = c1.selectbox("Tension", [ANY] + tensions)
    p = c2.selectbox("Persona", [ANY] + personas)
    st.caption("A real shopper need from the test holdout (never trained on), with its original product "
               "plus other held-out products.")
    if st.button("🎲 New random scenario", type="primary"):
        _set_scenario(lambda: D.random_holdout_scenario(n_products, tension=None if t == ANY else t,
                                                        persona=None if p == ANY else p))
elif src.startswith("✨"):
    c1, c2, c3 = st.columns(3)
    t = c1.selectbox("Tension", [ANY] + [x[0] for x in D.DP.TENSIONS])
    p = c2.selectbox("Persona", [ANY] + D.DP.PERSONAS)
    g = c3.selectbox("Steer toward", [ANY] + [x[0] for x in D.DP.TARGET_MIX],
                     help="Which verdict the generator AIMS for (as in stage 1). Not ground truth.")
    st.caption(f"A brand-new need written by stage 1's generator (`{D.AUX_MODEL_ID}`) for a random product.")
    if st.button("✨ Generate scenario", type="primary"):
        with st.spinner("Writing a shopper need…"):
            _set_scenario(lambda: D.generate_scenario(n_products, _bedrock(region), tension=None if t == ANY else t,
                                                      persona=None if p == ANY else p, target=None if g == ANY else g))
else:
    need_txt = st.text_area("Shopper need", height=90, placeholder="e.g. I live in a studio with a 15-amp circuit and "
                            "absolutely need a microwave under 1000 W; a sensor-cook mode would be nice.")
    prod_txt = st.text_area("Your own product (optional)", height=120,
                            placeholder="Title: ...\nBrand: ...\nPrice: $...\nFeatures:\n  - ...\nSpecifications:\n  - Wattage: ...")
    n_cat = max(0, n_products - (1 if prod_txt.strip() else 0))
    st.caption(f"Judged against {'your product + ' if prod_txt.strip() else ''}{n_cat} catalog product(s) — "
               "set the total with **Products per scenario** in the sidebar.")
    if st.button("✍️ Use this scenario", type="primary"):
        _set_scenario(lambda: D.custom_scenario(need_txt, int(n_cat), custom_products=[D.custom_product(prod_txt)]
                                                if prod_txt.strip() else None))

sc = ss.scenario
if sc is not None and len(sc.products) != n_products:
    # The slider applies to the CURRENT scenario: same need, products added or trimmed. Labels for the
    # products that stay are carried over, so only new products get judged.
    _old = ss.truth.get(sc.sid, {})
    sc = ss.scenario = D.resize_scenario(sc, n_products)
    if _old:
        ss.truth[sc.sid] = {a: t for a, t in _old.items() if a in {p.asin for p in sc.products}}
if sc is None:
    st.info("Create a scenario above (🎲 / ✨ / ✍️), pick techniques in the sidebar, then run them.")
else:
    with st.container(border=True):
        tag = {"holdout": "🎲 held-out", "generated": "✨ generated", "custom": "✍️ your own"}[sc.source]
        meta = " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sc.meta.items() if v and k != "anchor_asin")
        st.markdown(f"**Shopper need** &nbsp; `{tag}`" + (f" &nbsp; _{meta}_" if meta else ""))
        st.write(sc.need)
        with st.expander(f"{len(sc.products)} products in this scenario"):
            for i, prod in enumerate(sc.products, 1):
                st.markdown(f"**{i}. {short(prod.title, 110)}** &nbsp; `{prod.asin}`")
                st.code(prod.product_block, language=None)

# ------------------------------------------------------------------ 2. techniques
st.header("2 · Run")
if picked:
    st.markdown(f"Testing: **{D.teacher_arm(cfg).label}** (always included) · "
                + " · ".join(f"**{D.ARMS_BY_KEY[k].label}**" for k in picked)
                + ("  \n_+ reasoning-quality scoring_" if with_quality else ""))
else:
    st.warning("Pick at least one technique in the sidebar.")

if sc is None:
    st.button("▶ Run techniques", type="primary", disabled=True, help="Create a scenario first.")
    st.stop()
done = ss.results.setdefault(sc.sid, {})


def _ensure_quality(keys):
    for k in keys:
        r = done.get(k)
        if r is not None and r.quality is None:
            D.add_quality(sc, r, _bedrock(region))


if st.button(f"▶ Run {len(picked)} technique(s)", type="primary", disabled=not picked):
    _have = ss.truth.get(sc.sid, {})
    if any(p.asin not in _have for p in sc.products):
        with st.spinner("Labeling ground truth for each product…"):
            ss.truth[sc.sid] = D.label_ground_truth(sc, _bedrock(region), concurrency=8, existing=_have)
    bar = st.progress(0.0)
    _failed = False
    _order = ["teacher"] + list(picked)
    for i, k in enumerate(_order):
        arm = D.teacher_arm(cfg) if k == "teacher" else D.ARMS_BY_KEY[k]
        bar.progress(i / len(_order), text=f"{arm.label} ({i + 1}/{len(_order)})…")
        try:
            if k not in done:
                done[k] = (D.run_teacher(sc, cfg, ss.truth[sc.sid], _bedrock(region)) if k == "teacher" else
                           D.run_arm(sc, arm, cfg, ss.truth[sc.sid], concurrency=concurrency))
            if with_quality:
                bar.progress((i + 0.5) / len(_order), text=f"{arm.label}: scoring reasoning ({i + 1}/{len(_order)})…")
                _ensure_quality([k])
        except Exception as e:  # noqa: BLE001
            st.error(f"{arm.label} failed: {e}"); _failed = True
    bar.progress(1.0, text="Done")
    if sc.sid in ss.history:
        ss.history.remove(sc.sid)
    ss.history.append(sc.sid)
    if not _failed:
        st.rerun()   # refresh the running totals at the top (kept on failure so errors stay visible)

# ------------------------------------------------------------------ 3. results
results = ([done["teacher"]] if "teacher" in done else []) + [done[k] for k in picked if k in done]
students = [r for r in results if not r.arm.reference]
if not results:
    st.stop()
truth = ss.truth.get(sc.sid, {})
st.header("3 · Results")

missing_q = [r for r in results if not r.quality]
if missing_q and st.button("🧠 Add reasoning scores (no model re-run)"):
    with st.spinner("Grading reasoning…"):
        _ensure_quality([r.arm.key for r in missing_q])
    st.rerun()


def _rq(r):
    return (r.quality or {}).get("reasoning_quality")


# --- headline: one line per question
acc_best = max((r.accuracy for r in students if r.accuracy is not None), default=None)
rq_best = max((_rq(r) for r in students if _rq(r) is not None), default=None)
head = []
if acc_best is not None:
    w = [r for r in students if r.accuracy == acc_best]
    head.append(f"🏆 **Most correct:** {', '.join(r.arm.label for r in w)} — {w[0].n_correct}/{len(w[0].scored)}")
if rq_best is not None:
    head.append(f"🧠 **Best reasoning:** {', '.join(r.arm.label for r in students if _rq(r) == rq_best)} — {rq_best:.1f}/5")
if head:
    st.success("  \n".join(head))

# --- one scorecard: correctness + reasoning side by side
board = pd.DataFrame([{"Technique": r.arm.label, "Correct": f"{r.n_correct}/{len(r.scored)}",
                       "Accuracy": r.accuracy, "Reasoning": _rq(r),
                       "No verdict": r.n_unparseable or None} for r in results])
board = pd.concat([board.iloc[[i for i, r in enumerate(results) if r.arm.reference]],
                   board.iloc[[i for i, r in enumerate(results) if not r.arm.reference]]
                   .sort_values(["Accuracy", "Reasoning"], ascending=False, na_position="last")])   # teacher first
st.dataframe(board, hide_index=True, width="stretch", column_config={
    "Accuracy": st.column_config.ProgressColumn("✅ Accuracy", min_value=0.0, max_value=1.0, format="percent"),
    "Reasoning": st.column_config.ProgressColumn("🧠 Reasoning (1–5)", min_value=1.0, max_value=5.0, format="%.1f"),
    "No verdict": st.column_config.NumberColumn("No verdict")})

# --- compact grid: icons only
grid, cols = [], {}
for i, prod in enumerate(sc.products):
    t = truth.get(prod.asin)
    row = {"Product": short(prod.title, 46), "Ground truth": BADGE.get(t.verdict) if t and t.verdict else "—"}
    for r in results:
        j = r.judgements[i]
        row[f"v:{r.arm.key}"] = BADGE.get(j.verdict, BADGE[None])
        row[f"c:{r.arm.key}"] = MARK[j.correct] or "—"
    grid.append(row)
for r in results:   # headers: the technique name over its verdict, then a plain "correct?"
    cols[f"v:{r.arm.key}"] = st.column_config.TextColumn(r.arm.label)
    cols[f"c:{r.arm.key}"] = st.column_config.TextColumn("correct?", width="small")
st.dataframe(pd.DataFrame(grid), hide_index=True, width="stretch", column_config=cols)
st.caption("✅ matches · ❌ misses the ground truth  ·  — no ground truth for that product")

# --- inspect one product: each technique's call + reasoning
st.subheader("Compare answers on one product")
pi = st.selectbox("Product", range(len(sc.products)), format_func=lambda i: short(sc.products[i].title, 90),
                  label_visibility="collapsed")
t = truth.get(sc.products[pi].asin)
st.markdown(f"**Ground truth:** {BADGE.get(t.verdict) if t and t.verdict else '— (none)'}")
for r in results:
    j = r.judgements[pi]
    jq = j.quality or {}
    score = "" if not jq or jq.get("judge_failed") else f" · 🧠 {jq.get('reasoning_quality')}/5"
    with st.expander(f"{MARK[j.correct]} {BADGE.get(j.verdict, BADGE[None])} — {r.arm.label}{score}"):
        if jq.get("notes"):
            st.caption(f"Judge: {jq['notes']}")
        st.text(j.error or (j.reasoning.strip() or "(no reasoning returned)"))

# --- details for the curious
AXES = {"reasoning_quality": "Overall", "groundedness": "Groundedness", "completeness": "Completeness",
        "calibration": "Calibration"}
scored = [r for r in results if r.quality]
with st.expander("More detail: reasoning breakdown & failure modes"):
    if not scored:
        st.info("Turn on reasoning scoring to see this.")
    else:
        q = pd.DataFrame([{"Technique": r.arm.label, **{lbl: r.quality.get(k) for k, lbl in AXES.items()}}
                          for r in scored]).set_index("Technique")
        st.bar_chart(q, stack=False, height=280)
        fm = pd.DataFrame([{"Technique": r.arm.label, "Invented a fact": r.quality.get("hallucination_rate"),
                            "Bluffed from category": r.quality.get("bluff_rate"),
                            "Need parts ignored / answer": r.quality.get("mean_n_unaddressed")} for r in scored])
        st.dataframe(fm, hide_index=True, width="stretch", column_config={
            "Invented a fact": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
            "Bluffed from category": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
            "Need parts ignored / answer": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Graded 1–5 by the pipeline's quality judge on the reasoning with the verdict removed. "
                   "SFT-labels outputs only a verdict, so it scores 1 by design.")
    srcs = pd.Series([x.source for x in truth.values()]).value_counts().to_dict()
    st.caption("Ground truth: " + ", ".join(f"{v} {k}" for k, v in srcs.items())
               + ". Small samples — the measured comparison is in the stage-7 Compare notebook.")
