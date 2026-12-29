"""kd_demo — helper layer for the knowledge-distillation Streamlit demo.

The demo answers: on a given shopper scenario, which distillation techniques reach the RIGHT verdict?

* A SCENARIO is one shopper need judged against several products. Sources:
  - random held-out: a real test-split need + its original product (stored judge label) + others;
  - generated: a new need written by stage 1's generator (dataprep.NEED_SYS / need_prompt_from_block,
    Qwen3-32B) for a random product;
  - custom: the user's own need, against a pasted product and/or catalog products.
  Every (need, product) pair is rendered with stage-1 build_prompt_messages — the production format.
* GROUND TRUTH per pair: the stored judge label where one exists, else labeled live by the pipeline's
  verdict judge (kd_eval.VERDICT_JUDGE_MODEL_ID + VERDICT_JUDGE_SYS, the stage-2a arbiter).
* Techniques run one after another through the SAME shared helpers the notebooks use
  (score_endpoint + chat_template_renderer + split_verdict), optionally with the shared quality judge
  (kd_eval.judge_answers / quality_rollup).

Nothing account-specific is hardcoded: endpoint / IC names come from stage 2b's student_config.json.
"""
from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional

# --- make shared/ importable (demo/ lives beside the stage folders) -----------------
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SHARED = os.path.join(_REPO, "shared")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

import kd_serve as S          # noqa: E402  score_endpoint, chat_template_renderer
import kd_eval as E           # noqa: E402  extract_verdict, split_verdict, judges

_DATAPREP = os.path.join(_REPO, "1-data-prep")
if _DATAPREP not in sys.path:
    sys.path.insert(0, _DATAPREP)
import dataprep as DP         # noqa: E402  stage-1 need generator: NEED_SYS, TENSIONS, PERSONAS, ...

# --- canonical paths & config (all discovered, nothing account-specific baked in) ---
STUDENT_CONFIG = os.path.join(_REPO, "2-teacher-student-selection", "data", "student_config.json")
TEACHER_CONFIG = os.path.join(_REPO, "2-teacher-student-selection", "data", "teacher_config.json")
TEST_SPLIT = os.path.join(_REPO, "2-teacher-student-selection", "data", "dataset.test.jsonl")

NEED_MARKER = "Shopper need:"
VERDICTS = ("good_fit", "partial_fit", "poor_fit")

# The production prompt reinforcement + decode policy (verbatim from 5-logit-kd/03).
VERDICT_FORMAT_HINT = (
    "End your response with the verdict on its own final line, wrapped in a "
    "tag exactly like <verdict>good_fit</verdict> (or partial_fit / poor_fit)."
)
GEN_PARAMS = {"repetition_penalty": 1.1}


# --- arm registry -------------------------------------------------------------------
@dataclass(frozen=True)
class Arm:
    """One selectable model. `ic_suffix` maps to the inference component
    `{base_endpoint_name}-{ic_suffix}`; the untuned base has suffix 'base'."""
    key: str          # stable id used in the UI / cache
    label: str        # human label
    ic_suffix: str    # inference-component suffix on the shared base endpoint
    blurb: str        # one-line description for the UI
    reference: bool = False   # True for the teacher: shown for comparison, never counted as a "winner"


# Order mirrors the pipeline story: no-distillation baseline -> SFT -> KD arms.
ARMS: list[Arm] = [
    Arm("base",       "Base (untuned)",          "base",       "The student model with NO fine-tuning — the floor."),
    Arm("sft-labels", "SFT (labels only)",       "sft-labels", "Supervised on bare verdicts; the no-distillation baseline."),
    Arm("seq-KD",     "Sequence-KD",             "seq-KD",     "Distilled on the teacher's generated reasoning text."),
    Arm("live",       "Logit-KD (live)",         "live",       "Distilled on the teacher's full next-token distribution."),
    Arm("k8",         "Logit-KD (offline k=8)",  "k8",         "Distilled on the teacher's top-8 logits (precomputed)."),
    Arm("k128",       "Logit-KD (offline k=128)","k128",       "Distilled on the teacher's top-128 logits (precomputed)."),
    Arm("onpolicy-pure", "On-policy KD (λ=1)",   "onpolicy-pure", "Trained on its OWN samples, scored by the live teacher (pure on-policy)."),
    Arm("onpolicy",   "On-policy KD (GKD λ=0.5)", "onpolicy",  "Half own-sample steps, half teacher-text steps (GKD mixture)."),
]
ARMS_BY_KEY = {a.key: a for a in ARMS}


def teacher_arm(cfg: "DemoConfig") -> Arm:
    """The stage-2 teacher as a reference arm (answers via Bedrock, not the endpoint)."""
    tid = cfg.teacher_id or "teacher"
    return Arm("teacher", f"Teacher ({_short_model(tid)}, reference)", "teacher",
               "The model the students were distilled from — the reasoning ceiling to compare against.",
               reference=True)


def _short_model(mid: str) -> str:
    body = mid.split(".", 1)[-1].split(":")[0]           # qwen.qwen3-32b-v1:0 -> qwen3-32b-v1
    return body.rsplit("-v", 1)[0].replace("qwen3", "Qwen3").replace("b", "B") if body.startswith("qwen3") else body


# --- config loading -----------------------------------------------------------------
@dataclass
class DemoConfig:
    base_endpoint_name: str
    base_ic_name: str
    student_model_id: str
    teacher_id: Optional[str] = None
    region: Optional[str] = None

    def ic_for(self, arm: Arm) -> str:
        """The inference-component name to invoke for an arm: '{endpoint}-{suffix}'.
        For the base arm this is exactly `base_ic_name`."""
        if arm.ic_suffix == "base":
            return self.base_ic_name
        return f"{self.base_endpoint_name}-{arm.ic_suffix}"


def load_config(region: Optional[str] = None) -> DemoConfig:
    """Read endpoint / IC / model ids from stage-2b's student_config.json.
    Raises a clear error if 2b hasn't run (the config is gitignored, regenerated)."""
    if not os.path.exists(STUDENT_CONFIG):
        raise FileNotFoundError(
            f"{STUDENT_CONFIG} not found — run stage 2b (2b-student.ipynb) first to deploy the "
            "shared base endpoint and write the config, then attach the arm adapters (stages 3/4/5)."
        )
    scfg = json.load(open(STUDENT_CONFIG))
    ep = scfg.get("base_endpoint_name")
    base_ic = scfg.get("base_ic_name")
    if not ep or not base_ic:
        raise ValueError(
            "student_config.json is missing base_endpoint_name/base_ic_name — re-run stage 2b "
            "(it deploys the shared endpoint and records these)."
        )
    teacher_id = None
    if os.path.exists(TEACHER_CONFIG):
        teacher_id = json.load(open(TEACHER_CONFIG)).get("teacher_id")
    return DemoConfig(
        base_endpoint_name=ep,
        base_ic_name=base_ic,
        student_model_id=scfg.get("student_model_id", "Qwen/Qwen3-1.7B"),
        teacher_id=teacher_id,
        region=region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
    )


# --- test-set loading & need/product splitting --------------------------------------
@dataclass
class Product:
    """A candidate product, carrying its original row's product block + ground-truth
    verdict (for the ORIGINAL need it was paired with — shown only as provenance)."""
    asin: str
    title: str
    product_block: str          # the "Product:\n..." portion (no need/ask)
    orig_need: str              # the need this product was originally paired with
    orig_judge_verdict: str     # judge ground truth for (this product, its ORIGINAL need)


@dataclass
class Need:
    """A shopper need (scenario) chosen from a test row."""
    row_id: int
    text: str                   # the full "Shopper need: ... Reason step by step..." block
    short: str                  # just the need sentence, for display
    tension: str
    persona: str
    seed_asin: str              # the product this need was originally paired with
    seed_judge_verdict: str     # judge verdict for (seed product, this need) — the one known truth


def _user_content(row: dict) -> str:
    for m in row["prompt_messages"]:
        if m.get("role") == "user":
            return m["content"]
    return ""


def _split_product_need(content: str) -> tuple[str, str]:
    """Split a row's user content into (product_block, need_block) on the need marker.
    need_block retains the marker + the 'Reason step by step...' ask (production format)."""
    i = content.find(NEED_MARKER)
    if i < 0:
        return content.strip(), ""
    return content[:i].strip(), content[i:].strip()


def _title_from_block(product_block: str) -> str:
    for ln in product_block.splitlines():
        s = ln.strip()
        if s.lower().startswith("title:"):
            return s.split(":", 1)[1].strip()
    return "(untitled product)"


def _need_sentence(need_block: str) -> str:
    """The human-readable need sentence (strip the marker and the trailing ask line)."""
    s = need_block
    if s.startswith(NEED_MARKER):
        s = s[len(NEED_MARKER):]
    # drop the standard reasoning instruction tail if present
    for tail in ("Reason step by step", "Reason over", "Give a verdict"):
        j = s.find(tail)
        if j >= 0:
            s = s[:j]
    return " ".join(s.split()).strip()


@lru_cache(maxsize=1)
def _load_test_rows() -> list[dict]:
    if not os.path.exists(TEST_SPLIT):
        raise FileNotFoundError(
            f"{TEST_SPLIT} not found — run stage 2 to produce the stratified test split."
        )
    return [json.loads(l) for l in open(TEST_SPLIT) if l.strip()]


def load_needs() -> list[Need]:
    """All test rows as selectable needs."""
    needs = []
    for i, row in enumerate(_load_test_rows()):
        content = _user_content(row)
        _, need_block = _split_product_need(content)
        if not need_block:
            continue
        meta = row.get("meta", {})
        needs.append(Need(
            row_id=i,
            text=need_block,
            short=_need_sentence(need_block),
            tension=meta.get("tension", "—"),
            persona=meta.get("persona", "—"),
            seed_asin=meta.get("asin", ""),
            seed_judge_verdict=row.get("judge_verdict") or row.get("reference_verdict") or "—",
        ))
    return needs


def load_products() -> list[Product]:
    """All test rows as candidate products."""
    prods = []
    for row in _load_test_rows():
        content = _user_content(row)
        product_block, need_block = _split_product_need(content)
        if not product_block:
            continue
        meta = row.get("meta", {})
        prods.append(Product(
            asin=meta.get("asin", ""),
            title=_title_from_block(product_block),
            product_block=product_block,
            orig_need=_need_sentence(need_block),
            orig_judge_verdict=row.get("judge_verdict") or row.get("reference_verdict") or "—",
        ))
    return prods


def sample_candidates(products: list[Product], n: int, *, seed: int = 13,
                      exclude_asin: Optional[str] = None) -> list[Product]:
    """Pick n candidate products deterministically (so arm swaps judge the SAME set)."""
    pool = [p for p in products if p.asin != exclude_asin]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n]


# --- scenarios ----------------------------------------------------------------------
# A SCENARIO is one shopper need judged against several products. Every (need, product) pair is
# rendered in the exact production prompt (stage-1 build_prompt_messages), so the arms see the
# same input shape they were trained and evaluated on.
AUX_MODEL_ID = "qwen.qwen3-32b-v1:0"   # stage 1's need generator (1-data-prep, AUX_MODEL_ID)
_SENTINEL = "\u0000PRODUCT\u0000"


def need_block_for(sentence: str) -> str:
    """The production need block ("Shopper need: ...\n\nReason step by step ...") for a sentence,
    derived from stage-1 build_prompt_messages so the wording can never drift."""
    content = DP.build_prompt_messages(_SENTINEL, sentence.strip())[0]["content"]
    return content[content.index(NEED_MARKER):]


@dataclass
class Scenario:
    sid: str                    # stable id (results are cached per scenario)
    source: str                 # "holdout" | "generated" | "custom"
    need: str                   # the shopper need sentence
    products: list              # list[Product]
    known_gt: dict              # asin -> stored judge verdict (holdout pairings only)
    meta: dict                  # tension / persona / steered target, for display

    @property
    def need_text(self) -> str:
        return need_block_for(self.need)

    def prompt(self, p: "Product") -> str:
        return f"{p.product_block}\n\n{self.need_text}"


def _unique_products(products: list) -> list:
    seen, out = set(), []
    for p in products:
        if p.asin not in seen:
            seen.add(p.asin); out.append(p)
    return out


def _others(products, k, rng, exclude):
    pool = [p for p in _unique_products(products) if p.asin not in exclude]
    rng.shuffle(pool)
    return pool[:k]


def random_holdout_scenario(n_products: int, *, seed: Optional[int] = None,
                            tension: Optional[str] = None, persona: Optional[str] = None) -> Scenario:
    """A REAL held-out need with its original product (which has a stored judge label), plus
    n_products-1 other held-out products."""
    rng = random.Random(seed)
    rows = _load_test_rows()
    idx = [i for i, r in enumerate(rows)
           if (not tension or r.get("meta", {}).get("tension") == tension)
           and (not persona or r.get("meta", {}).get("persona") == persona)]
    if not idx:
        raise ValueError("no held-out scenario matches that tension/persona filter")
    row = rows[rng.choice(idx)]
    pblock, nblock = _split_product_need(_user_content(row))
    meta = row.get("meta", {})
    seed_p = Product(asin=meta.get("asin", "seed"), title=_title_from_block(pblock), product_block=pblock,
                     orig_need=_need_sentence(nblock), orig_judge_verdict=row.get("judge_verdict") or "—")
    prods = [seed_p] + _others(load_products(), n_products - 1, rng, {seed_p.asin})
    gt = {seed_p.asin: row["judge_verdict"]} if row.get("judge_verdict") else {}
    return Scenario(sid=f"holdout-{rows.index(row)}-{n_products}-{seed}", source="holdout",
                    need=_need_sentence(nblock), products=prods, known_gt=gt,
                    meta={"tension": meta.get("tension"), "persona": meta.get("persona")})


def generate_scenario(n_products: int, bedrock, *, seed: Optional[int] = None,
                      tension: Optional[str] = None, persona: Optional[str] = None,
                      target: Optional[str] = None, gen_fn: Optional[Callable] = None) -> Scenario:
    """A NEW need written by stage 1's generator (NEED_SYS + need_prompt, Qwen3-32B, temp 0.7) for a
    random held-out product. `target` STEERS the class the generator aims for, exactly as in stage 1;
    it is NOT ground truth (the verdict judge labels every pair)."""
    rng = random.Random(seed)
    prods = _unique_products(load_products())
    anchor = rng.choice(prods)
    t = next((x for x in DP.TENSIONS if x[0] == tension), None) or rng.choice(DP.TENSIONS)
    per = persona or rng.choice(DP.PERSONAS)
    tg = next((x for x in DP.TARGET_MIX if x[0] == target), None) or rng.choice(DP.TARGET_MIX)
    block = anchor.product_block
    block = block[len("Product:"):].strip() if block.startswith("Product:") else block
    user = DP.need_prompt_from_block(block, t, per, tg)
    if gen_fn is None:
        from bedrock import qwen_chat
        need = qwen_chat(bedrock, AUX_MODEL_ID, DP.NEED_SYS, user, temperature=0.7)
    else:
        need = gen_fn(DP.NEED_SYS, user)
    need = " ".join((need or "").split()).strip().strip('"')
    if not need:
        raise RuntimeError("the need generator returned an empty need — try again")
    others = _others(prods, n_products - 1, rng, {anchor.asin})
    return Scenario(sid=f"gen-{abs(hash(need)) % 10**10}-{n_products}", source="generated", need=need,
                    products=[anchor] + others, known_gt={},
                    meta={"tension": t[0], "persona": per, "steered_target": tg[0], "anchor_asin": anchor.asin})


def custom_product(text: str, idx: int = 1) -> Product:
    """A user-pasted product record (free text or the 'Title: ... / Features: ...' layout)."""
    body = text.strip()
    if body.startswith("Product:"):
        body = body[len("Product:"):].strip()
    block = f"Product:\n{body}"
    return Product(asin=f"custom-{idx}", title=_title_from_block(block) if "title:" in body.lower()
                   else textwrap_short(body, 60), product_block=block, orig_need="—", orig_judge_verdict="—")


def textwrap_short(s: str, width: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= width else s[: width - 1] + "…"


def custom_scenario(need: str, n_catalog_products: int, *, custom_products: Optional[list] = None,
                    seed: Optional[int] = None) -> Scenario:
    """The user's own need, judged against their pasted product(s) and/or n random catalog products."""
    if not need.strip():
        raise ValueError("type a shopper need first")
    rng = random.Random(seed)
    prods = list(custom_products or []) + _others(load_products(), n_catalog_products, rng, set())
    if not prods:
        raise ValueError("add at least one product (paste one, or pick catalog products)")
    key = abs(hash((need, tuple(p.product_block for p in prods)))) % 10**10
    return Scenario(sid=f"custom-{key}", source="custom", need=need.strip(), products=prods,
                    known_gt={}, meta={})


def resize_scenario(sc: Scenario, n_products: int) -> Scenario:
    """Same need, n_products products: keeps the existing products in order (so the held-out seed
    product and any pasted products stay), trims from the end or adds random catalog products.
    Returns a NEW Scenario (new sid) so cached results for the old product set aren't reused."""
    n = max(1, int(n_products))
    keep = sc.products[:n]
    base_id = sc.sid.split("#")[0]
    rng = random.Random(f"{base_id}:{n}")
    extra = _others(load_products(), n - len(keep), rng, {p.asin for p in sc.products}) if n > len(keep) else []
    prods = keep + extra
    return Scenario(sid=f"{base_id}#{n}", source=sc.source, need=sc.need, products=prods,
                    known_gt={a: v for a, v in sc.known_gt.items() if a in {p.asin for p in prods}}, meta=dict(sc.meta))


# --- ground truth -------------------------------------------------------------------
@dataclass
class Truth:
    verdict: Optional[str]
    source: str                 # "stored judge label" | "live judge" | "judge failed"


def label_ground_truth(scenario: Scenario, bedrock, *, concurrency: int = 8,
                       judge_fn: Optional[Callable] = None, existing: Optional[dict] = None) -> dict:
    """asin -> Truth. Stored judge labels are reused; every other pair is labeled LIVE by the
    pipeline's verdict judge (kd_eval.VERDICT_JUDGE_MODEL_ID + VERDICT_JUDGE_SYS — the same
    arbiter, prompt and parse stage 2a uses to produce judge_verdict)."""
    import re
    from concurrent.futures import ThreadPoolExecutor
    out = {a: Truth(v, "stored judge label") for a, v in scenario.known_gt.items()}
    out.update({a: t for a, t in (existing or {}).items()                      # already labeled: reuse
                if a in {p.asin for p in scenario.products} and a not in out and t.verdict})
    todo = [p for p in scenario.products if p.asin not in out]
    if judge_fn is None:
        from bedrock import judge_chat

        def judge_fn(content):
            return judge_chat(bedrock, E.VERDICT_JUDGE_MODEL_ID, E.VERDICT_JUDGE_SYS, content)

    def one(p):
        try:
            m = re.search(r"(good_fit|partial_fit|poor_fit)", (judge_fn(scenario.prompt(p)) or "").lower())
            return p.asin, Truth(m.group(1) if m else None, "live judge" if m else "judge failed")
        except Exception as e:  # noqa: BLE001
            return p.asin, Truth(None, f"judge failed ({type(e).__name__})")
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        for asin, t in ex.map(one, todo):
            out[asin] = t
    return out


# --- scoring ------------------------------------------------------------------------
@dataclass
class Judgement:
    product: Product
    verdict: Optional[str]      # good_fit / partial_fit / poor_fit / None (unparseable)
    reasoning: str
    raw: str
    error: Optional[str] = None
    truth: Optional[str] = None
    correct: Optional[bool] = None   # None when there is no ground truth for this pair
    quality: Optional[dict] = None   # per-answer quality-judge record (optional)


@dataclass
class ArmResult:
    arm: Arm
    judgements: list
    seconds: float
    quality: Optional[dict] = None   # kd_eval.quality_rollup over this arm's answers (optional)

    @property
    def scored(self):
        return [j for j in self.judgements if j.correct is not None]

    @property
    def n_correct(self):
        return sum(1 for j in self.scored if j.correct)

    @property
    def accuracy(self) -> Optional[float]:
        return self.n_correct / len(self.scored) if self.scored else None

    @property
    def n_unparseable(self):
        return sum(1 for j in self.judgements if j.verdict is None)

    @property
    def n_errors(self):
        return sum(1 for j in self.judgements if j.error)


_VERDICT_RANK = {"good_fit": 0, "partial_fit": 1, "poor_fit": 2, None: 3}


@lru_cache(maxsize=4)
def _renderer(student_model_id: str):
    """Chat-template renderer with the production verdict format hint (cached per model)."""
    return S.chat_template_renderer(student_model_id, format_hint=VERDICT_FORMAT_HINT)


def run_arm(scenario: Scenario, arm: Arm, cfg: DemoConfig, truth: dict, *, runtime_client=None,
            max_new_tokens: int = 1024, concurrency: int = 16, score_fn: Optional[Callable] = None,
            quality_bedrock=None, quality_fn: Optional[Callable] = None) -> ArmResult:
    """Judge every product in the scenario with `arm` (live on the shared endpoint), mark each
    answer correct/incorrect against `truth`, and optionally score reasoning quality with the
    SHARED quality judge (kd_eval.judge_answers — the same axes the pipeline reports)."""
    import time
    rows = [{"messages": [{"role": "user", "content": scenario.prompt(p)}]} for p in scenario.products]
    ic = cfg.ic_for(arm)
    t0 = time.time()
    if score_fn is None:
        import boto3
        rt = runtime_client or boto3.client("sagemaker-runtime", region_name=cfg.region)
        texts, errors = S.score_endpoint(
            rt, cfg.base_endpoint_name, rows, inference_component=ic,
            apply_chat_template=_renderer(cfg.student_model_id), max_new_tokens=max_new_tokens,
            temperature=0.0, gen_params=GEN_PARAMS, concurrency=concurrency, progress=False,
            return_errors=True)
    else:
        texts, errors = score_fn(rows, ic)
    secs = time.time() - t0

    js = []
    for p, text, err in zip(scenario.products, texts, errors):
        reasoning, verdict = E.split_verdict(text or "")
        t = truth.get(p.asin)
        tv = t.verdict if t else None
        js.append(Judgement(product=p, verdict=verdict, reasoning=reasoning, raw=text or "", error=err,
                            truth=tv, correct=(verdict == tv) if tv else None))

    res = ArmResult(arm=arm, judgements=js, seconds=secs)
    if quality_bedrock is not None or quality_fn is not None:
        add_quality(scenario, res, quality_bedrock, quality_fn=quality_fn, concurrency=min(concurrency, 8))
    return res


def add_quality(scenario: Scenario, res: ArmResult, bedrock, *, quality_fn: Optional[Callable] = None,
                concurrency: int = 8) -> ArmResult:
    """Score the reasoning of an arm's EXISTING answers with the pipeline's shared quality judge
    (kd_eval.judge_answers: QUALITY_JUDGE_SYS, groundedness / completeness / calibration /
    reasoning_quality + evidence arrays) — no model re-run. Sets per-answer j.quality and the arm
    rollup res.quality (kd_eval.quality_rollup), the same aggregation the stage notebooks report."""
    from seqkd_utils import parse_json_block
    call = quality_fn or E.make_judge_call(bedrock)
    recs = E.judge_answers([scenario.prompt(j.product) for j in res.judgements], [j.raw for j in res.judgements],
                           [j.truth for j in res.judgements], judge_call=call, arm=res.arm.label,
                           parse_json=parse_json_block, concurrency=concurrency, progress=False)
    for j, r in zip(res.judgements, recs):
        j.quality = r
    res.quality = E.quality_rollup(recs)
    return res


def top_good_fits(judgements: list, k: int = 3) -> list:
    """The arm's top-k picks: good_fit first, then partial, then poor (stable within a tier)."""
    return sorted(judgements, key=lambda j: _VERDICT_RANK.get(j.verdict, 3))[:k]


# --- cumulative scoreboard -----------------------------------------------------------
def cumulative_scores(results_by_sid: dict, history: list) -> list:
    """Totals per technique across the scenarios run this session.

    Each scenario counts ONCE: resizing creates new sids ("<base>#<n>"), so only the most recently run
    product set of each base scenario is used. Per technique: correct / scored answers (+ Wilson 95% CI),
    scenarios entered, scenarios won (highest accuracy; ties all win), and mean reasoning score over
    the answers that were graded."""
    from seqkd_utils import wilson
    latest = {}
    for sid in history:                       # history is in run order -> last one wins per base
        latest[sid.split("#")[0]] = sid
    tot = {}
    for sid in latest.values():
        arms = results_by_sid.get(sid, {})
        accs = {k: r.accuracy for k, r in arms.items() if r.accuracy is not None and not r.arm.reference}
        best = max(accs.values()) if accs else None
        for k, r in arms.items():
            t = tot.setdefault(k, {"arm": r.arm, "correct": 0, "scored": 0, "scenarios": 0, "wins": 0, "rq": []})
            t["correct"] += r.n_correct; t["scored"] += len(r.scored); t["scenarios"] += 1
            t["wins"] += int(best is not None and accs.get(k) == best)
            t["rq"] += [j.quality["reasoning_quality"] for j in r.judgements
                        if j.quality and not j.quality.get("judge_failed") and j.quality.get("reasoning_quality") is not None]
    out = []
    for t in tot.values():
        lo, hi = wilson(t["correct"], t["scored"]) if t["scored"] else (None, None)
        out.append({"arm": t["arm"], "correct": t["correct"], "scored": t["scored"],
                    "accuracy": t["correct"] / t["scored"] if t["scored"] else None, "ci": (lo, hi),
                    "scenarios": t["scenarios"], "wins": t["wins"],
                    "reasoning": sum(t["rq"]) / len(t["rq"]) if t["rq"] else None, "n_graded": len(t["rq"])})
    return sorted(out, key=lambda x: (x["arm"].reference, x["accuracy"] is not None, x["accuracy"] or 0,
                                      x["reasoning"] or 0), reverse=True)   # reference (teacher) row first


def run_teacher(scenario: Scenario, cfg: DemoConfig, truth: dict, bedrock, *, concurrency: int = 8) -> ArmResult:
    """Answer the scenario with the stage-2 teacher exactly as stage 2a did: Bedrock teacher id from
    teacher_config.json, its own rubric (teacher.teacher_sys_for), the same user prompt the students see."""
    from concurrent.futures import ThreadPoolExecutor
    from bedrock import qwen_chat
    _stage2 = os.path.join(_REPO, "2-teacher-student-selection")
    if _stage2 not in sys.path:
        sys.path.insert(0, _stage2)
    from teacher import teacher_sys_for
    tid = cfg.teacher_id
    if not tid:
        raise ValueError("no teacher_id in teacher_config.json")
    system = teacher_sys_for(tid)

    def score(rows, _ic):
        def one(row):
            try:
                return qwen_chat(bedrock, tid, system, row["messages"][0]["content"], temperature=0.0, max_tokens=4000), None
            except Exception as e:  # noqa: BLE001
                return "", f"{type(e).__name__}: {str(e)[:120]}"
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            out = list(ex.map(one, rows))
        return [t for t, _ in out], [e for _, e in out]

    return run_arm(scenario, teacher_arm(cfg), cfg, truth, score_fn=score)
