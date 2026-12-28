#!/usr/bin/env python
"""
Build a REAL-data evaluation set from public user->LLM prompt datasets, labeled by a strong
Bedrock model into the inference-routing taxonomy.

Samples first-turn user messages from WildChat or LMSYS-Chat (real prompts people actually
sent to chatbots), wraps each in the structured-lite state, labels the four questions with
the stronger model (the same rubric the dataset was built with), and writes a
`development.jsonl` you can drop into the eval as a real-data test set.

Honest scope: chat logs carry no gateway metadata (tools, attached context), so these rows
are almost all `chat` or `code` with `attached_tools=[]` and `context_docs_tokens=0`. That
makes this a real-data test of the **chat-vs-code boundary** — exactly the new `code` route
the fine-tune targets. It does NOT exercise rag/summarize/agent (those need a real gateway).

Prereqs: an HF token in the environment (`HF_TOKEN`, or `huggingface-cli login`) AND you must
accept the dataset's terms on its Hugging Face page (both are gated). Prompts are read over the
HF datasets-server REST API — no `datasets`/pyarrow install needed. Labeling needs Bedrock access.

Usage:
    python build_realdata_eval.py --dry-run
    python build_realdata_eval.py --dataset wildchat --n 300 --out out/real \
        --s3 s3://<bucket>/decider/realeval/v1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
import urllib.parse
import urllib.request

import generate as G
import recordlib as R
from bedrock_client import DEFAULT_REGION, DEFAULT_VERIFY_MODEL

LOG = logging.getLogger("datagen.realdata")

# We read rows over the Hugging Face datasets-server REST API rather than the `datasets`
# library, so there is no pyarrow/numpy dependency to fight with the training env.
DS_SERVER = "https://datasets-server.huggingface.co"

DATASETS = {
    # name -> (hf_id, conversation_field, language_field)
    "wildchat": ("allenai/WildChat-1M", "conversation", "language"),
    "lmsys": ("lmsys/lmsys-chat-1m", "conversation", "language"),
}


def _first_user_text(row, conv_field) -> str | None:
    conv = row.get(conv_field)
    if not isinstance(conv, list):
        return None
    for turn in conv:
        if isinstance(turn, dict) and turn.get("role") == "user":
            c = turn.get("content")
            return c if isinstance(c, str) else None
    return None


def _hf_headers() -> dict:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _get_json(url: str, retries: int = 7) -> dict:
    """GET JSON with exponential backoff on rate-limit / transient errors (429/5xx),
    honoring Retry-After when the server sends it."""
    import urllib.error

    delay = 2.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_hf_headers())
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            retryable = e.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == retries - 1:
                raise
            ra = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
            wait = float(ra) if (ra and str(ra).isdigit()) else delay
            wait = min(wait, 30)
            LOG.info("datasets-server HTTP %s; backing off %.0fs (attempt %d/%d)",
                     e.code, wait, attempt + 1, retries)
            time.sleep(wait)
            delay = min(delay * 2, 30)
        except Exception:  # noqa: BLE001 — transient network; back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"gave up fetching {url}")


def _first_config_split(hf_id: str) -> tuple[str, str]:
    data = _get_json(f"{DS_SERVER}/splits?dataset={urllib.parse.quote(hf_id)}")
    splits = data.get("splits", [])
    train = next((s for s in splits if s.get("split") == "train"), splits[0])
    return train["config"], train["split"]


def _num_rows(hf_id: str, config: str) -> int:
    try:
        size = _get_json(f"{DS_SERVER}/size?dataset={urllib.parse.quote(hf_id)}&config={config}")
        return int(size["size"]["config"]["num_rows"])
    except Exception:  # noqa: BLE001
        return 100_000


def sample_prompts(dataset: str, n: int, seed: int, max_chars: int,
                   english_only: bool) -> list[str]:
    """Sample distinct first-turn user prompts via the HF datasets-server REST API.

    Reads pages of up to 100 rows at random offsets — diverse without downloading the whole
    dataset, and with no `datasets`/pyarrow dependency. Both datasets are gated, so an HF
    token (with the dataset terms accepted on its HF page) must be set in the environment.
    """
    hf_id, conv_field, lang_field = DATASETS[dataset]
    if not _hf_headers():
        raise SystemExit("set HF_TOKEN (and accept the dataset terms on its Hugging Face page) "
                         "before sampling a gated dataset.")
    config, split = _first_config_split(hf_id)
    total = _num_rows(hf_id, config)
    LOG.info("%s: config=%s split=%s num_rows~%d", hf_id, config, split, total)

    rng = random.Random(seed)
    length = 100
    pool, seen = [], set()
    attempts, want_pool = 0, n * 4
    while len(pool) < want_pool and attempts < want_pool + 300:
        attempts += 1
        offset = rng.randint(0, max(0, total - length))
        url = (f"{DS_SERVER}/rows?dataset={urllib.parse.quote(hf_id)}"
               f"&config={config}&split={split}&offset={offset}&length={length}")
        try:
            data = _get_json(url)
        except Exception as e:  # noqa: BLE001
            LOG.warning("rows fetch failed (%s); retrying", e)
            time.sleep(1.0)
            continue
        for item in data.get("rows", []):
            row = item.get("row", {})
            if english_only and row.get(lang_field) not in (None, "English", "en"):
                continue
            text = _first_user_text(row, conv_field)
            if not text:
                continue
            text = text.strip()
            if not (8 <= len(text) <= max_chars):
                continue
            key = R.state_key(text)
            if key in seen:
                continue
            seen.add(key)
            pool.append(text)
    rng.shuffle(pool)
    chosen = pool[:n]
    LOG.info("sampled %d distinct prompts (pool of %d, %d page fetches)",
             len(chosen), len(pool), attempts)
    return chosen


# --------------------------------------------------------------------------- mixed real sources
# One real source per class, so every workload class has real support (chat logs alone are
# almost all chat/code). The strong model still labels every row — the source only biases the
# candidate pool toward the intended class; the gold label is what we keep.
def _extract_wildchat(row):
    t = _first_user_text(row, "conversation")
    return ({"prompt": t, "attached_tools": [], "declared_max_tokens": 512,
             "context_docs_tokens": 0} if t else None)


def _extract_codealpaca(row):
    instr = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    if not instr:
        return None
    return {"prompt": instr + (f"\n\n{inp}" if inp else ""), "attached_tools": [],
            "declared_max_tokens": 512, "context_docs_tokens": 0}


def _extract_msmarco(row):
    q = (row.get("query") or "").strip()
    passages = row.get("passages") or {}
    texts = passages.get("passage_text") if isinstance(passages, dict) else None
    if not q or not texts:
        return None
    return {"prompt": q, "attached_tools": [], "declared_max_tokens": 256,
            "context_docs_tokens": max(500, len(" ".join(texts)) // 4)}


def _extract_hotpotqa(row):
    # HotpotQA: a question grounded in multi-paragraph Wikipedia context -> rag.
    # Used as an OUT-OF-DISTRIBUTION rag source (training rag = MS MARCO), to check the
    # fine-tune learned the chat-vs-rag boundary rather than memorizing MS MARCO phrasing.
    q = (row.get("question") or "").strip()
    ctx = row.get("context") or {}
    text = ""
    if isinstance(ctx, dict):
        parts = []
        for group in (ctx.get("sentences") or []):
            parts.extend(group if isinstance(group, list) else [str(group)])
        text = " ".join(parts)
    if not text:
        text = str(ctx)
    if not q or len(text) < 200:
        return None
    return {"prompt": q, "attached_tools": [], "declared_max_tokens": 256,
            "context_docs_tokens": max(500, len(text) // 4)}


def _extract_summary_doc(row):
    # works for govreport ("report"), xsum ("document"), cnn_dailymail ("article")
    art = (row.get("report") or row.get("document") or row.get("article") or "").strip()
    if len(art) < 400:
        return None
    return {"prompt": "Summarize the attached document.", "attached_tools": [],
            "declared_max_tokens": 512, "context_docs_tokens": max(4000, len(art) // 4)}


def _extract_xlam(row):
    q = (row.get("query") or "").strip()
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:  # noqa: BLE001
            tools = []
    names = [t.get("name") for t in tools if isinstance(t, dict) and t.get("name")] \
        if isinstance(tools, list) else []
    if not q or not names:
        return None
    return {"prompt": q, "attached_tools": names[:6], "declared_max_tokens": 1024,
            "context_docs_tokens": 0}


# class -> (hf dataset id, config or None, extractor)
MIX_SOURCES = {
    "chat":      ("allenai/WildChat-1M", None, _extract_wildchat),
    "code":      ("sahil2801/CodeAlpaca-20k", None, _extract_codealpaca),
    "rag":       ("microsoft/ms_marco", "v2.1", _extract_msmarco),
    "summarize": ("ccdv/govreport-summarization", None, _extract_summary_doc),
    "agent":     ("Salesforce/xlam-function-calling-60k", None, _extract_xlam),
}

# Selectable rag sources. Default msmarco; use hotpotqa for an out-of-distribution rag eval
# (train rag = MS MARCO) to confirm the fine-tune generalizes the chat-vs-rag boundary.
RAG_SOURCES = {
    "msmarco":  ("microsoft/ms_marco", "v2.1", _extract_msmarco),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", _extract_hotpotqa),
}


def _config_split(hf_id, config=None):
    if config:
        try:
            data = _get_json(f"{DS_SERVER}/splits?dataset={urllib.parse.quote(hf_id)}")
            for s in data.get("splits", []):
                if s.get("config") == config:
                    return config, s.get("split", "train")
        except Exception:  # noqa: BLE001
            pass
        return config, "train"
    return _first_config_split(hf_id)


def sample_states(hf_id, config, extract, want, seed, max_chars, english_only, budget=240):
    """Sample `want` distinct state dicts from a source via the datasets-server REST API."""
    cfg, split = _config_split(hf_id, config)
    total = _num_rows(hf_id, cfg)
    rng = random.Random(seed)
    out, seen, attempts, fails = [], set(), 0, 0
    deadline = time.time() + budget  # per-source wall-clock budget so one slow source can't stall
    while len(out) < want and attempts < want + 400:
        if time.time() > deadline:
            LOG.warning("%s: time budget hit; returning %d states", hf_id, len(out))
            break
        attempts += 1
        offset = rng.randint(0, max(0, total - 100))
        url = (f"{DS_SERVER}/rows?dataset={urllib.parse.quote(hf_id)}"
               f"&config={cfg}&split={split}&offset={offset}&length=100")
        try:
            data = _get_json(url)
            fails = 0
        except Exception as e:  # noqa: BLE001 — _get_json already backed off and retried
            fails += 1
            if fails >= 4:
                LOG.warning("%s: giving up after repeated fetch failures (%s); returning %d states",
                            hf_id, e, len(out))
                break
            time.sleep(min(30.0, 3.0 * fails))
            continue
        time.sleep(0.4)  # be gentle with the datasets-server rate limit
        for item in data.get("rows", []):
            row = item.get("row", {})
            if english_only and row.get("language") not in (None, "English", "en"):
                continue
            st = extract(row)
            if not st or not st.get("prompt"):
                continue
            if len(st["prompt"]) > max_chars:
                st["prompt"] = st["prompt"][:max_chars]
            k = R.state_key(st)
            if k in seen:
                continue
            seen.add(k)
            out.append(st)
            if len(out) >= want:
                break
    LOG.info("%s: sampled %d states (%d fetches)", hf_id, len(out), attempts)
    return out


def label_states(chat, model, spec, states, batch, concurrency) -> list[dict]:
    """Label each state's four questions with the strong model; keep valid records."""
    chunks = [states[i:i + batch] for i in range(0, len(states), batch)]
    prompts = [G.build_verify_prompt(spec, c) for c in chunks]
    texts = G._run_concurrent(chat, model, G.VERIFY_SYSTEM, prompts, concurrency, 0.0)

    records = []
    for chunk, text in zip(chunks, texts):
        by_idx = {}
        for obj in G.parse_json_objects(text):
            if "i" in obj and isinstance(obj.get("labels"), dict):
                by_idx[int(obj["i"])] = obj["labels"]
        for j, state in enumerate(chunk):
            labels = by_idx.get(j)
            if not labels:
                continue
            rec = R.assemble_record(spec, state, labels)
            if not R.validate_record(rec, spec):
                records.append(rec)
    LOG.info("labeled %d/%d states into valid records", len(records), len(states))
    return records


def write_audit(path, records, primary, n=50):
    import csv

    cols = ["workload", "tier", "complexity", "long_context", "prompt"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["human_correction (optional)"])
        for r in records[:n]:
            q = r["questions"]
            prompt = r["state"]["prompt"] if isinstance(r["state"], dict) else str(r["state"])
            w.writerow([q["workload"]["label"], q["tier"]["label"], q["complexity"]["label"],
                        q["long_context"]["label"], prompt[:160], ""])
    LOG.info("wrote audit sample -> %s (hand-check these to report human-vs-model agreement)", path)


def _finish(out_dir, dev, cal, spec, primary, audit_n, s3_prefix, train=None):
    os.makedirs(out_dir, exist_ok=True)
    R.write_jsonl(os.path.join(out_dir, "development.jsonl"), dev)
    if cal:
        R.write_jsonl(os.path.join(out_dir, "calibration.jsonl"), cal)
    if train:
        R.write_jsonl(os.path.join(out_dir, "train.jsonl"), train)
    with open(os.path.join(out_dir, "workload.json"), "w") as f:
        json.dump(R.workload_json(spec), f, indent=2)
    if audit_n:
        write_audit(os.path.join(out_dir, "audit.csv"), dev, primary, audit_n)
    LOG.info("real-data: development=%d calibration=%d train=%d",
             len(dev), len(cal), len(train or []))
    LOG.info("development %s balance = %s", primary, R.option_balance(dev, primary))
    if cal:
        LOG.info("calibration %s balance = %s", primary, R.option_balance(cal, primary))
    if train:
        LOG.info("train %s balance = %s", primary, R.option_balance(train, primary))
    if s3_prefix:
        import boto3
        s3 = boto3.client("s3")
        bucket, _, prefix = s3_prefix[len("s3://"):].partition("/")
        files = ["development.jsonl", "workload.json"]
        if cal:
            files.append("calibration.jsonl")
        if train:
            files.append("train.jsonl")
        for fn in files:
            s3.upload_file(os.path.join(out_dir, fn), bucket, f"{prefix.rstrip('/')}/{fn}")
            LOG.info("uploaded %s -> %s/%s", fn, s3_prefix, fn)


def _build_mix(chat, args, spec, primary):
    """Sample candidates per class from a real source each, label all with the strong model,
    bucket by the gold label, and split into per-class dev + calibration."""
    if not _hf_headers():
        raise SystemExit("set HF_TOKEN (and accept the WildChat terms) before --mix.")
    classes = list(spec["questions"][primary]["criteria"])
    tr_n = getattr(args, "train_per_class", 0)
    cand = int((args.per_class + args.cal_per_class + tr_n) * 1.6) + 5

    states = []
    for cls in classes:
        src = MIX_SOURCES.get(cls)
        if not src:
            LOG.warning("no mix source for class %r; skipping", cls)
            continue
        hf_id, config, extract = src
        LOG.info("mix: ~%d candidates for '%s' from %s", cand, cls, hf_id)
        states.extend(sample_states(hf_id, config, extract, cand, args.seed,
                                    args.max_chars, english_only=(cls == "chat"),
                                    budget=args.source_budget))
        time.sleep(2.0)  # let the shared datasets-server rate limit recover between sources

    LOG.info("mix: labeling %d candidate states with %s", len(states), args.model)
    records = label_states(chat, args.model, spec, states, args.batch, args.concurrency)

    buckets = {}
    for r in records:
        buckets.setdefault(r["questions"][primary]["label"], []).append(r)
    rng = random.Random(args.seed)
    dev, cal, train = [], [], []
    for cls in classes:
        b = buckets.get(cls, [])
        rng.shuffle(b)
        # dev/cal keep the same leading slices as a train_per_class=0 build (reproducible eval);
        # the real TRAIN slice is carved after them, so train is disjoint from dev and cal.
        d = b[: args.per_class]
        c = b[args.per_class: args.per_class + args.cal_per_class]
        t = b[args.per_class + args.cal_per_class:
              args.per_class + args.cal_per_class + tr_n]
        dev += d
        cal += c
        train += t
        LOG.info("mix: '%s' -> %d dev, %d cal, %d train (from %d labeled)",
                 cls, len(d), len(c), len(t), len(b))
    rng.shuffle(dev)
    rng.shuffle(cal)
    rng.shuffle(train)
    return train, dev, cal


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", default=os.path.join(os.path.dirname(__file__), "spec_inference_routing.json"))
    p.add_argument("--dataset", choices=list(DATASETS), default="wildchat",
                   help="single-source mode (chat/code only); use --mix for all classes")
    p.add_argument("--mix", action="store_true",
                   help="MIXED real sources, one per class (chat=WildChat, code=CodeAlpaca, "
                        "rag=MS MARCO, summarize=GovReport, agent=xLAM) so every class has "
                        "real support; the strong model labels everything and we bucket by the gold label")
    p.add_argument("--per-class", type=int, default=100, help="--mix: development rows per class")
    p.add_argument("--cal-per-class", type=int, default=50, help="--mix: calibration rows per class")
    p.add_argument("--train-per-class", type=int, default=0,
                   help="--mix: real TRAINING rows per class, carved disjoint from dev+cal "
                        "(0 = eval-only, the default). Use to build real training data to mix "
                        "with synthetic, e.g. 200.")
    p.add_argument("--rag-source", choices=list(RAG_SOURCES), default="msmarco",
                   help="--mix: which dataset supplies the rag class. Use hotpotqa for an "
                        "out-of-distribution rag eval when the model was trained on msmarco rag.")
    p.add_argument("--source-budget", type=int, default=240,
                   help="--mix: per-source seconds before giving up (raise when the HF "
                        "datasets-server is flaky, e.g. 600)")
    p.add_argument("--n", type=int, default=300, help="single-source: development rows")
    p.add_argument("--n-cal", type=int, default=150,
                   help="single-source: real calibration rows held out from dev (0 = dev only)")
    p.add_argument("--model", default=DEFAULT_VERIFY_MODEL, help="strong Bedrock model used to label")
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--max-chars", type=int, default=4000, help="truncate prompts longer than this")
    p.add_argument("--all-languages", action="store_true", help="keep non-English prompts too")
    p.add_argument("--default-max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "out", "real"))
    p.add_argument("--audit", type=int, default=50, help="rows to write to audit.csv for a human check")
    p.add_argument("--s3", default="", help="optional s3://.../data prefix to upload dev + workload")
    p.add_argument("--dry-run", action="store_true", help="show the label prompt + a fake record; no network")
    args = p.parse_args()

    spec = R.load_spec(args.spec)
    primary = R.primary_question(spec)

    if args.rag_source != "msmarco":
        MIX_SOURCES["rag"] = RAG_SOURCES[args.rag_source]
        LOG.info("mix: rag source -> %s (out-of-distribution rag eval)", MIX_SOURCES["rag"][0])

    def to_state(text):
        return {"prompt": text, "attached_tools": [],
                "declared_max_tokens": args.default_max_tokens, "context_docs_tokens": 0}

    if args.dry_run:
        sample_state = to_state("write a python function that reverses a linked list")
        print("=" * 80, "\nLABEL PROMPT (sent to the strong model)\n", "=" * 80)
        print(G.build_verify_prompt(spec, [sample_state]))
        print("\n", "=" * 80, "\nASSEMBLED RECORD (given labels {workload:code,...})\n", "=" * 80)
        rec = R.assemble_record(spec, sample_state,
                                {"workload": "code", "tier": "mid", "complexity": 1,
                                 "long_context": False})
        print(json.dumps(rec, indent=2)[:900])
        mode = "mix (one real source per class)" if args.mix else f"single-source {args.dataset}"
        print(f"\n[plan] mode={mode} model={args.model} region={args.region}")
        if args.mix:
            print("[plan] sources:", {c: s[0] for c, s in MIX_SOURCES.items()})
            print(f"[plan] per_class dev={args.per_class} cal={args.cal_per_class} "
                  f"train={args.train_per_class}")
        return

    from bedrock_client import BedrockChat
    chat = BedrockChat(region=args.region)

    train = []
    if args.mix:
        train, dev, cal = _build_mix(chat, args, spec, primary)
    else:
        total = args.n + max(0, args.n_cal)
        prompts = sample_prompts(args.dataset, total, args.seed, args.max_chars,
                                 english_only=not args.all_languages)
        records = label_states(chat, args.model, spec, [to_state(t) for t in prompts],
                               args.batch, args.concurrency)
        dev = records[: args.n]
        cal = records[args.n: args.n + args.n_cal] if args.n_cal else []

    _finish(args.out_dir, dev, cal, spec, primary, args.audit, args.s3, train=train)


if __name__ == "__main__":
    main()
