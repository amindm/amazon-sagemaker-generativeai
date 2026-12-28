"""
Phase 3 — Evaluate: released model (zero-shot) vs fine-tuned (calibrated).

Runs each model on the held-out development split and, per question, records the predicted
option, its confidence, and the full distribution. Scores with decider_metrics (accuracy,
Brier, ECE, coverage@error, confident errors) and writes:

    metrics.json / metrics.csv   per-model summaries (headline table)
    per_question.json            metrics broken out by question id
    reliability.png              reliability diagram (the money-shot chart)
    comparison.png               metrics bar chart
    samples.json                 a few dev rows with each model's answer

The baseline is the SAME released checkpoint, served zero-shot but calibrated on the
user's calibration slice — the fair "best you can do without fine-tuning" number.
"""
from __future__ import annotations

import json
import logging
import os

import common
import decider_data as D
import decider_infer as I
import decider_metrics as M

LOG = logging.getLogger("decider-job.eval")


def _collect_predictions(model_path, dev_rows, workload) -> list[dict]:
    """Return a flat list of per-(row,question) prediction dicts for metrics."""
    preds = []
    with I.Decider(model_path) as dec:
        for r in dev_rows:
            spec = I.strip_labels(r["questions"])
            ans = dec.predict(r["state"], spec)
            for qid, q in r["questions"].items():
                a = ans.get(qid)
                if not a:
                    continue
                gold = q["label"]
                # noul labels are bool; server options may be "true"/"false" strings
                pred = _coerce_like(a["pred"], gold)
                preds.append({
                    "qid": qid,
                    "gold": gold,
                    "pred": pred,
                    "confidence": a["confidence"],
                    "correct": pred == gold,
                    "probs": {str(k): v for k, v in a["probs"].items()},
                    "state": r["state"],
                })
    return preds


def _coerce_like(pred, gold):
    """Make the server's predicted option comparable to the gold label type."""
    if isinstance(gold, bool):
        if isinstance(pred, bool):
            return pred
        return str(pred).strip().lower() in ("true", "1", "yes")
    if isinstance(gold, int) and not isinstance(gold, bool):
        try:
            return int(pred)
        except (TypeError, ValueError):
            return pred
    return pred


def run(cfg, paths, model_specs) -> str:
    """model_specs: list of (label, path). Returns paths['results']."""
    dev_rows = D.read_jsonl(os.path.join(paths["data"], "development.jsonl"))
    workload = D.load_workload(os.path.join(paths["data"], "workload.json"))
    primary = D.primary_question(workload)
    budget = cfg["error_budget"]
    posthoc = cfg.get("posthoc_calibration", "none")

    # Optional post-hoc calibration needs predictions on the calibration set too.
    calib_rows = []
    if posthoc and posthoc != "none":
        calib_file = os.path.join(paths["data"], "calibration.jsonl")
        if os.path.exists(calib_file):
            calib_rows = D.read_jsonl(calib_file)
        else:
            LOG.warning("posthoc=%s requested but %s missing; skipping", posthoc, calib_file)
            posthoc = "none"

    LOG.info("evaluating %d dev rows across %d models (primary=%s, posthoc=%s)",
             len(dev_rows), len(model_specs), primary, posthoc)

    summaries, per_q, all_preds = [], {}, {}
    for label, path in model_specs:
        LOG.info("scoring: %s (%s)", label, path)
        preds = _collect_predictions(path, dev_rows, workload)
        all_preds[label] = preds

        # headline = the primary routing question
        primary_preds = [p for p in preds if p["qid"] == primary]
        summaries.append(M.summarize(label, primary_preds, error_budget=budget))

        # per-question breakdown
        per_q[label] = {}
        for qid in workload["questions"]:
            qp = [p for p in preds if p["qid"] == qid]
            if qp:
                per_q[label][qid] = M.summarize(f"{label}:{qid}", qp, error_budget=budget)

        # optional post-hoc calibration on the headline question, fit on the calibration set
        if posthoc != "none" and calib_rows:
            cal_preds = _collect_predictions(path, calib_rows, workload)
            cp = [p for p in cal_preds if p["qid"] == primary]
            xs = [p["confidence"] for p in cp]
            ys = [1.0 if p["correct"] else 0.0 for p in cp]
            calibrator = M.fit_isotonic(xs, ys) if posthoc == "isotonic" else M.fit_platt(xs, ys)
            recal = M.recalibrate_preds(primary_preds, calibrator)
            all_preds[f"{label} + {posthoc}"] = recal
            summaries.append(M.summarize(f"{label} + {posthoc}", recal, error_budget=budget))

        for s in summaries:
            LOG.info("RESULT %s", s)

    # persist the metrics first (the critical outputs)
    with open(os.path.join(paths["results"], "metrics.json"), "w") as f:
        json.dump(summaries, f, indent=2)
    with open(os.path.join(paths["results"], "per_question.json"), "w") as f:
        json.dump(per_q, f, indent=2)
    _write_csv(os.path.join(paths["results"], "metrics.csv"), summaries)

    # per-class confusion + precision/recall/F1 on the headline question — shows WHERE
    # each model fails (e.g. does the base concentrate its errors on the new `code` route?).
    labels = D.question_options(workload["questions"][primary])
    confusion = {}
    for label, preds in all_preds.items():
        pp = [p for p in preds if p["qid"] == primary]
        labs, mat = M.confusion_matrix(pp, labels)
        confusion[label] = {"labels": labs, "matrix": mat,
                            "per_class": M.per_class_prf(pp, labels)}
    with open(os.path.join(paths["results"], "confusion.json"), "w") as f:
        json.dump(confusion, f, indent=2)

    # full per-row predictions on the headline question, so this can be re-analysed
    # offline (confusion, error inspection) WITHOUT re-running the GPU eval.
    with open(os.path.join(paths["results"], "predictions.jsonl"), "w") as f:
        for label, preds in all_preds.items():
            for p in preds:
                if p["qid"] != primary:
                    continue
                f.write(json.dumps({"model": label, "gold": p["gold"], "pred": p["pred"],
                                    "confidence": round(p["confidence"], 4),
                                    "correct": p["correct"], "state": p["state"]},
                                   ensure_ascii=False) + "\n")

    # samples + charts are nice-to-have: never let them fail the job or block the upload.
    reliab = {lbl: [p for p in preds if p["qid"] == primary]
              for lbl, preds in all_preds.items()}
    artifacts = [
        ("samples", lambda: _save_samples(
            os.path.join(paths["results"], "samples.json"), dev_rows, all_preds, primary)),
        ("reliability chart", lambda: M.plot_reliability(
            os.path.join(paths["results"], "reliability.png"), reliab)),
        ("metrics chart", lambda: M.plot_metrics(
            os.path.join(paths["results"], "comparison.png"), summaries)),
    ]
    for label, c in confusion.items():
        safe = label.replace(" ", "_").replace("(", "").replace(")", "")
        artifacts.append((f"confusion chart [{label}]",
                          lambda c=c, safe=safe: M.plot_confusion(
                              os.path.join(paths["results"], f"confusion_{safe}.png"),
                              c["labels"], c["matrix"], f"{primary}: {safe}")))
    for name, fn in artifacts:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            LOG.warning("skipping %s (%s)", name, e)

    LOG.info("eval done -> %s", paths["results"])
    return paths["results"]


def _write_csv(path, summaries):
    if not summaries:
        return
    cols = list(summaries[0].keys())
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for s in summaries:
            f.write(",".join(str(s[c]) for c in cols) + "\n")


def _save_samples(path, dev_rows, all_preds, primary, n=20):
    # `state` may be a dict (structured-lite), which is unhashable — key by a stable
    # string and keep the original state in the entry.
    def _key(state):
        return json.dumps(state, sort_keys=True) if isinstance(state, (dict, list)) else state

    by_state = {}
    for label, preds in all_preds.items():
        for p in preds:
            if p["qid"] != primary:
                continue
            entry = by_state.setdefault(_key(p["state"]),
                                        {"state": p["state"], "gold": p["gold"], "answers": {}})
            entry["answers"][label] = {
                "pred": p["pred"], "confidence": round(p["confidence"], 3),
                "correct": p["correct"]}
    rows = list(by_state.values())[:n]
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
