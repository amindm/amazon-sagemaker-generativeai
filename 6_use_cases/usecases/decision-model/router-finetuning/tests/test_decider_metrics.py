#!/usr/bin/env python
"""CPU unit tests for the metrics (no model, no network)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import decider_infer as INF  # noqa: E402
import decider_metrics as M  # noqa: E402
import finetune_config as FC  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}")


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


def _pred(gold, pred, conf, probs=None):
    return {"qid": "q", "gold": gold, "pred": pred, "confidence": conf,
            "correct": gold == pred, "probs": probs}


def test_accuracy():
    preds = [_pred("a", "a", 0.9), _pred("a", "b", 0.6), _pred("a", "a", 0.8)]
    check("accuracy 2/3", approx(M.accuracy(preds), 2 / 3))


def test_brier_noul():
    # perfectly confident + correct -> brier 0
    preds = [_pred(True, True, 1.0, {"true": 1.0, "false": 0.0})]
    check("brier perfect = 0", approx(M.brier(preds), 0.0))
    # confident + wrong -> large brier
    preds = [_pred(True, False, 1.0, {"true": 0.0, "false": 1.0})]
    check("brier confident-wrong = 2.0", approx(M.brier(preds), 2.0))


def test_brier_fallback_without_probs():
    preds = [_pred("a", "a", 1.0), _pred("a", "b", 1.0)]  # one right one wrong, conf 1
    # top-label brier: (1-1)^2 + (1-0)^2 = 1 over 2 = 0.5
    check("brier fallback top-label", approx(M.brier(preds), 0.5))


def test_ece_perfect():
    # confidence equals accuracy in every bin -> ECE ~ 0
    preds = []
    for _ in range(90):
        preds.append(_pred("a", "a", 0.9))   # 0.9 bin, all correct
    for _ in range(10):
        preds.append(_pred("a", "b", 0.9))   # same bin, wrong -> bin acc 0.9
    check("ece near 0 when calibrated", M.expected_calibration_error(preds) < 0.02)


def test_ece_miscalibrated():
    preds = [_pred("a", "b", 0.99) for _ in range(100)]  # confident but all wrong
    check("ece large when overconfident", M.expected_calibration_error(preds) > 0.9)


def test_confident_errors():
    preds = [_pred("a", "b", 0.95), _pred("a", "b", 0.5), _pred("a", "a", 0.99)]
    check("confident errors counts only high-conf wrong",
          M.confident_errors(preds, 0.9) == 1)


def test_coverage_at_error():
    # 8 correct at high conf, 2 wrong at low conf -> at 5% budget cover the 8 correct
    preds = [_pred("a", "a", 0.9 + i * 0.001) for i in range(8)]
    preds += [_pred("a", "b", 0.3), _pred("a", "b", 0.2)]
    cov = M.coverage_at_error(preds, 0.05)
    check("coverage 0.8 at 5% error", approx(cov["coverage"], 0.8))
    check("threshold above the wrong ones", cov["threshold"] >= 0.9)


def test_reliability_bins():
    preds = [_pred("a", "a", 0.85) for _ in range(5)]
    bins = M.reliability_bins(preds, 10)
    hot = [b for b in bins if b["count"]]
    check("one populated bin", len(hot) == 1)
    check("bin accuracy 1.0", approx(hot[0]["accuracy"], 1.0))


def test_summarize_keys():
    preds = [_pred("a", "a", 0.9), _pred("a", "b", 0.4)]
    s = M.summarize("m", preds)
    for k in ("accuracy", "brier", "ece", "confident_errors", "coverage_at_error"):
        check(f"summary has {k}", k in s)


def test_finetune_yaml():
    cfg = {"init_from": "StrandsAgents/strands-decider-E2B-gemma4-v1-2610",
           "group_by_length": True, "epochs": 1.0, "lr": 1e-4, "head_lr": 2e-4,
           "micro_batch": 8, "max_length": 0, "kl_frozen_weight": 0.3,
           "replay_records": 2000, "seed": 42}
    y = FC.build_finetune_yaml(cfg, "data/train.jsonl", "checkpoints/x",
                               replay_file="data/replay.jsonl")
    check("yaml sets init_from", 'init_from: "StrandsAgents/strands-decider-E2B-gemma4-v1-2610"' in y)
    check("yaml anchors KL to the release", "kl_frozen_reference:" in y)
    check("yaml mixes replay", "data/replay.jsonl" in y)
    # epochs must be an integer literal (Strands does range(cfg.epochs))
    check("yaml epochs is an int literal (not 1.0)", "epochs: 1\n" in y and "epochs: 1.0" not in y)
    # architecture keys must NOT be present (checkpoint owns them)
    for forbidden in ("base_model:", "lora_r:", "lora_alpha:", "head_type:", "force_bos:"):
        check(f"yaml omits forbidden key {forbidden}", forbidden not in y)


def test_normalise_answer_matches_server_schema():
    # choice: probabilities + confidence + chosen name
    choice = {"type": "choice", "choice": "financial_advisor",
              "probabilities": {"billing": 0.03, "sales": 0.02, "retail": 0.02,
                                "financial_advisor": 0.93},
              "confidence": 0.9}
    nc = INF._normalise_answer(choice)
    check("choice pred is the chosen name", nc["pred"] == "financial_advisor")
    check("choice confidence passed through", approx(nc["confidence"], 0.9))
    check("choice probs preserved", approx(nc["probs"]["financial_advisor"], 0.93))

    # noul: only P(true); confidence is |2p-1|; distribution reconstructed
    noul = {"type": "noul", "noul": 0.8}
    nn = INF._normalise_answer(noul)
    check("noul pred true when p>=0.5", nn["pred"] == "true")
    check("noul probs reconstructed", approx(nn["probs"]["false"], 0.2))
    check("noul confidence is |2p-1|", approx(nn["confidence"], 0.6))

    noul_lo = INF._normalise_answer({"type": "noul", "noul": 0.1})
    check("noul pred false when p<0.5", noul_lo["pred"] == "false")

    # score: probabilities over level-index strings; pred is argmax index
    score = {"type": "score", "score": 1.2, "legend": {"0": "calm", "1": "annoyed", "2": "angry"},
             "probabilities": {"0": 0.2, "1": 0.58, "2": 0.22}, "confidence": 0.52}
    ns = INF._normalise_answer(score)
    check("score pred is argmax level index", ns["pred"] == "1")
    check("score confidence passed through", approx(ns["confidence"], 0.52))


def test_confusion_and_prf():
    labels = ["chat", "code", "rag"]
    preds = [
        _pred("chat", "chat", 0.9), _pred("chat", "code", 0.6),      # 1 chat->code
        _pred("code", "code", 0.9), _pred("code", "code", 0.8),      # 2 code correct
        _pred("rag", "chat", 0.5),                                   # 1 rag->chat
    ]
    labs, m = M.confusion_matrix(preds, labels)
    check("confusion labels preserved", labs == labels)
    check("gold chat row = [1,1,0]", m[0] == [1, 1, 0])
    check("gold code row = [0,2,0]", m[1] == [0, 2, 0])
    check("gold rag row = [1,0,0]", m[2] == [1, 0, 0])

    prf = M.per_class_prf(preds, labels)
    # code: tp=2, fp=1 (chat->code), fn=0 -> precision 2/3, recall 1.0
    check("code recall 1.0", approx(prf["code"]["recall"], 1.0))
    check("code precision 2/3", approx(prf["code"]["precision"], 2 / 3, tol=1e-3))
    check("chat support 2", prf["chat"]["support"] == 2)
    check("rag recall 0", approx(prf["rag"]["recall"], 0.0))


def test_isotonic_reduces_ece():
    # a systematically UNDER-confident model: confidence 0.6 but actually right 90% of the time.
    # isotonic, fit on a calibration set, should pull reported confidence toward the true 0.9
    # and cut ECE sharply.
    import random as _r
    rng = _r.Random(0)

    def make(n):
        preds = []
        for _ in range(n):
            correct = rng.random() < 0.9
            preds.append({"qid": "q", "gold": "a", "pred": "a" if correct else "b",
                          "confidence": 0.6, "correct": correct, "probs": None})
        return preds

    calib, dev = make(400), make(400)
    before = M.expected_calibration_error(dev)
    cal = M.fit_isotonic([p["confidence"] for p in calib],
                         [1.0 if p["correct"] else 0.0 for p in calib])
    after = M.expected_calibration_error(M.recalibrate_preds(dev, cal))
    check(f"isotonic cuts ECE ({before:.3f} -> {after:.3f})", after < before - 0.15)
    check("isotonic maps 0.6 near 0.9", abs(cal(0.6) - 0.9) < 0.05)


def test_isotonic_monotonic():
    cal = M.fit_isotonic([0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 1.0, 1.0])
    check("isotonic non-decreasing", cal(0.15) <= cal(0.35))


def test_platt_fits():
    # confidence correlates with correctness -> platt should be increasing and in [0,1]
    import random as _r
    rng = _r.Random(1)
    xs, ys = [], []
    for _ in range(300):
        x = rng.random()
        xs.append(x)
        ys.append(1.0 if rng.random() < x else 0.0)
    cal = M.fit_platt(xs, ys)
    check("platt in [0,1]", 0.0 <= cal(0.5) <= 1.0)
    check("platt increasing", cal(0.2) < cal(0.8))


def test_strip_labels():
    questions = {"department": {"type": "choice", "instructions": "x",
                                "criteria": {"a": "A", "b": "B"}, "label": "a"}}
    spec = INF.strip_labels(questions)
    check("strip_labels removes label", "label" not in spec["department"])
    check("strip_labels keeps criteria", "criteria" in spec["department"])


def main():
    for fn in (test_accuracy, test_brier_noul, test_brier_fallback_without_probs,
               test_ece_perfect, test_ece_miscalibrated, test_confident_errors,
               test_coverage_at_error, test_reliability_bins, test_summarize_keys,
               test_finetune_yaml, test_normalise_answer_matches_server_schema,
               test_confusion_and_prf, test_isotonic_reduces_ece, test_isotonic_monotonic,
               test_platt_fits, test_strip_labels):
        print(f"\n== {fn.__name__} ==")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
