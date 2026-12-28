#!/usr/bin/env python
"""CPU unit tests for the data pipeline (no model, no network)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import decider_data as D  # noqa: E402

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


def load_wl():
    return D.load_workload("workload.json")


def test_workload_loads():
    wl = load_wl()
    check("workload has questions", len(wl["questions"]) == 3)
    check("primary question is department", D.primary_question(wl) == "department")
    opts = D.question_options(wl["questions"]["department"])
    check("financial_advisor is an option", "financial_advisor" in opts)
    check("noul options are [False, True]",
          D.question_options(wl["questions"]["urgent"]) == [False, True])
    check("score options are 0..2",
          D.question_options(wl["questions"]["frustration"]) == [0, 1, 2])


def test_build_and_validate():
    wl = load_wl()
    rec = D.build_record("I was charged twice.",
                         {"department": "billing", "urgent": True, "frustration": 1}, wl)
    check("record has criteria on choice q", "criteria" in rec["questions"]["department"])
    check("valid record passes", D.validate_record(rec, wl) == [])

    bad = D.build_record("x", {"department": "not_a_team"}, wl)
    check("invalid choice label flagged", len(D.validate_record(bad, wl)) == 1)

    bad2 = D.build_record("y", {"urgent": "yes"}, wl)  # noul needs bool
    check("non-bool noul flagged", any("noul" in e for e in D.validate_record(bad2, wl)))

    empty = D.build_record("   ", {"department": "billing"}, wl)
    check("empty state flagged", any("empty state" in e for e in D.validate_record(empty, wl)))


def test_template_generation():
    wl = load_wl()
    recs = D.generate_records(wl, 200, seed=42)
    check("generated requested count", len(recs) == 200)
    keys = {D._state_key(r["state"]) for r in recs}
    check("all states distinct", len(keys) == len(recs))
    # every record validates
    check("all generated valid", all(D.validate_record(r, wl) == [] for r in recs))
    # every department option appears
    counts = D.option_balance(recs, "department")
    check("all 4 routes present", set(counts) == set(D.question_options(wl["questions"]["department"])))
    # financial_advisor is reasonably represented (>= 10%)
    frac = counts["financial_advisor"] / sum(counts.values())
    check(f"financial_advisor >= 10% ({frac:.0%})", frac >= 0.10)


def test_determinism():
    wl = load_wl()
    a = D.generate_records(wl, 100, seed=7)
    b = D.generate_records(wl, 100, seed=7)
    check("generation deterministic", [r["state"] for r in a] == [r["state"] for r in b])


def test_split_grouped_no_template_leakage():
    wl = load_wl()
    recs = D.generate_records(wl, 1200, seed=42)
    train, calib, dev = D.split_grouped(recs, wl, seed=42)

    def templates(rows):
        return {r.get("_template") for r in rows}

    tt, tc, td = templates(train), templates(calib), templates(dev)
    check("train/dev share NO template", tt.isdisjoint(td))
    check("train/calib share NO template", tt.isdisjoint(tc))
    check("calib/dev share NO template", tc.isdisjoint(td))
    check("calibration non-empty", len(calib) > 0)
    check("development non-empty", len(dev) > 0)
    # every route still appears in training
    routes_train = {r["questions"]["department"]["label"] for r in train}
    check("all routes present in train", routes_train == set(
        D.question_options(wl["questions"]["department"])))


def test_split_disjoint():
    wl = load_wl()
    recs = D.generate_records(wl, 400, seed=42)
    train, calib, dev = D.split_by_state(recs, seed=42)
    ks = lambda rows: {D._state_key(r["state"]) for r in rows}
    kt, kc, kd = ks(train), ks(calib), ks(dev)
    check("train/calib disjoint", kt.isdisjoint(kc))
    check("train/dev disjoint", kt.isdisjoint(kd))
    check("calib/dev disjoint", kc.isdisjoint(kd))
    check("calibration >= 40", len(calib) >= 40)
    check("development >= 40", len(dev) >= 40)
    check("splits cover all distinct states", len(kt | kc | kd) == len(train) + len(calib) + len(dev))


def test_training_conversion():
    wl = load_wl()
    rec = D.build_record("I was charged twice.",
                         {"department": "billing", "urgent": True, "frustration": 2}, wl)
    exs = D.to_training_examples([rec])
    check("one example per labelled question", len(exs) == 3)
    by_task = {e["task"]: e for e in exs}

    dep = by_task["department"]
    check("choice kind", dep["kind"] == "choice")
    check("choice options are [name, desc] pairs", all(len(o) == 2 for o in dep["options"]))
    names = [o[0] for o in dep["options"]]
    check("choice label is index of billing", dep["label"] == names.index("billing"))

    urg = by_task["urgent"]
    check("noul options order [false, true]", [o[0] for o in urg["options"]] == ["false", "true"])
    check("noul True -> label 1", urg["label"] == 1)

    fr = by_task["frustration"]
    check("score options low..high", [o[0] for o in fr["options"]] == ["0", "1", "2"])
    check("score label is level index", fr["label"] == 2)

    # every example must satisfy the trainer's invariant: 0 <= label < n_options
    check("labels in range", all(0 <= e["label"] < len(e["options"]) for e in exs))


def test_training_conversion_on_replay():
    # the bundled replay file must also convert cleanly (noul/choice/score mix)
    import os as _os
    replay = _os.path.join(D.ASSETS, "replay_public.jsonl")
    recs = D.read_jsonl(replay)
    exs = D.to_training_examples(recs)
    check("replay converts to examples", len(exs) >= len(recs))
    check("replay labels in range", all(0 <= e["label"] < len(e["options"]) for e in exs))
    check("replay kinds valid", all(e["kind"] in ("noul", "choice", "score") for e in exs))


def main():
    for fn in (test_workload_loads, test_build_and_validate, test_template_generation,
               test_determinism, test_split_disjoint, test_split_grouped_no_template_leakage,
               test_training_conversion, test_training_conversion_on_replay):
        print(f"\n== {fn.__name__} ==")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
