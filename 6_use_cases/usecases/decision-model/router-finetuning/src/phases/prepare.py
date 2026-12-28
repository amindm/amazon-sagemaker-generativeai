"""
Phase 0 — Prepare data.

Turns a workload spec (routing taxonomy + questions + labelling rules) into labelled
decision-model records, validates and balances them, and writes DISJOINT splits:

    train.jsonl         fine-tune rows (state + questions with labels)
    calibration.jsonl   held-out slice for fitting the confidence temperature
    development.jsonl    held-out slice for the final before/after comparison
    replay.jsonl         (optional) public rows mixed in to limit forgetting

Records come either from --data-source provided (your own labelled rows) or synthetic
(generated from the spec via an endpoint, or expanded from the spec's template bank).

CPU-only — runs on a cheap instance or locally.
"""
from __future__ import annotations

import logging
import os
import shutil

import decider_data as D

LOG = logging.getLogger("decider-job.prepare")


def run(cfg, paths) -> str:
    # Prebuilt: the standalone datagen tool already produced disjoint, gold-labelled
    # train/calibration/development splits. Use them as-is — no regeneration, no re-split.
    if cfg["data_source"] == "prebuilt":
        return _use_prebuilt(cfg, paths)

    workload = D.load_workload(cfg["workload"])

    if cfg["data_source"] == "provided":
        src = os.path.join(paths["data"], "_provided.jsonl")
        if not os.path.exists(src):
            raise SystemExit("data-source=provided but no _provided.jsonl was downloaded; "
                             "set --provided-data-s3.")
        records = D.read_jsonl(src)
        LOG.info("loaded %d provided records", len(records))
    else:
        records = D.generate_records(
            workload, cfg["n_records"], cfg["seed"],
            endpoint=cfg.get("gen_endpoint", ""), model=cfg.get("gen_model", "gpt-4.1-mini"))

    # Validate + drop bad rows (printed count, like the Strands trainer does).
    good, bad = [], 0
    for r in records:
        errs = D.validate_record(r, workload)
        if errs:
            bad += 1
            if bad <= 10:
                LOG.warning("dropping invalid record: %s", errs)
        else:
            good.append(r)
    if bad:
        LOG.warning("dropped %d invalid records (%d kept)", bad, len(good))
    if not good:
        raise SystemExit("no valid records after validation; check the workload spec.")

    # Balance report (warn only — a skewed set still trains, just less reliably).
    for w in D.check_balance(good, workload):
        LOG.warning("balance: %s", w)

    # Hold out whole templates per route so calibration/development measure generalization
    # to unseen phrasings — not memorized train rows (which inflates scores to ~1.0).
    train, calib, dev = D.split_grouped(good, workload, cfg["seed"])

    D.write_jsonl(os.path.join(paths["data"], "train.jsonl"), train)
    D.write_jsonl(os.path.join(paths["data"], "calibration.jsonl"), calib)
    D.write_jsonl(os.path.join(paths["data"], "development.jsonl"), dev)

    # Optional public replay set to limit catastrophic forgetting.
    if cfg.get("replay_records", 0) > 0:
        replay_src = os.path.join(D.ASSETS, "replay_public.jsonl")
        if os.path.exists(replay_src):
            rows = D.read_jsonl(replay_src)[: cfg["replay_records"]]
            D.write_jsonl(os.path.join(paths["data"], "replay.jsonl"), rows)
            LOG.info("replay: %d public rows (requested %d)", len(rows), cfg["replay_records"])
        else:
            LOG.warning("replay requested but %s missing; relying on the KL anchor instead.",
                        replay_src)

    # Keep the workload spec alongside the data so later phases read the same questions.
    shutil.copyfile(
        next(p for p in (cfg["workload"], os.path.join(D.ASSETS, cfg["workload"]),
                         os.path.join(D.ASSETS, "workload.example.json")) if os.path.exists(p)),
        os.path.join(paths["data"], "workload.json"))

    LOG.info("prepare done: train=%d calibration=%d development=%d",
             len(train), len(calib), len(dev))
    return paths["data"]


def _use_prebuilt(cfg, paths) -> str:
    """Validate a prebuilt dataset (downloaded into paths['data']) and use it as-is."""
    required = ("train.jsonl", "calibration.jsonl", "development.jsonl", "workload.json")
    for fn in required:
        if not os.path.exists(os.path.join(paths["data"], fn)):
            raise SystemExit(
                f"data-source=prebuilt but {fn} is missing in {paths['data']}. "
                f"Point --dataset-s3 at a prefix produced by datagen/generate.py.")

    workload = D.load_workload(os.path.join(paths["data"], "workload.json"))
    total_bad = 0
    for fn in ("train.jsonl", "calibration.jsonl", "development.jsonl"):
        rows = D.read_jsonl(os.path.join(paths["data"], fn))
        bad = sum(1 for r in rows if D.validate_record(r, workload))
        total_bad += bad
        LOG.info("prebuilt %s: %d rows (%d invalid)", fn, len(rows), bad)
        if fn == "train.jsonl":
            for w in D.check_balance(rows, workload):
                LOG.warning("balance: %s", w)
    if total_bad:
        LOG.warning("prebuilt dataset had %d invalid rows (validated against workload.json)",
                    total_bad)
    LOG.info("prepare done (prebuilt dataset used as-is).")
    return paths["data"]
