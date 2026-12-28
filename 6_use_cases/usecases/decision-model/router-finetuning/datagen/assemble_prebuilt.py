#!/usr/bin/env python3
"""Assemble a `prebuilt` dataset dir (train/calibration/development/workload) for the
real-data-augmentation experiment, with a hard train-vs-eval leakage check.

Two datasets to build from the SAME real mix (so both evaluate on identical dev/cal):

  baseline  — train = synthetic only                     (the control)
  augmented — train = synthetic + real-train slice        (the treatment)

The real mix dir comes from:
  python build_realdata_eval.py --mix --per-class 100 --cal-per-class 50 \
      --train-per-class 200 --out-dir out/real
which writes development.jsonl, calibration.jsonl, train.jsonl (real), workload.json.

Usage:
  # control: synthetic-only training, evaluated on the real dev/cal
  python assemble_prebuilt.py --synthetic-train out/synth/train.jsonl \
      --real-dir out/real --out out/baseline

  # treatment: add the disjoint real-train slice to the synthetic training rows
  python assemble_prebuilt.py --synthetic-train out/synth/train.jsonl \
      --real-dir out/real --out out/augmented --with-real-train

Then upload each --out dir to its own S3 prefix and run:
  python launch_job.py --data-source prebuilt --dataset-s3 s3://.../baseline  ...
  python launch_job.py --data-source prebuilt --dataset-s3 s3://.../augmented ...
"""
import argparse
import json
import os
import random
import shutil


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def state_key(rec):
    """Identity of a record's model input: the full state (prompt + metadata), normalized.

    Keyed on the whole state rather than the prompt alone so that constant-prompt classes
    (summarize) aren't mistaken for duplicates when their context_docs_tokens differ.
    """
    st = rec.get("state")
    if isinstance(st, dict):
        return json.dumps(st, sort_keys=True)
    return str(st).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-train", required=True,
                   help="synthetic train.jsonl (from the prebuilt synthetic dataset)")
    p.add_argument("--real-dir", required=True,
                   help="dir with development.jsonl, calibration.jsonl, train.jsonl, workload.json")
    p.add_argument("--out", required=True, help="output prebuilt dataset dir")
    p.add_argument("--with-real-train", action="store_true",
                   help="append the real train.jsonl slice to the synthetic training rows")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    dev = read_jsonl(os.path.join(args.real_dir, "development.jsonl"))
    cal = read_jsonl(os.path.join(args.real_dir, "calibration.jsonl"))
    syn_train = read_jsonl(args.synthetic_train)

    train = list(syn_train)
    real_train = []
    rt_path = os.path.join(args.real_dir, "train.jsonl")
    if args.with_real_train:
        if not os.path.exists(rt_path):
            raise SystemExit(f"--with-real-train but {rt_path} is missing; rebuild the mix "
                             f"with --train-per-class > 0.")
        real_train = read_jsonl(rt_path)
        train += real_train

    # Leakage guard: no training row may share the model's FULL input state with a dev/cal row.
    # We key on the whole state (prompt + metadata), not the prompt string, because some classes
    # use a constant prompt (e.g. summarize = "Summarize the attached document.") where the real
    # signal is context_docs_tokens — those are distinct inputs, not leakage. Any genuinely
    # identical input that lands in both train and eval is dropped from train so the split is clean.
    eval_keys = {state_key(r) for r in dev} | {state_key(r) for r in cal}
    kept = [r for r in train if state_key(r) not in eval_keys]
    dropped = len(train) - len(kept)
    if dropped:
        frac = dropped / max(1, len(train))
        if frac > 0.25:
            raise SystemExit(f"LEAKAGE: {dropped} train rows ({frac:.0%}) share an exact input "
                             f"state with dev/cal — slices are not disjoint. Rebuild the mix in "
                             f"one run with --train-per-class.")
        train = kept

    random.Random(args.seed).shuffle(train)
    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "development.jsonl"), dev)
    write_jsonl(os.path.join(args.out, "calibration.jsonl"), cal)
    shutil.copyfile(os.path.join(args.real_dir, "workload.json"),
                    os.path.join(args.out, "workload.json"))

    real_kept = max(0, len(train) - len(syn_train))
    print(f"wrote {args.out}/")
    print(f"  train.jsonl        {len(train):5d}  (synthetic {len(syn_train)} + real {real_kept})")
    print(f"  development.jsonl  {len(dev):5d}  (real eval)")
    print(f"  calibration.jsonl  {len(cal):5d}  (real)")
    if dropped:
        print(f"  leakage guard      dropped {dropped} train row(s) with an identical dev/cal input")
    else:
        print(f"  leakage check      PASS (no train row shares a dev/cal input state)")


if __name__ == "__main__":
    main()
