#!/usr/bin/env python3
"""Assemble an eval-only run prefix: reuse a trained model, swap in a new dev/cal set.

Copies `<train-run>/model/` into `<out-s3>/model/` and uploads a new development/calibration/
workload set into `<out-s3>/data/`, so you can evaluate an already-trained model on a different
eval set WITHOUT retraining. This is how the out-of-distribution rag test works: train stays on
MS MARCO rag; eval rag comes from HotpotQA.

    python assemble_realeval.py \
        --train-run-s3 s3://bucket/decider/20261123-211728 \
        --eval-dir out/ood_rag \
        --out-s3 s3://bucket/decider/20261123-211728-oodrag

Then evaluate the reused model on the new set (recalibrate on the new cal, no retrain):

    python ../launch_job.py --output-s3 s3://bucket/decider/20261123-211728-oodrag \
        --data-source prebuilt --dataset-s3 s3://bucket/decider/20261123-211728-oodrag/data \
        --skip-train 1 --posthoc-calibration isotonic \
        --init-from StrandsAgents/strands-decider-E2B-gemma4-v1-2610 \
        --instance-type ml.g7.2xlarge --train-gpus 1 --wait
"""
import argparse
import os

import boto3


def _split(uri):
    b, _, k = uri[len("s3://"):].partition("/")
    return b, k


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run-s3", required=True,
                   help="s3://.../decider/<ts> of a completed run (has model/ and data/train.jsonl)")
    p.add_argument("--eval-dir", required=True,
                   help="local dir with development.jsonl, calibration.jsonl, workload.json")
    p.add_argument("--out-s3", required=True, help="destination eval-only run prefix")
    args = p.parse_args()

    s3 = boto3.client("s3")
    train = args.train_run_s3.rstrip("/")
    out = args.out_s3.rstrip("/")

    def copy_prefix(src, dst):
        sb, sk = _split(src)
        db, dk = _split(dst)
        base = sk.rstrip("/") + "/"
        n = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=sb, Prefix=base):
            for o in page.get("Contents", []):
                rel = o["Key"][len(base):]
                s3.copy_object(Bucket=db, Key=f"{dk.rstrip('/')}/{rel}",
                               CopySource={"Bucket": sb, "Key": o["Key"]})
                n += 1
        if n == 0:
            raise SystemExit(f"no objects under {src} — is the train run path correct?")
        print(f"copied {n} objects: {src} -> {dst}")

    def copy_obj(src, dst):
        sb, sk = _split(src)
        db, dk = _split(dst)
        s3.copy_object(Bucket=db, Key=dk, CopySource={"Bucket": sb, "Key": sk})
        print(f"copied: {src} -> {dst}")

    def put(local, dst):
        if not os.path.exists(local):
            raise SystemExit(f"missing {local}")
        b, k = _split(dst)
        s3.upload_file(local, b, k)
        print(f"uploaded: {local} -> {dst}")

    copy_prefix(f"{train}/model", f"{out}/model")
    copy_obj(f"{train}/data/train.jsonl", f"{out}/data/train.jsonl")  # placeholder; eval skips train
    put(os.path.join(args.eval_dir, "development.jsonl"), f"{out}/data/development.jsonl")
    put(os.path.join(args.eval_dir, "calibration.jsonl"), f"{out}/data/calibration.jsonl")
    put(os.path.join(args.eval_dir, "workload.json"), f"{out}/data/workload.json")
    print(f"assembled -> {out}")


if __name__ == "__main__":
    main()
