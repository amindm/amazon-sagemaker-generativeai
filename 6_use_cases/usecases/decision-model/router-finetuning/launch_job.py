#!/usr/bin/env python
"""
Client-side launcher — submit the WHOLE decision-model workflow (prepare -> train ->
calibrate -> evaluate) as ONE SageMaker training job, using ModelTrainer (SageMaker
Python SDK v3).

What this trains: a *decision model* (a.k.a. "System One" model). It does not generate
text — it reads a state and typed questions (choice / noul / score) and returns an option
with a calibrated confidence. We start from an open Strands Decider checkpoint and
fine-tune it on YOUR routing taxonomy (e.g. adding a `financial_advisor` route) using the
Strands `init_from` fine-tune route, so the probabilities it serves are calibrated for
your data.

All phases run inside a single job on one multi-GPU (or single-GPU) instance; artifacts
move through S3 under --output-s3. Role/region/bucket/HF-token are auto-detected.

For the per-step pipeline (each phase its own right-sized job), use the notebooks in
notebooks/ instead.

Usage:
    pip install -r requirements-launch.txt
    python launch_job.py                                   # everything auto-detected
    python launch_job.py --init-from StrandsAgents/strands-decider-E4B-gemma4-v1-2610 --wait
    python launch_job.py --output-s3 s3://my-bucket/decider/run1   # override the prefix

Provide --image-uri for a prebuilt image (recommended — the Gemma/Qwen torsos need
flash-linear-attention / DeltaNet kernels). Otherwise a PyTorch DLC is resolved and
src/requirements.txt is installed at start.
"""
import argparse


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # AWS / SageMaker — optional, auto-detected when omitted
    p.add_argument("--role", default=None, help="execution role ARN (default: auto-detect)")
    p.add_argument("--region", default=None, help="AWS region (default: session region)")
    p.add_argument("--instance-type", default="ml.g7.2xlarge",
                   help="A single GPU (g7/L40S/A100/H100) is plenty for a 2B/E2B torso fine-tune. "
                        "Use ml.p4de.24xlarge for 8-GPU souping of several seeds.")
    p.add_argument("--instance-count", type=int, default=1)
    p.add_argument("--volume-size", type=int, default=256, help="EBS GB for checkpoints/data")
    p.add_argument("--max-run", type=int, default=24 * 3600, help="max runtime seconds")
    p.add_argument("--keep-alive", type=int, default=1800,
                   help="warm-pool seconds after the job ends (0 disables)")
    p.add_argument("--job-name", default="decider-finetune", help="base job name")
    p.add_argument("--image-uri", default=None, help="prebuilt training image; else a DLC is resolved")
    p.add_argument("--pytorch-version", default="2.7", help="DLC version if no --image-uri")
    p.add_argument("--strands-ref", default="",
                   help="pin the strands-labs/strands-decider commit/tag the job clones "
                        "(default: latest main). Set this to the commit that worked once a "
                        "run succeeds, for reproducibility.")
    p.add_argument("--wait", action="store_true", help="block and stream logs")

    # Output — optional; defaults to the SageMaker default bucket + a timestamp
    p.add_argument("--output-s3", default=None,
                   help="s3://bucket/prefix base (default: auto). Substeps write data/, "
                        "model/, calibrated_model/, results/ underneath")
    p.add_argument("--skip-eval", type=int, default=0, choices=[0, 1])
    p.add_argument("--skip-train", type=int, default=0, choices=[0, 1],
                   help="reuse an existing model/ under --output-s3 (e.g. eval-only re-runs)")
    p.add_argument("--skip-calibrate", type=int, default=0, choices=[0, 1],
                   help="reuse an existing calibrated_model/ under --output-s3")

    # Hugging Face access — auto-detected from your local token by default.
    p.add_argument("--hf-token", default=None,
                   help="HF token (default: auto — HF_TOKEN env or `huggingface-cli login`). "
                        "Needed for the Gemma torsos (gated) unless the checkpoint is cached.")

    # Pipeline hyperparameters (forwarded to src/entrypoint.py). See src/_shared.py.
    p.add_argument("--init-from", default="StrandsAgents/strands-decider-E2B-gemma4-v1-2610",
                   help="released Strands Decider checkpoint to fine-tune (Hub id or S3 URI). "
                        "The architecture (base_model, lora_r, head) is read from it.")
    p.add_argument("--workload", default="workload.json",
                   help="workload spec (routing taxonomy + questions). Defaults to the "
                        "bundled customer-routing example with a `financial_advisor` route.")
    p.add_argument("--data-source", default="synthetic",
                   choices=["synthetic", "provided", "prebuilt"],
                   help="synthetic: generate rows from the workload spec. provided: one jsonl "
                        "via --provided-data-s3 (split in-job). prebuilt: a dataset already "
                        "built by the standalone datagen tool, via --dataset-s3 (used as-is).")
    p.add_argument("--provided-data-s3", default=None,
                   help="s3://.../your_rows.jsonl when --data-source provided")
    p.add_argument("--dataset-s3", default=None,
                   help="s3://.../prefix with train/calibration/development.jsonl + workload.json "
                        "when --data-source prebuilt (produced by datagen/generate.py --s3 ...)")
    p.add_argument("--gen-endpoint", default=None,
                   help="OpenAI-compatible base URL for synthetic data generation (optional)")
    p.add_argument("--gen-model", default="gpt-4.1-mini")
    p.add_argument("--n-records", type=int, default=1200, help="total labelled records to build")
    p.add_argument("--seed", type=int, default=42)

    # fine-tune knobs
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4, help="torso+adapter LR (warm-start)")
    p.add_argument("--head-lr", type=float, default=2e-4,
                   help="readout-head LR (lower than the 1e-3 default: the head is already trained)")
    p.add_argument("--kl-frozen-weight", type=float, default=0.3,
                   help="anchor to the released model's answers; keeps general skill (0 disables)")
    p.add_argument("--replay-records", type=int, default=2000,
                   help="public replay rows mixed in to limit forgetting (0 disables)")
    p.add_argument("--group-by-length", type=int, default=1, choices=[0, 1])
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=0, help="0 = use the checkpoint's max_length")
    p.add_argument("--train-gpus", type=int, default=1,
                   help="GPUs for training: 1 (default, robust and plenty for a 2B/E2B "
                        "fine-tune) or 0 to use all visible GPUs. The multi-GPU DDP path is "
                        "only worth it for a large corpus.")

    # eval knobs
    p.add_argument("--eval-base", type=int, default=1, choices=[0, 1],
                   help="also evaluate the released model (the baseline)")
    p.add_argument("--recalibrate-base", type=int, default=1, choices=[0, 1],
                   help="recalibrate the released baseline on the same calibration slice "
                        "before serving it (fair apples-to-apples)")
    p.add_argument("--error-budget", type=float, default=0.05,
                   help="target error rate for the coverage@error business metric")
    p.add_argument("--posthoc-calibration", default="none",
                   choices=["none", "isotonic", "platt"],
                   help="also report a '<model> + <method>' variant with an extra confidence "
                        "calibrator fit on the calibration set (isotonic fixes non-uniform "
                        "miscalibration temperature scaling cannot)")
    return p.parse_args()


def main():
    args = parse_args()

    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session, get_execution_role
    from sagemaker.train.configs import Compute, SourceCode, StoppingCondition
    from sagemaker.train.model_trainer import ModelTrainer

    sess = Session()
    role = args.role or get_execution_role()
    region = args.region or sess.boto_region_name

    output_s3 = args.output_s3
    if not output_s3:
        import time

        output_s3 = f"s3://{sess.default_bucket()}/decider/{time.strftime('%Y%m%d-%H%M%S')}"
        print(f"[launch] --output-s3 not given; using {output_s3}")

    training_image = args.image_uri or image_uris.retrieve(
        framework="pytorch", region=region, version=args.pytorch_version,
        instance_type=args.instance_type, image_scope="training",
    )

    hyperparameters = {
        "output-s3": output_s3,
        "skip-eval": args.skip_eval,
        "skip-train": args.skip_train,
        "skip-calibrate": args.skip_calibrate,
        "init-from": args.init_from,
        "workload": args.workload,
        "data-source": args.data_source,
        "provided-data-s3": args.provided_data_s3 or "",
        "dataset-s3": args.dataset_s3 or "",
        "gen-endpoint": args.gen_endpoint or "",
        "gen-model": args.gen_model,
        "n-records": args.n_records,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "head-lr": args.head_lr,
        "kl-frozen-weight": args.kl_frozen_weight,
        "replay-records": args.replay_records,
        "group-by-length": args.group_by_length,
        "micro-batch": args.micro_batch,
        "max-length": args.max_length,
        "train-gpus": args.train_gpus,
        "eval-base": args.eval_base,
        "recalibrate-base": args.recalibrate_base,
        "error-budget": args.error_budget,
        "posthoc-calibration": args.posthoc_calibration,
    }

    environment = {
        "HF_HOME": "/opt/ml/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if args.strands_ref:
        environment["STRANDS_REF"] = args.strands_ref
        print(f"[launch] pinning strands-decider ref: {args.strands_ref}")
    tok = args.hf_token
    if not tok:
        import os

        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not tok:
            try:
                from huggingface_hub import get_token

                tok = get_token()
            except Exception:  # noqa: BLE001
                tok = None
    if tok:
        environment["HF_TOKEN"] = tok
        environment["HUGGING_FACE_HUB_TOKEN"] = tok
        print("[launch] HF token found and passed to the job environment.")
    else:
        print("[launch] no HF token found (set HF_TOKEN, run `huggingface-cli login`, or "
              "pass --hf-token). Gemma torsos are gated; Qwen torsos are public.")

    # Resolve src/ relative to THIS file, not the current working directory, so the
    # launcher works when invoked from anywhere (e.g. `python ../launch_job.py`).
    import os as _os

    src_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "src")
    source_code = SourceCode(
        source_dir=src_dir,
        requirements="requirements.txt",
        entry_script="entrypoint.py",
    )
    compute = Compute(
        instance_type=args.instance_type,
        instance_count=args.instance_count,
        volume_size_in_gb=args.volume_size,
        keep_alive_period_in_seconds=args.keep_alive,
    )

    trainer = ModelTrainer(
        sagemaker_session=sess,
        role=role,
        training_image=training_image,
        source_code=source_code,
        compute=compute,
        hyperparameters=hyperparameters,
        environment=environment,
        base_job_name=args.job_name,
        stopping_condition=StoppingCondition(max_runtime_in_seconds=args.max_run),
    )

    print(f"[launch] region={region}")
    print(f"[launch] role={role}")
    print(f"[launch] instance={args.instance_type} x{args.instance_count}")
    print(f"[launch] image={training_image}")
    print(f"[launch] init_from={args.init_from}  output={output_s3}")

    trainer.train(wait=args.wait)
    print("[launch] submitted.")
    if not args.wait:
        print("[launch] tip: re-run with --wait to stream logs, or watch the SageMaker console.")


if __name__ == "__main__":
    main()
