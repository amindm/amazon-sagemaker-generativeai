"""Shared helpers for the decision-model fine-tuning jobs.

Logging, GPU checks, HF token resolution, raw S3 sync (no tar), and a subprocess
runner. Ported from the mtp-finetune / toolcall training-job projects; model-specific
bits are dropped because the Strands Decider package owns the training loop.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys

LOG = logging.getLogger("decider-job")


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    return LOG


def is_sagemaker() -> bool:
    return "SM_MODEL_DIR" in os.environ or os.path.isdir("/opt/ml/input")


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def dist_info() -> tuple[int, int, int]:
    """(local_rank, rank, world_size). local_rank is -1 when not distributed."""
    return (
        int(os.environ.get("LOCAL_RANK", -1)),
        int(os.environ.get("RANK", 0)),
        int(os.environ.get("WORLD_SIZE", 1)),
    )


def num_gpus() -> int:
    try:
        import torch

        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


def assert_gpu_ready() -> None:
    """Fail fast on a container whose torch can't see the GPUs (before any download)."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA not available in this container. Decision-model training needs a GPU; "
            "check the instance type and that the image ships a CUDA-enabled torch."
        )
    LOG.info("CUDA ready: %d GPU(s) visible.", torch.cuda.device_count())


# ---------------------------------------------------------------------------
# Hugging Face token
# ---------------------------------------------------------------------------
def aws_region() -> str | None:
    for var in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        if os.environ.get(var):
            return os.environ[var]
    try:
        import boto3

        r = boto3.session.Session().region_name
        if r:
            return r
    except Exception:  # noqa: BLE001
        pass
    return None


def _apply_hf_token(token: str) -> str:
    token = token.strip()
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    try:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        LOG.info("Logged in to the Hugging Face Hub.")
    except Exception as e:  # noqa: BLE001
        LOG.warning("huggingface_hub.login() failed (%s); env vars are set.", e)
    return token


def resolve_hf_token() -> str | None:
    """env HF_TOKEN/HUGGING_FACE_HUB_TOKEN -> Secrets Manager (HF_TOKEN_SECRET_NAME)."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return _apply_hf_token(os.environ[var])

    secret_name = os.environ.get("HF_TOKEN_SECRET_NAME")
    if not secret_name:
        LOG.info("No HF token configured; assuming public checkpoint access (Qwen torsos).")
        return None
    try:
        import boto3

        client = boto3.client("secretsmanager", region_name=aws_region())
        token = (client.get_secret_value(SecretId=secret_name).get("SecretString") or "").strip()
        if token.startswith("{"):
            import json

            data = json.loads(token)
            token = (data.get("HF_TOKEN") or data.get("token") or "").strip()
        if not token:
            LOG.warning("Secret '%s' had no usable token.", secret_name)
            return None
        LOG.info("Loaded HF token from Secrets Manager secret '%s'.", secret_name)
        return _apply_hf_token(token)
    except Exception as e:  # noqa: BLE001
        LOG.warning("Could not load HF token from Secrets Manager (%s): %s [region=%s].",
                    secret_name, e, aws_region())
        return None


# ---------------------------------------------------------------------------
# Local scratch paths + raw S3 sync
# ---------------------------------------------------------------------------
def local_paths(work_dir: str | None = None) -> dict:
    if work_dir is None:
        work_dir = "/opt/ml/decider_work" if is_sagemaker() else "./job_out"
    paths = {
        "work": work_dir,
        "data": os.path.join(work_dir, "data"),
        "model": os.path.join(work_dir, "model"),                 # trained (uncalibrated)
        "calibrated_model": os.path.join(work_dir, "calibrated_model"),
        "checkpoints": os.path.join(work_dir, "checkpoints"),
        "results": os.path.join(work_dir, "results"),
    }
    for key in paths:
        os.makedirs(paths[key], exist_ok=True)
    return paths


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3 uri: {uri}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key.strip("/")


def s3_upload_dir(local_dir: str, s3_uri: str) -> None:
    import boto3

    s3 = boto3.client("s3", region_name=aws_region())
    bucket, prefix = parse_s3_uri(s3_uri)
    n = 0
    for root, _, files in os.walk(local_dir):
        for fn in files:
            lp = os.path.join(root, fn)
            rel = os.path.relpath(lp, local_dir)
            key = f"{prefix}/{rel}" if prefix else rel
            s3.upload_file(lp, bucket, key)
            n += 1
    LOG.info("uploaded %d files: %s -> %s", n, local_dir, s3_uri)


def s3_download_prefix(s3_uri: str, local_dir: str) -> None:
    """Recursively download everything under s3_uri -> local_dir (exact-dir match)."""
    import boto3

    s3 = boto3.client("s3", region_name=aws_region())
    bucket, prefix = parse_s3_uri(s3_uri)
    list_prefix = prefix.rstrip("/") + "/" if prefix else ""
    os.makedirs(local_dir, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    n = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(list_prefix):]
            if not rel or rel.endswith("/"):
                continue
            dest = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            s3.download_file(bucket, key, dest)
            n += 1
    LOG.info("downloaded %d files: %s -> %s", n, s3_uri, local_dir)


def s3_download_file(s3_uri: str, local_path: str) -> str:
    import boto3

    s3 = boto3.client("s3", region_name=aws_region())
    bucket, key = parse_s3_uri(s3_uri)
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    s3.download_file(bucket, key, local_path)
    LOG.info("downloaded %s -> %s", s3_uri, local_path)
    return local_path


def resolve_checkpoint_input(uri_or_id: str, local_dir: str) -> str:
    """S3 prefix -> download and return local_dir; anything else (Hub id / local path)
    is returned unchanged so the Strands package resolves it from the Hub."""
    if uri_or_id.startswith("s3://"):
        s3_download_prefix(uri_or_id, local_dir)
        return local_dir
    LOG.info("'%s' is not an S3 URI — treating as a Hub id / local path.", uri_or_id)
    return uri_or_id


def hf_snapshot(repo_id: str, local_dir: str) -> str:
    """Download a full Hugging Face checkpoint to a writable local dir (needed when we
    must calibrate it in place — you can't write temperatures into a Hub id)."""
    from huggingface_hub import snapshot_download

    os.makedirs(local_dir, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir)
    LOG.info("downloaded Hub checkpoint %s -> %s", repo_id, local_dir)
    return local_dir


def ensure_local_checkpoint(uri_or_id: str, local_dir: str) -> str:
    """Return a WRITABLE local directory holding the checkpoint, whether the input is an
    S3 prefix, a Hub id, or already a local path."""
    if uri_or_id.startswith("s3://"):
        s3_download_prefix(uri_or_id, local_dir)
        return local_dir
    if os.path.isdir(uri_or_id):
        LOG.info("checkpoint '%s' is already a local dir.", uri_or_id)
        return uri_or_id
    return hf_snapshot(uri_or_id, local_dir)


def run(cmd: list[str], env: dict | None = None, check: bool = True,
        cwd: str | None = None) -> int:
    LOG.info("exec (cwd=%s): %s", cwd or os.getcwd(), " ".join(cmd))
    proc = subprocess.Popen(cmd, env={**os.environ, **(env or {})}, cwd=cwd)
    proc.wait()
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


# ---------------------------------------------------------------------------
# Strands Decider repo — the training code lives at the REPO ROOT (training/,
# configs/, data/, evaluation/), NOT in the pip package. `python -m training.train`
# only resolves from a clone. So we clone + editable-install, and run training with
# cwd = the repo root. Pin a commit via STRANDS_REF for reproducibility.
# ---------------------------------------------------------------------------
STRANDS_REPO_URL = "https://github.com/strands-labs/strands-decider"


def ensure_strands_repo(dest: str | None = None, extras: str = "[train,dev]") -> str:
    """Clone the Strands Decider repo (if needed) and editable-install it. Returns the
    repo root to use as cwd for `python -m training.*` commands. Also provides the
    `strands-decider` serve/ask console scripts used at eval time."""
    if dest is None:
        dest = "/opt/ml/strands-decider" if is_sagemaker() else "./strands-decider"
    ref = os.environ.get("STRANDS_REF", "").strip()

    if not os.path.isdir(os.path.join(dest, "training")):
        if ref:
            run(["git", "clone", STRANDS_REPO_URL, dest])
            run(["git", "-C", dest, "checkout", ref])
        else:
            run(["git", "clone", "--depth", "1", STRANDS_REPO_URL, dest])
    else:
        LOG.info("strands-decider repo already present at %s", dest)

    # Editable install with the training extras (pulls transformers/peft/etc. at the
    # versions the package pins). fla/DeltaNet kernels are only needed by Qwen torsos;
    # the Gemma default does not require them.
    run([sys.executable, "-m", "pip", "install", "-e", f"{dest}{extras}"])
    LOG.info("strands-decider installed (editable) from %s", dest)
    return dest
