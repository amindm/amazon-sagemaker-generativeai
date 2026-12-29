"""Shared *behavior* for the logit-KD experiment notebooks — NO configuration.

This module deliberately contains no config constants (no region, role, image,
instances, plan ARNs, model IDs, or S3 paths). Every configurable value is owned
by the workflow notebooks and passed in explicitly. This module only provides:
  - session/client construction (given a region)
  - the ModelTrainer builder (given fully-specified config)
  - small helpers (bucket ensure, upload, channel, job_facts)

Rationale: config is per-notebook and must be visible/editable where it's used;
baking values into a shared module hides them and creates a stealth source of truth.
"""
import boto3
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import (
    Compute, SourceCode, InputData, OutputDataConfig, StoppingCondition,
)
from sagemaker.train.model_trainer import Mode

# --- Instance preference lists (SageMaker AI Training Jobs) --------------------
# https://aws.amazon.com/blogs/machine-learning/announcing-instance-preference-lists-
#   for-amazon-sagemaker-ai-training-jobs/
# An ordered list (up to 5) of acceptable instance types; SageMaker launches on the
# first type with available capacity and can attach a Training Plan per preference.
# This is a NEW SDK/API capability: it exists only on sagemaker>=<the release that
# shipped InstancePreference> (run `pip install --upgrade sagemaker`). We feature-detect
# it at import time so make_trainer can USE it when present and transparently FALL BACK
# to the classic single instance_type on an older SDK — the notebooks always declare a
# preference LIST, and it "just works" once the SDK supports it, with no notebook edits.
def _load_instance_preference():
    """Return the InstancePreference class if this SDK supports instance preference
    lists on Compute, else None. Probed across the known/candidate import paths so a
    later rename doesn't silently disable the feature."""
    # The Compute shape must actually carry the field, or building it is pointless.
    if "instance_preferences" not in getattr(Compute, "model_fields", {}):
        return None
    for path in (
        "sagemaker.core.shapes",             # public re-export (from sagemaker.core.shapes import InstancePreference)
        "sagemaker.core.shapes.shapes",      # concrete module the class lives in
        "sagemaker.train.configs",
        "sagemaker.core.training.configs",
    ):
        try:
            mod = __import__(path, fromlist=["InstancePreference"])
            cls = getattr(mod, "InstancePreference", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


InstancePreference = _load_instance_preference()
SUPPORTS_INSTANCE_PREFERENCES = InstancePreference is not None


def _normalize_preferences(instance_preferences):
    """Normalize the caller's ordered preference list to a list of plain dicts:
    ``[{"instance_type": str, "instance_count": int|None, "training_plan_arns": list|None}, ...]``.

    The canonical entry shape is ``(instance_type, reserved_capacity_arn)`` where the
    reserved-capacity (Flexible Training Plan) ARN defaults to None (on-demand):

      * a bare string                 -> "ml.p5.48xlarge"            (on-demand)
      * (type, reserved_arn)          -> ("ml.p5.48xlarge", PLAN_ARN) (reserved) or
                                         ("ml.g5.2xlarge", None)      (on-demand)
      * (type, count:int)             -> ("ml.g5.48xlarge", 4)  back-compat: an INT second
                                         element is read as instance_count, not an ARN
      * a dict                        -> {"instance_type": ..., "instance_count": ...,
                                          "training_plan_arns"/"reserved_capacity_arn": ...}

    Any entry may carry a reserved ARN; the list is tried in the order given (declared
    priority is preserved — reserved entries are NOT auto-promoted, so on-demand can
    outrank a reservation when you want it to). Keeping this SDK-agnostic (plain dicts)
    means the same notebook config drives both the real InstancePreference path and the
    single-instance fallback.
    """
    def _set_arn(d, arn):
        if arn:
            d["training_plan_arns"] = [arn] if isinstance(arn, str) else list(arn)

    norm = []
    for p in instance_preferences:
        if isinstance(p, str):
            d = {"instance_type": p}
        elif isinstance(p, (tuple, list)):
            if not p:
                raise ValueError(f"empty instance preference entry: {p!r}")
            d = {"instance_type": p[0]}
            if len(p) > 1 and p[1] is not None:
                # Disambiguate the 2nd element by type: an int is an instance_count
                # (back-compat compute-equivalency form); a str is a reserved-capacity ARN
                # (the canonical (type, reserved_arn) shape).
                second = p[1]
                if isinstance(second, bool):
                    raise TypeError(f"instance preference second element must be an ARN "
                                    f"string or an int count, got bool: {p!r}")
                elif isinstance(second, int):
                    d["instance_count"] = second
                elif isinstance(second, str):
                    _set_arn(d, second)
                else:
                    raise TypeError(f"instance preference second element must be a "
                                    f"reserved_capacity_arn (str) or instance_count (int), "
                                    f"got {type(second).__name__}: {p!r}")
            if len(p) > 2 and p[2] is not None:
                # Optional 3rd element: instance_count when the 2nd is the ARN.
                d["instance_count"] = p[2]
        elif isinstance(p, dict):
            d = {"instance_type": p.get("instance_type") or p.get("InstanceType")}
            if p.get("instance_count") or p.get("InstanceCount"):
                d["instance_count"] = p.get("instance_count") or p.get("InstanceCount")
            arns = (p.get("training_plan_arns") or p.get("TrainingPlanArns")
                    or p.get("training_plan_arn") or p.get("TrainingPlanArn")
                    or p.get("reserved_capacity_arn") or p.get("reserved_capacity_arns"))
            _set_arn(d, arns)
        else:
            raise TypeError(f"unrecognized instance preference entry: {p!r}")
        if not d.get("instance_type"):
            raise ValueError(f"instance preference missing an instance_type: {p!r}")
        norm.append(d)
    if not norm:
        raise ValueError("instance_preferences was empty")
    if len(norm) > 5:
        raise ValueError(f"instance preference lists allow at most 5 types, got {len(norm)}")
    # The caller's declared priority order is authoritative and preserved AS-IS — we do NOT
    # reorder reserved-capacity entries ahead of on-demand. Placing reserved capacity first
    # is a common choice, but not universal: a caller may deliberately prefer on-demand of a
    # newer/faster type over an older reserved type, so that decision stays with them (put a
    # reserved entry wherever you want it in the list). SageMaker still launches on the first
    # entry in THIS order that has capacity.
    return norm


def clients(region):
    """Return (session, sagemaker_client, s3_client, account_id) for a region."""
    # Use the top-level boto3.Session alias (always present) rather than
    # boto3.session.Session — the latter relies on the `boto3.session` SUBMODULE being
    # attribute-accessible, which can raise AttributeError in a notebook kernel where
    # `boto3` is shadowed or only partially imported.
    sess = boto3.Session(region_name=region)
    account = sess.client("sts").get_caller_identity()["Account"]
    return sess, sess.client("sagemaker"), sess.client("s3"), account


def ensure_bucket(s3, bucket, region):
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(Bucket=bucket,
                             CreateBucketConfiguration={"LocationConstraint": region})
    return bucket


def upload(s3, local, s3uri):
    b, key = s3uri.replace("s3://", "").split("/", 1)
    s3.upload_file(local, b, key)
    print("uploaded", local, "->", s3uri)
    return s3uri


def sha256_file(path, _chunk=1 << 20):
    """Streaming SHA-256 of a local file (hex)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_chunk), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_shared_split(s3, s3_uris, local_files=("data/train.jsonl", "data/val.jsonl",
                                                  "data/test.jsonl")):
    """Prove the train/val/test split is byte-identical across ISOLATED per-technique S3 slices.

    Now that each technique writes its data under its own prefix (seqkd-appliances/,
    logit-kd-live/, logit-kd-offline/) there is no shared S3 object to guarantee they match —
    so verify by CONTENT HASH instead: hash each local split file once, then hash the object
    stored at each technique's slice and assert every copy equals the local hash.

    s3_uris: {technique_label: base_s3_uri} e.g.
      {"logit-kd-live": "s3://.../logit-kd-live/data",
       "logit-kd-offline": "s3://.../logit-kd-offline/data"}
    local_files: the split files to check (relative paths, also the S3 key suffix).

    Returns {filename: {"local": hexdigest, technique_label: hexdigest, ...}} and prints a
    PASS/FAIL line per file. Raises AssertionError if any slice diverges from the local hash.
    """
    import hashlib, os
    report = {}
    ok_all = True
    for lf in local_files:
        name = os.path.basename(lf)
        local_hash = sha256_file(lf)
        row = {"local": local_hash}
        for label, base in s3_uris.items():
            b, key = (base.rstrip("/") + "/" + name).replace("s3://", "").split("/", 1)
            body = s3.get_object(Bucket=b, Key=key)["Body"].read()
            row[label] = hashlib.sha256(body).hexdigest()
        match = all(v == local_hash for k, v in row.items() if k != "local")
        ok_all = ok_all and match
        report[name] = row
        print(f"  [{'PASS' if match else 'FAIL'}] {name}: " +
              ", ".join(f"{k}={v[:8]}" for k, v in row.items()))
    assert ok_all, ("verify_shared_split: a technique's data slice diverges from the local "
                    "split — the per-technique copies are NOT identical.")
    print("verify_shared_split: all technique slices are byte-identical to the local split.")
    return report


def channel(name, s3uri):
    return InputData(channel_name=name, data_source=s3uri)


def make_trainer(*, job_name, entry_script, role, training_image,
                 s3_output_path, hyperparameters,
                 instance_preferences=None,
                 instance_type=None, training_plan_arn=None,
                 instance_count=1, volume_gb=None, max_runtime_h=24,
                 environment=None, compression_type=None, keep_alive_s=None):
    """Build a ModelTrainer for our custom src/ script. All config is explicit and
    required (keyword-only) — nothing is defaulted from module state.

    Instance capacity is specified ONE of two ways:

    instance_preferences: an ORDERED list (up to 5) of acceptable instance types —
                       SageMaker AI launches the job on the FIRST type with available
                       capacity, removing the manual InsufficientCapacity retry loop.
                       Each entry may be a bare type string ("ml.p5.48xlarge"), a
                       (type, count) tuple, or a dict with instance_type /
                       instance_count / training_plan_arn(s). A per-preference
                       training_plan_arns attaches reserved capacity to that entry;
                       list your reserved (plan-backed) type FIRST and cheaper
                       on-demand types after it for guaranteed-then-flexible capacity.
                       Requires an SDK that ships InstancePreference (see module-level
                       SUPPORTS_INSTANCE_PREFERENCES). On an OLDER SDK this transparently
                       falls back to a single-instance job using the FIRST preference's
                       type/count/plan, with a printed notice — so the notebooks can
                       always declare a list and it upgrades to true multi-type capacity
                       the moment `pip install --upgrade sagemaker` ships the feature.
    instance_type:     the classic single instance type. Backward-compatible path;
                       ignored when instance_preferences is given. Provide EITHER
                       instance_preferences OR instance_type.
    training_plan_arn: flexible reserved-capacity plan ARN for THIS job, or None
                       for on-demand. Applies to the single-instance path; for the
                       preference-list path, attach plans per-preference instead.
    volume_gb:         extra EBS volume size in GB, or None (default) to omit it.
                       GPU instances with local NVMe (g5/g6/g4dn/p4d/p5, ...) have a
                       FIXED local storage size and REJECT any VolumeSizeInGB
                       ("Invalid VolumeSizeInGB ... includes local instance storage
                       with a fixed total size"), so leave this None for them. Only
                       set it for instance types backed by EBS. NOTE: we pass None
                       through EXPLICITLY — the SDK's Compute.volume_size_in_gb field
                       otherwise defaults to 30, which would still be sent to (and
                       rejected by) a local-storage instance; None is excluded from
                       the request payload.
    keep_alive_s:      warm-pool KeepAlivePeriodInSeconds — keep the provisioned
                       instance(s) alive after the job so the NEXT job with the same
                       config reuses them (skips re-provisioning, big win when
                       iterating). None (default) = off. Max 3600s (1h). Set per
                       notebook. Compatible with reserved training plans: to reuse
                       the warm cluster, subsequent jobs must pass the SAME
                       training_plan_arn (our notebooks use the same constant, so
                       re-runs qualify). Requires warm-pool quota in the account.
    compression_type:  "NONE" to write SM_MODEL_DIR outputs as LOOSE files in S3
                       (instead of model.tar.gz). Needed for the precompute job so
                       the B sweep's teacher_logits channel can read bare files.
    """
    if (instance_preferences is None) == (instance_type is None):
        raise ValueError(
            "make_trainer: provide EXACTLY one of instance_preferences (ordered list) "
            "or instance_type (single). Got "
            f"instance_preferences={instance_preferences!r}, instance_type={instance_type!r}."
        )

    common_kwargs = dict(
        volume_size_in_gb=volume_gb,  # None => excluded from the request (see docstring)
        keep_alive_period_in_seconds=keep_alive_s,  # None => excluded from the request
    )

    if instance_preferences is not None:
        prefs = _normalize_preferences(instance_preferences)
        if SUPPORTS_INSTANCE_PREFERENCES:
            # SDK rule: if the top-level Compute.instance_count is unset, EVERY preference
            # must carry its own instance_count. So only pass the top-level count when at
            # least one entry lacks one (bare-string prefs); when every entry sets its own
            # count, omit the top-level so the per-entry counts win (e.g. compute-equivalency
            # lists like g6.48xlarge×2 / g5.48xlarge×4).
            all_have_counts = all("instance_count" in p for p in prefs)
            pref_kwargs = dict(common_kwargs)
            if not all_have_counts:
                pref_kwargs["instance_count"] = instance_count
            compute = Compute(
                instance_preferences=[InstancePreference(**p) for p in prefs],
                **pref_kwargs,
            )
            _order = " > ".join(
                p["instance_type"] + (f"×{p['instance_count']}" if "instance_count" in p else "")
                for p in prefs
            )
            print(f"[make_trainer] instance preference list ({len(prefs)}): {_order}")
        else:
            # Older SDK: no InstancePreference support. Fall back to the FIRST (highest
            # priority) preference so the notebook still runs, and say so loudly.
            first = prefs[0]
            compute = Compute(
                instance_type=first["instance_type"],
                instance_count=first.get("instance_count", instance_count),
                training_plan_arn=(first.get("training_plan_arns") or [None])[0],
                **common_kwargs,
            )
            _rest = ", ".join(p["instance_type"] for p in prefs[1:]) or "(none)"
            print(
                "[make_trainer] NOTE: this SageMaker SDK does not support instance "
                "preference lists yet; using the first preference "
                f"{first['instance_type']!r} only (fallbacks dropped: {_rest}). "
                "Run `pip install --upgrade sagemaker` to enable multi-type capacity."
            )
    else:
        compute = Compute(
            instance_type=instance_type,
            instance_count=instance_count,
            training_plan_arn=training_plan_arn,
            **common_kwargs,
        )
    source = SourceCode(
        source_dir="src",
        requirements="requirements.txt",
        entry_script=entry_script,
    )
    out_kwargs = {"s3_output_path": s3_output_path}
    if compression_type is not None:
        out_kwargs["compression_type"] = compression_type
    return ModelTrainer(
        training_mode=Mode.SAGEMAKER_TRAINING_JOB,
        role=role,
        base_job_name=job_name,
        training_image=training_image,
        source_code=source,
        compute=compute,
        stopping_condition=StoppingCondition(max_runtime_in_seconds=max_runtime_h * 3600),
        output_data_config=OutputDataConfig(**out_kwargs),
        hyperparameters=hyperparameters,
        environment=environment or {"HF_HUB_ENABLE_HF_TRANSFER": "1"},
    )


def _jobs_by_prefix(sm, base_name, max_pages=10):
    """List training jobs whose name STARTS WITH base_name, newest first.

    We page and filter client-side with startswith rather than using
    list_training_jobs(NameContains=...): NameContains is an unreliable substring
    matcher (it silently returned 0 jobs for 'logit-kd-live' while the
    job existed), so we do the matching ourselves for correctness.
    """
    out, tok = [], None
    for _ in range(max_pages):
        kw = dict(SortBy="CreationTime", SortOrder="Descending", MaxResults=100)
        if tok:
            kw["NextToken"] = tok
        r = sm.list_training_jobs(**kw)
        out += [j for j in r["TrainingJobSummaries"]
                if j["TrainingJobName"].startswith(base_name)]
        tok = r.get("NextToken")
        if not tok:
            break
    return out


def resolve_output_dir(sm, base_name):
    """Return the S3 directory of the latest COMPLETED job's loose output files.

    With OutputDataConfig CompressionType=NONE, SageMaker writes SM_MODEL_DIR
    contents as loose objects and reports the directory (not a .tar.gz) in
    ModelArtifacts.S3ModelArtifacts. This is what the B sweep's teacher_logits
    channel should point at. Raises if no matching job is Completed.
    """
    jobs = _jobs_by_prefix(sm, base_name)
    if not jobs:
        raise RuntimeError(f"no training job matching {base_name!r} — run this stage's training first.")
    # Use the LATEST job (newest first) and require IT to be Completed. Do NOT reach back to an
    # older completed run: if the most recent run is still InProgress/Failed, that means THIS run
    # isn't ready — silently attaching a stale prior adapter would score the wrong model.
    latest = jobs[0]
    if latest["TrainingJobStatus"] != "Completed":
        raise RuntimeError(
            f"latest {base_name!r} job {latest['TrainingJobName']} is "
            f"{latest['TrainingJobStatus']}, not Completed — wait for it to finish (do NOT attach a "
            f"stale prior run's adapter). Recent statuses: "
            f"{[(j['TrainingJobName'], j['TrainingJobStatus']) for j in jobs[:3]]}")
    d = sm.describe_training_job(TrainingJobName=latest["TrainingJobName"])
    art = d.get("ModelArtifacts", {}).get("S3ModelArtifacts")
    if not art:
        raise RuntimeError(f"{latest['TrainingJobName']} has no ModelArtifacts")
    # Loose output: strip a trailing model.tar.gz if compression wasn't NONE, so
    # this stays correct either way and always yields the directory prefix.
    if art.endswith("model.tar.gz"):
        art = art.rsplit("/", 1)[0]
    return art.rstrip("/")


def job_facts(sm, base_name):
    """Latest training job for a base name: status, billable seconds, instance,
    training plan. Used by the Compare notebook to build the resource table.

    Handles BOTH ResourceConfig shapes:
      * classic single-instance job -> ResourceConfig has InstanceType / TrainingPlanArn.
      * instance-preference-list job -> ResourceConfig has InstancePreferences (the
        requested ordered list) and SelectedInstanceType / SelectedInstanceCount (what
        SageMaker actually launched after the capacity sweep); there is NO top-level
        InstanceType key, so reading it raised KeyError. We report the SELECTED instance
        (what ran, which is what the resource table wants) and, when a preference list
        was used, also surface the requested order for context.
    """
    jobs = _jobs_by_prefix(sm, base_name)
    if not jobs:
        return {"base": base_name, "status": "not run yet"}
    d = sm.describe_training_job(TrainingJobName=jobs[0]["TrainingJobName"])
    rc = d.get("ResourceConfig", {})
    # Resolved instance: SelectedInstanceType (preference-list job) or InstanceType (classic).
    instance = rc.get("SelectedInstanceType") or rc.get("InstanceType")
    prefs = rc.get("InstancePreferences")
    facts = {
        "job": d["TrainingJobName"],
        "status": d["TrainingJobStatus"],
        "instance": instance,
        "billable_seconds": d.get("BillableTimeInSeconds"),
        # Plan: single-instance jobs carry it on ResourceConfig; preference-list jobs carry
        # it per-preference (on the SELECTED one). Fall back to "(on-demand)".
        "training_plan": rc.get("TrainingPlanArn", "(on-demand)"),
    }
    if prefs:
        facts["instance_preferences"] = [p.get("InstanceType") for p in prefs]
        # If the selected preference had a training plan attached, report it.
        for p in prefs:
            if p.get("InstanceType") == instance and p.get("TrainingPlanArns"):
                facts["training_plan"] = p["TrainingPlanArns"][0]
                break
    return facts


def watch_training_jobs(sm, job_bases, *, poll_seconds=30):
    """Poll one or more training jobs (launched with wait=False) until every one reaches a
    terminal state, refreshing their status in place in the notebook output area. Shared by the
    logit-KD notebooks so the identical watch loop isn't copy-pasted per stage.

    sm: sagemaker client. job_bases: list[str] of BASE job names (SageMaker appends a timestamp);
    each is resolved to its NEWEST launched job via _jobs_by_prefix. poll_seconds: refresh interval.

    Safe to re-run and safe to interrupt — KeyboardInterrupt only stops *watching*; the remote jobs
    keep running. Prints a per-job FAILED reason on terminal. Returns the {base: job_name} watch map.
    """
    import time as _time
    import datetime as _dt
    try:
        from IPython.display import clear_output
    except Exception:                       # non-notebook context: no in-place refresh
        def clear_output(*a, **k): pass

    terminal = {"Completed", "Failed", "Stopped"}
    # Resolve each base name to the newest actual job it launched.
    watch = {}
    for base in job_bases:
        jobs = _jobs_by_prefix(sm, base)
        if not jobs:
            print(f"no job found yet for {base!r} — did the launch cell run?")
        else:
            watch[base] = jobs[0]["TrainingJobName"]
    if not watch:
        raise SystemExit("nothing to watch")

    print("watching:", ", ".join(watch.values()))
    t0 = _time.time()
    try:
        while True:
            lines, done = [], 0
            for base, name in watch.items():
                d = sm.describe_training_job(TrainingJobName=name)
                st = d["TrainingJobStatus"]
                sec = d.get("SecondaryStatus", "")
                billed = d.get("BillableTimeInSeconds")
                done += st in terminal
                tail = f" | billed {billed}s" if billed else ""
                lines.append(f"  {name}: {st} ({sec}){tail}")
            elapsed = int(_time.time() - t0)
            stamp = _dt.datetime.now().strftime("%H:%M:%S")
            clear_output(wait=True)          # in-place refresh in the Jupyter output area
            print(f"[{stamp}] watched {elapsed}s  ({done}/{len(watch)} terminal)")
            print("\n".join(lines))
            if done == len(watch):
                break
            _time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("\n(stopped watching — remote jobs are unaffected and keep running)")
    else:
        print("\nAll jobs reached a terminal state.")
        for base, name in watch.items():
            d = sm.describe_training_job(TrainingJobName=name)
            st = d["TrainingJobStatus"]
            if st == "Failed":
                print(f"  {name} FAILED: {d.get('FailureReason', '(no reason given)')}")
            else:
                print(f"  {name}: {st}")
    return watch
