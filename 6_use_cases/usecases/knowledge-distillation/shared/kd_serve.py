"""Deploy + score distilled students — one consistent serving path for the whole project.

Every student here is a **LoRA adapter** on base Qwen/Qwen3-1.7B. We serve them the same way
in every stage, using the **DJL-LMI** container (vLLM backend) and SageMaker **inference
components**:

  * one BASE inference component hosts the base model with LoRA enabled;
  * each student is an ADAPTER inference component attached to that base IC (it references the
    base by name and points at the adapter's tar.gz in S3), so the base model loads ONCE and
    many adapters share it;
  * at invoke time the `InferenceComponentName` selects the base model or a specific adapter.

Why LMI/vLLM (not TGI): TGI's LoRA loader mis-maps Qwen3's separate q_proj/k_proj/v_proj onto
a fused `query_key_value` module and fails ("'Qwen3Attention' object has no attribute
'query_key_value'"). LMI's vLLM backend maps the per-projection PEFT modules correctly.

Deployment uses the **SageMaker Core** resource API (`Model` / `EndpointConfig` / `Endpoint` /
`InferenceComponent`), carries **capacity-aware instance pools** + an optional reserved-capacity
plan ARN + provisioning/startup/download timeouts — all CONFIGURED BY THE CALLER (the notebook
owns that config; no capacity defaults are baked in here). Scoring uses
sagemaker-runtime.invoke_endpoint with the LMI request/response schema.

This module does NOT import kd_eval; the notebook composes score_endpoint's raw text outputs
with kd_eval.extract_verdict / verdict_metrics.
"""
import json
import re
import time


def lmi_image(region, instance_type=None):
    """Resolve the DJL-LMI inference container (vLLM backend) for a region.

    e.g. us-west-2 -> .../djl-inference:0.36.0-lmi27.0.0-cu130 . The image is not hardcoded so
    it stays correct across regions/SDK updates.
    """
    from sagemaker.core import image_uris
    return image_uris.retrieve("djl-lmi", region=region)


def build_instance_pools(priority):
    """Turn a notebook-provided priority list into SageMaker Core `InstancePool` objects.

    `priority` is a list of (instance_type, priority) tuples, e.g.
    [("ml.g5.4xlarge", 1), ("ml.g6.4xlarge", 2), ("ml.g6e.4xlarge", 3)]. SageMaker provisions
    from the lowest priority number first, falling back to the next pool on a capacity shortage.
    This module holds no default list — the pool is CONFIG and lives in the notebook.
    """
    from sagemaker.core.shapes import InstancePool
    return [InstancePool(instance_type=t, priority=p) for t, p in priority]


def _capacity_reservation(capacity_reservation_arn):
    """Build a ProductionVariant CapacityReservationConfig from a reserved-capacity plan ARN,
    or None for on-demand. The ARN is notebook config (from the training/reserved-capacity plan)."""
    if not capacity_reservation_arn:
        return None
    from sagemaker.core.shapes import ProductionVariantCapacityReservationConfig
    return ProductionVariantCapacityReservationConfig(
        capacity_reservation_preference="capacity-reservations-only",
        ml_reservation_arn=capacity_reservation_arn,
    )


def preflight_reservation(reservation_arn, *, region, poll_seconds=60, max_wait_seconds=None,
                          _sleep=time.sleep):
    """Preflight-check a Flexible Training Plan ARN before pinning an endpoint to it.

    Resolves what the caller should ACTUALLY pass as ``capacity_reservation_arn`` to
    ``deploy_base_endpoint``:

      * ``reservation_arn is None``  -> returns None (caller wanted on-demand; nothing to check).
      * plan **Active**              -> returns the same ARN (reserved capacity is usable now).
      * plan **Pending**/**Scheduled** (not usable yet) -> LOOPS, re-describing every
        ``poll_seconds`` until the plan (and its reserved-capacity summaries) go Active,
        then returns the ARN. Waits up to ``max_wait_seconds`` (None = wait indefinitely).
      * plan **Expired**/**Failed**  -> notifies the user and returns **None** so the caller
        falls back to the on-demand instance pools.

    Why status-only: DescribeTrainingPlan does NOT expose live used-vs-free instance counts, so
    "has available capacity" can only be inferred from Status == Active at both the plan and the
    reserved-capacity-summary level. A plan that is Active but momentarily oversubscribed can
    still fail at deploy time with "insufficient capacity"; that surfaces from
    deploy_base_endpoint itself, not here.

    Accepts a training-plan ARN or a bare plan name. Returns the ARN to use, or None for
    on-demand fallback.
    """
    if not reservation_arn:
        return None

    import boto3
    sm = boto3.client("sagemaker", region_name=region)
    plan_name = reservation_arn.split("/")[-1] if "/" in reservation_arn else reservation_arn

    # Statuses that mean "usable / becoming usable": Active is usable now; Scheduled/Pending
    # will become usable, so we wait. Expired/Failed are terminal-unusable -> on-demand.
    WAIT_STATES     = {"Pending", "Scheduled"}
    FALLBACK_STATES = {"Expired", "Failed"}

    waited = 0
    while True:
        d = sm.describe_training_plan(TrainingPlanName=plan_name)
        status = d.get("Status")
        rc = d.get("ReservedCapacitySummaries") or []
        rc_states = {r.get("Status") for r in rc}

        # Usable now: plan Active AND every reserved-capacity summary Active (or none reported).
        if status == "Active" and (not rc_states or rc_states <= {"Active"}):
            print(f"[preflight] training plan '{plan_name}' is Active with reserved capacity "
                  f"({d.get('TotalInstanceCount')}x {_rc_instance_types(rc)}). Using reserved capacity.")
            return reservation_arn

        if status in FALLBACK_STATES:
            print(f"[preflight] training plan '{plan_name}' is {status}: "
                  f"{d.get('StatusMessage', '(no message)')}\n"
                  f"[preflight] reserved capacity is NOT usable -> falling back to ON-DEMAND "
                  f"instance pools.")
            return None

        # Active-plan but a summary isn't Active yet (multi-window plan between reservations),
        # or plan is Pending/Scheduled: wait and re-check.
        if status in WAIT_STATES or status == "Active":
            if max_wait_seconds is not None and waited >= max_wait_seconds:
                print(f"[preflight] waited {waited}s for training plan '{plan_name}' "
                      f"(status={status}, capacity={sorted(rc_states)}) without it becoming "
                      f"usable -> falling back to ON-DEMAND instance pools.")
                return None
            print(f"[preflight] training plan '{plan_name}' not usable yet "
                  f"(status={status}, capacity={sorted(rc_states) or 'n/a'}); "
                  f"waited {waited}s, re-checking in {poll_seconds}s ...")
            _sleep(poll_seconds)
            waited += poll_seconds
            continue

        # Unknown/unexpected status: don't spin forever on something we don't understand.
        print(f"[preflight] training plan '{plan_name}' has unexpected status={status!r} "
              f"({d.get('StatusMessage', '')}) -> falling back to ON-DEMAND instance pools.")
        return None


def _rc_instance_types(reserved_capacity_summaries):
    """Compact 'ml.p5.4xlarge' (or comma-joined set) for the preflight status line."""
    types = sorted({r.get("InstanceType") for r in reserved_capacity_summaries if r.get("InstanceType")})
    return ", ".join(types) if types else "?"


def _variant(*, variant_name, instance_pools, capacity_reservation_arn, instance_type,
             provision_timeout_s, startup_timeout_s, download_timeout_s):
    """Build the ProductionVariant for an IC-based endpoint (no model on the variant — the
    inference components bring the models). Encapsulates the shared capacity logic:

      * reserved capacity pins ONE instance type and cannot be mixed with on-demand pools, so a
        reservation requires exactly one pool (the plan's type) — more than one raises;
      * a one-entry pool has no fallback, so it collapses to a plain instance type;
      * otherwise the capacity-aware pool is used;
      * provisioning/startup/download timeouts bound each deploy phase so it FAILS rather than
        hangs (capacity shortage, container crash-loop, stuck download).
    """
    from sagemaker.core.shapes import ProductionVariant
    kw = dict(variant_name=variant_name, initial_instance_count=1,
              variant_instance_provision_timeout_in_seconds=provision_timeout_s,
              container_startup_health_check_timeout_in_seconds=startup_timeout_s,
              model_data_download_timeout_in_seconds=download_timeout_s)
    crc = _capacity_reservation(capacity_reservation_arn)
    if crc is not None:
        if instance_pools:
            if len(instance_pools) > 1:
                # A reserved (Flexible Training Plan) endpoint cannot be mixed with on-demand
                # instance pools — fail loudly rather than silently deploying some other type.
                raise ValueError(
                    "capacity_reservation_arn is set, but instance_pools lists "
                    f"{[t for t, _ in instance_pools]}. Reserved capacity can't be mixed with "
                    "on-demand pools: pass exactly ONE pool, the plan's instance type "
                    "(e.g. [('ml.p5.4xlarge', 1)]), or set the reservation to None for on-demand.")
            kw["instance_type"] = instance_pools[0][0]
        else:
            kw["instance_type"] = instance_type
        kw["capacity_reservation_config"] = crc
    elif instance_pools and len(instance_pools) == 1:
        kw["instance_type"] = instance_pools[0][0]
    elif instance_pools:
        kw["instance_pools"] = build_instance_pools(instance_pools)
    else:
        kw["instance_type"] = instance_type
    return ProductionVariant(**kw)


def sanitize_name(name):
    """Make a string a valid SageMaker resource name: ^[a-zA-Z0-9](-*[a-zA-Z0-9])*$.

    Endpoint/model/component names allow only alphanumerics and dashes. Arm ids like
    'live' / 'offline_k64' contain underscores, so we map any non-alphanumeric run to a single
    dash and trim. (The arm id itself is kept intact for results/*.json — only the AWS
    resource name is sanitized.)
    """
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-")
    return s or "endpoint"


def deploy_base_endpoint(*, endpoint_name, role, region,
                         base_model_id="Qwen/Qwen3-1.7B",
                         instance_pools=None, capacity_reservation_arn=None, instance_type=None,
                         max_lora_rank=16, max_loras=8, num_gpus=1,
                         provision_timeout_s=900, startup_timeout_s=900, download_timeout_s=600,
                         image_uri=None, wait=True, serving_model_id=None, extra_environment=None):
    """Create a pooled endpoint hosting ONE base inference component (base model + LoRA enabled).

    Students are then attached as adapter ICs with `attach_adapter`. Returns
    (endpoint_name, base_ic_name). All capacity config is caller-provided (see `_variant`).

    serving_model_id: HF repo the container actually LOADS, when it should differ from `base_model_id`
    (default: same). Use it to serve a bf16 copy of a quantized model — e.g. GPT-OSS ships MXFP4 weights
    whose vLLM repack kernel failed on this host's driver (CUDA 535) with 'PTX was compiled with an
    unsupported toolchain'; serving the bf16 weights avoids that path. LoRA adapters trained on the
    dequantized base apply to the bf16 copy. extra_environment: extra container env (e.g. OPTION_DTYPE).

    LMI LoRA env on the base container: OPTION_ENABLE_LORA=true, OPTION_MAX_LORA_RANK
    (>= the adapters' rank; our students train at lora-r=16), OPTION_MAX_LORAS (how many
    adapters may be mixed in one batch).
    """
    from sagemaker.core.resources import (Model, EndpointConfig, Endpoint, InferenceComponent)
    from sagemaker.core.shapes import (
        ContainerDefinition, InferenceComponentSpecification,
        InferenceComponentComputeResourceRequirements, InferenceComponentRuntimeConfig,
        InferenceComponentStartupParameters,
    )
    if not instance_pools and not instance_type:
        raise ValueError("deploy_base_endpoint needs instance_pools=[(type, priority), ...] "
                         "or instance_type=... (capacity config lives in the notebook).")

    endpoint_name = sanitize_name(endpoint_name)
    cfg_name = sanitize_name(endpoint_name + "-cfg")
    model_name = sanitize_name(endpoint_name + "-base-model")
    base_ic = sanitize_name(endpoint_name + "-base")
    image_uri = image_uri or lmi_image(region)

    # Base model: LMI/vLLM serving the base with LoRA enabled.
    Model.create(
        model_name=model_name,
        execution_role_arn=role,
        primary_container=ContainerDefinition(
            image=image_uri,
            environment={
                "HF_MODEL_ID": serving_model_id or base_model_id,
                "OPTION_ENABLE_LORA": "true",
                "OPTION_MAX_LORA_RANK": str(max_lora_rank),
                "OPTION_MAX_LORAS": str(max_loras),
                "OPTION_TENSOR_PARALLEL_DEGREE": str(num_gpus),
                **(extra_environment or {}),
            },
        ),
    )

    # IC-based endpoint: the production variant carries NO model (each IC brings its own) and
    # the endpoint config carries the execution role so SageMaker can fetch component artifacts.
    EndpointConfig.create(
        endpoint_config_name=cfg_name,
        execution_role_arn=role,
        production_variants=[_variant(
            variant_name=endpoint_name,
            instance_pools=instance_pools, capacity_reservation_arn=capacity_reservation_arn,
            instance_type=instance_type, provision_timeout_s=provision_timeout_s,
            startup_timeout_s=startup_timeout_s, download_timeout_s=download_timeout_s)],
    )
    endpoint = Endpoint.create(endpoint_name=endpoint_name, endpoint_config_name=cfg_name)
    endpoint.wait_for_status("InService")

    InferenceComponent.create(
        inference_component_name=base_ic,
        endpoint_name=endpoint_name,
        variant_name=endpoint_name,
        specification=InferenceComponentSpecification(
            model_name=model_name,
            compute_resource_requirements=InferenceComponentComputeResourceRequirements(
                number_of_accelerator_devices_required=num_gpus,
                min_memory_required_in_mb=8192,
            ),
            startup_parameters=InferenceComponentStartupParameters(
                model_data_download_timeout_in_seconds=download_timeout_s,
                container_startup_health_check_timeout_in_seconds=startup_timeout_s,
            ),
        ),
        runtime_config=InferenceComponentRuntimeConfig(copy_count=1),
    )
    if wait:
        InferenceComponent.get(inference_component_name=base_ic).wait_for_status("InService")
    return endpoint_name, base_ic


def attach_adapter(*, endpoint_name, base_ic_name, adapter_component_name, adapter_s3_uri,
                   wait=True, replace=False):
    """Attach one LoRA student as an adapter inference component on the shared base IC.

    The adapter IC references the base IC by name and points at the adapter's tar.gz in S3;
    it uses the base IC's compute (no ComputeResourceRequirements). Invoke it later by passing
    `InferenceComponentName=adapter_component_name`. Returns the adapter IC name.

    IDEMPOTENT: if an IC with this name already exists, its current artifact is compared to
    adapter_s3_uri. When they MATCH, the existing IC is reused (waited to InService) — so a
    scoring cell can be re-run safely without a create-already-exists crash, and without the
    delete/re-attach race that leaves invokes hitting a not-yet-InService component. When they
    DIFFER (a new training run), the stale IC is deleted and recreated so the adapter is never
    silently stale. Pass replace=True to force delete+recreate even when the artifact matches.
    """
    from sagemaker.core.resources import InferenceComponent
    from sagemaker.core.shapes import (InferenceComponentSpecification,
                                       InferenceComponentContainerSpecification)
    name = sanitize_name(adapter_component_name)

    existing = None
    try:
        existing = InferenceComponent.get(inference_component_name=name)
    except Exception:
        existing = None  # not found -> fall through to create

    if existing is not None:
        cur = None
        try:
            cur = existing.specification.container.artifact_url
        except Exception:
            cur = None
        if not replace and cur == adapter_s3_uri:
            # Same adapter already attached — reuse it (this is the safe re-run path).
            if wait:
                existing.wait_for_status("InService")
            return name
        # Artifact changed (or replace forced): tear the stale IC down before recreating so the
        # new adapter actually takes effect (create would otherwise fail on the existing name).
        existing.delete()
        existing.wait_for_delete()

    InferenceComponent.create(
        inference_component_name=name,
        endpoint_name=sanitize_name(endpoint_name),
        specification=InferenceComponentSpecification(
            base_inference_component_name=base_ic_name,
            container=InferenceComponentContainerSpecification(artifact_url=adapter_s3_uri),
        ),
    )
    if wait:
        InferenceComponent.get(inference_component_name=name).wait_for_status("InService")
    return name


def _prompt_from_messages(messages):
    """The eval record's messages minus the final assistant turn = the prompt."""
    return [m for m in messages if m["role"] != "assistant"]


def chat_template_renderer(tokenizer_id="Qwen/Qwen3-1.7B", *, format_hint=None, template_kwargs=None):
    """Return a `messages -> prompt string` callable that formats the prompt with the model's
    chat template, exactly as training did (apply_chat_template(..., add_generation_prompt=True)).

    Pass the result as `apply_chat_template=` to score_endpoint. This is essential for chat/
    instruct fine-tuned students: they learned the Qwen chat format, so feeding a plain
    concatenated string at eval time makes them ramble and never emit the trained 'Verdict:'
    line — answers come back coherent but UNPARSEABLE. The tokenizer is loaded once and reused.
    enable_thinking=False stops Qwen3 from emitting a <think> block the parser must strip.

    template_kwargs: extra variables passed to the chat template. Default: for a GPT-OSS (Harmony)
    tokenizer, {"reasoning_effort": "low"} — the Harmony template otherwise defaults to medium
    effort, and a long `analysis` channel can exhaust max_new_tokens before the `final` channel
    (and its <verdict> tag) is reached. The analysis channel is stripped by kd_eval either way.
    Ignored for templates that don't use the variable.

    format_hint: optional string appended to the LAST user turn's content before templating. Use
    it to reinforce the exact output format — under chat formatting the student tends to naturalize
    the label (e.g. write "Good Fit" instead of "good_fit"), so a hint like
    "End your answer with exactly one of these tokens: good_fit, partial_fit, or poor_fit."
    nudges it back to the canonical vocabulary the parser expects. This keeps the message ROLES
    identical to training (still user->assistant, no injected system turn) and leaves the eval
    dataset untouched; it only strengthens the instruction already present in the user turn.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    if template_kwargs is None:
        template_kwargs = {"reasoning_effort": "low"} if "<|channel|>" in tok.get_vocab() else {}

    def _with_hint(prompt_msgs):
        if not format_hint:
            return prompt_msgs
        msgs = [dict(m) for m in prompt_msgs]  # shallow copy so we never mutate the caller's rows
        for m in reversed(msgs):
            if m.get("role") == "user":
                m["content"] = f"{m['content']}\n\n{format_hint}"
                break
        return msgs

    def render(prompt_msgs):
        prompt_msgs = _with_hint(prompt_msgs)
        try:
            return tok.apply_chat_template(prompt_msgs, add_generation_prompt=True,
                                           tokenize=False, enable_thinking=False, **template_kwargs)
        except TypeError:
            return tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False,
                                           **template_kwargs)
    return render


def _render_prompt(prompt_msgs, apply_chat_template):
    """Turn the prompt messages into the single input string LMI expects. Uses a caller-supplied
    chat template if given (recommended — matches training); otherwise concatenates turns."""
    if apply_chat_template is not None:
        return apply_chat_template(prompt_msgs)
    return "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs)


def score_endpoint(rt, endpoint_name, eval_rows, *, inference_component=None,
                   max_new_tokens=512, temperature=0.0, apply_chat_template=None,
                   gen_params=None, concurrency=1, progress=True, progress_every=None,
                   return_errors=False):
    """Run each eval row's prompt through an LMI inference component; return the generated texts.

    rt: sagemaker-runtime client. eval_rows: list of {"messages": [...]} records.
    inference_component: the IC to route to — the base IC for the untuned base arm, or a
    student's adapter IC. Passed as InferenceComponentName (this is how SageMaker selects an
    adapter IC; no adapter header/route needed).
    apply_chat_template: optional callable(messages)->str to build the input string.
    gen_params: optional dict merged into the LMI "parameters" (e.g. repetition_penalty,
    no_repeat_ngram_size, top_p). Use it to suppress the degenerate phrase-repetition a
    strongly-trained student can fall into — a repeating loop fills the token budget and never
    reaches the verdict line, so the answer parses as None (looks unparseable but is really a
    decode pathology). Caller-supplied so no decoding policy is baked into this shared module.
    concurrency: number of in-flight invoke_endpoint calls. The LMI/vLLM backend does continuous
    batching, so firing many requests at once is far faster than one-at-a-time (the invoke is
    network-bound, so threads suffice). Default 1 = the original sequential behaviour. Results are
    returned in the SAME ORDER as eval_rows regardless of concurrency. Keep it modest (e.g. 16–32);
    too high can trip SageMaker request throttling. boto3 clients are thread-safe for invoke.
    progress: if True (default), print a live in-place feed as rows complete — count done, rows/s
    throughput, ETA, and a RUNNING error tally (so throttling/timeouts show up DURING the run, not
    just at the end). Set False to silence it.
    progress_every: update the progress line every N completed rows (default: about every 5%).

    LMI request schema: {"inputs": <str>, "parameters": {...}}; response: {"generated_text": ...}.
    A per-row generation error (invoke raised, or empty response) is captured rather than
    crashing the eval — its text slot becomes "" and, with return_errors=True, its error slot
    holds a short reason. This lets the caller tell a BROKEN ENDPOINT (generation errors) apart
    from a MODEL that answered but didn't parse into a verdict.

    Returns list[str] by default, or (texts, errors) when return_errors=True.
    """
    extra = {"InferenceComponentName": inference_component} if inference_component else {}

    def _score_one(row):
        """Invoke the endpoint for a single row; return (text, error) — never raises."""
        prompt = _render_prompt(_prompt_from_messages(row["messages"]), apply_chat_template)
        params = {"max_new_tokens": max_new_tokens,
                  "temperature": temperature, "do_sample": temperature > 0}
        if gen_params:
            params.update(gen_params)
        payload = {"inputs": prompt, "parameters": params}
        try:
            resp = rt.invoke_endpoint(EndpointName=endpoint_name, ContentType="application/json",
                                      Body=json.dumps(payload), **extra)
            body = json.loads(resp["Body"].read())
            text = _extract_text(body)
            if text is None or (isinstance(text, str) and text.strip() == ""):
                return "", "empty response from endpoint"
            return text, None
        except Exception as e:
            # e.g. ModelError (bad component / adapter), throttling, timeout.
            return "", f"{type(e).__name__}: {str(e)[:120]}"

    n = len(eval_rows)
    results = [None] * n  # fill by index so output order == eval_rows order regardless of completion order

    def _report(done, err_so_far, start_t, kinds):
        """Print a progress line: which endpoint/arm, throughput, ETA, running error tally.
        Each update is its OWN line (no carriage-return overwrite) so a transient throttling
        spike stays on screen — you can see WHEN issues happened, not just the latest state."""
        import time as _t
        elapsed = _t.time() - start_t
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (n - done) / rate if rate > 0 else 0.0
        tag = ""
        if err_so_far:
            tag = f" | {err_so_far} errors"
            if any("Throttl" in k or "Timeout" in k for k in kinds):
                tag += " (THROTTLING/TIMEOUT — consider lowering concurrency)"
        print(f"  [{_label}] {done}/{n} | {rate:4.1f} rows/s | ETA {eta:5.0f}s{tag}",
              flush=True)

    import time as _time
    from collections import Counter
    # Label the feed so concurrent/successive arms are distinguishable (B shares one endpoint across
    # its k-arms, differing only by inference component, so include the IC when present).
    _label = f"{endpoint_name}" + (f" / {inference_component}" if inference_component else "")
    start = _time.time()
    kinds = Counter()
    done = err_so_far = 0
    step = progress_every if progress_every and progress_every > 0 else max(1, n // 20)

    if concurrency and concurrency > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(_score_one, row): i for i, row in enumerate(eval_rows)}
            for fut in as_completed(futs):
                i = futs[fut]
                text, err = fut.result()
                results[i] = (text, err)
                done += 1
                if err:
                    err_so_far += 1
                    kinds[err.split(":", 1)[0]] += 1
                if progress and (done % step == 0 or done == n):
                    _report(done, err_so_far, start, kinds)
    else:
        for i, row in enumerate(eval_rows):
            text, err = _score_one(row)
            results[i] = (text, err)
            done += 1
            if err:
                err_so_far += 1
                kinds[err.split(":", 1)[0]] += 1
            if progress and (done % step == 0 or done == n):
                _report(done, err_so_far, start, kinds)

    outs = [t for t, _ in results]
    errs = [e for _, e in results]

    # Final summary so a throttled/overwhelmed endpoint is LOUD, not silently folded into a
    # slightly-worse accuracy number — important when concurrency>1 hides per-request failures.
    n_err = sum(1 for e in errs if e)
    if n_err:
        summary = ", ".join(f"{k}: {v}" for k, v in kinds.most_common())
        print(f"score_endpoint [{_label}]: {len(errs)} rows | {len(errs) - n_err} ok | "
              f"{n_err} errors  ({summary})")
        if any("Throttl" in k or "Timeout" in k for k in kinds):
            print("  ^ throttling/timeout detected — the endpoint may be overwhelmed; "
                  "lower `concurrency` and re-run.")
    else:
        print(f"score_endpoint [{_label}]: {len(errs)} rows | all ok")

    return (outs, errs) if return_errors else outs


def _extract_text(body):
    """Pull generated text from LMI's response shapes (and tolerate a couple of variants)."""
    if isinstance(body, dict):
        if "generated_text" in body:
            return body["generated_text"]
        if "choices" in body and body["choices"]:
            ch = body["choices"][0]
            return ch.get("text") or ch.get("message", {}).get("content", "")
    if isinstance(body, list) and body:
        return body[0].get("generated_text", "")
    return json.dumps(body)


def teardown_endpoint(endpoint_name, *, region=None, delete_config=True):
    """Delete an IC-based endpoint: adapter ICs (children) first, then the base IC, then the
    endpoint, then its config (best-effort, ignore missing).

    Inference components do not cascade-delete, and an adapter IC references its base IC, so
    children must go before parents. Adapters are identified structurally by
    Specification.BaseInferenceComponentName, not by name.
    """
    import boto3
    from sagemaker.core.resources import Endpoint, EndpointConfig, InferenceComponent
    endpoint_name = sanitize_name(endpoint_name)
    smc = boto3.client("sagemaker", region_name=region) if region else boto3.client("sagemaker")

    try:
        ics = smc.list_inference_components(
            EndpointNameEquals=endpoint_name, MaxResults=100).get("InferenceComponents", [])
    except Exception:
        ics = []

    def _is_adapter(name):
        try:
            spec = smc.describe_inference_component(
                InferenceComponentName=name).get("Specification", {}) or {}
            return bool(spec.get("BaseInferenceComponentName"))
        except Exception:
            return False

    names = [ic["InferenceComponentName"] for ic in ics]
    children = [n for n in names if _is_adapter(n)]
    parents = [n for n in names if n not in children]
    for name in children + parents:
        try:
            ic = InferenceComponent(inference_component_name=name)
            ic.delete(); ic.wait_for_delete()
            print("  deleted component:", name, "(adapter)" if name in children else "(base)")
        except Exception as e:
            print("  skip component", name, "->", type(e).__name__)

    cfg = None
    if delete_config:
        try:
            cfg = smc.describe_endpoint(EndpointName=endpoint_name).get("EndpointConfigName")
        except Exception:
            pass
    try:
        ep = Endpoint(endpoint_name=endpoint_name); ep.delete(); ep.wait_for_delete()
        print("deleted endpoint:", endpoint_name)
    except Exception as e:
        print("skip endpoint", endpoint_name, "->", type(e).__name__)
    if cfg:
        try:
            EndpointConfig(endpoint_config_name=cfg).delete()
            print("  deleted endpoint config:", cfg)
        except Exception as e:
            print("  skip config", cfg, "->", type(e).__name__)
