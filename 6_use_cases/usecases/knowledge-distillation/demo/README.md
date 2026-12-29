# Knowledge-Distillation Fit Demo

A live Streamlit app that shows **how the different distillation techniques judge product
fit for a shopper's need** — and scores them head-to-head on the *same* need and the *same*
products against a ground-truth verdict.

It makes the pipeline's result tangible in a retail setting: build a scenario, pick the
techniques to test, and see which ones get the verdict right — and how well they reason.

## What it does

1. **Build a scenario** — a random held-out need, a **new** need written by stage 1's
   generator, or **your own** need (and optionally your own product record).
2. **Pick techniques** (any of the 8 arms) — they run one after another on the shared
   endpoint. Every (need, product) pair has a ground-truth verdict (the stored judge label, or
   labeled live by the pipeline's verdict judge), so each answer is marked ✔/✘ and each
   technique gets a scorecard: correct/N, accuracy, no-verdict and error counts, latency, and
   optionally reasoning-quality scores from the shared quality judge.

Within a scenario every technique judges the **identical** products with the identical
prompt, so the comparison is apples-to-apples.

## How it reuses the pipeline

The demo does **not** re-implement serving. It imports the shared helpers so its
behaviour matches the notebooks exactly:

- `shared/kd_serve.py` — `score_endpoint` (LMI invoke with the trained chat template)
  and `chat_template_renderer` (with the production `<verdict>` format hint).
- `shared/kd_eval.py` — `split_verdict` / `extract_verdict` (the canonical verdict parse).

Prompts are rebuilt in the exact production shape: the chosen need's text recombined
with each candidate product's record, one user turn, `Product:` block then
`Shopper need:` block.

## Prerequisites — deploy the endpoint first

The demo calls **live** endpoints. Nothing is hardcoded; it reads the endpoint and
inference-component names from `2-teacher-student-selection/data/student_config.json`
(written by stage 2b). Before running the demo:

1. **Stage 2b** (`2b-student.ipynb`) — deploys the shared base endpoint and writes
   `student_config.json` (`base_endpoint_name`, `base_ic_name`).
2. **Stages 3 / 4 / 5 / 6** — each attaches its arm's LoRA **adapter inference component**
   to that shared endpoint (`sft-labels`, `seq-KD`, `live`, `k8`, `k128`, `onpolicy`).
   The `onpolicy-pure` arm (λ=1) is attached by hand when both on-policy variants are
   demoed, since stage 6 attaches its latest run as `onpolicy`.

If an arm's adapter isn't attached, selecting it will surface a scoring error (the base
arm always works once 2b has run).

> The app detects a missing `student_config.json` and shows setup instructions instead
> of crashing.

## Run

```bash
pip install -r demo/requirements.txt
# AWS creds/region via the usual chain (env, profile, or the region box in the sidebar)
streamlit run demo/app.py
```

### Opening it from SageMaker Studio

Streamlit listens on port 8501 inside the JupyterLab space; open it through the space's
Jupyter proxy. Use the **space's own hostname**, not the domain-level
`d-<domain-id>.studio...` host — that one doesn't identify the space and fails with a
security-token error (especially with several spaces open). Get the space URL with:

```bash
aws sagemaker describe-space --domain-id <domain-id> --space-name <space-name> --query Url --output text
# -> https://<space-host>.studio.<region>.sagemaker.aws/jupyterlab/default
```

and append `/proxy/8501/` (keep the trailing slash). Open the space's JupyterLab first in
the same browser so the proxy reuses its session. Launch headless for the proxy:

```bash
streamlit run demo/app.py --server.port 8501 --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false
```

Then: choose a need → choose an arm → **Run**. Switch arms and run again to populate the
side-by-side comparison.

## Notes

- **Ground truth.** The task's ground truth is the independent judge's verdict, which
  exists per (product, *its original* need). The demo shows the judge verdict for each
  need's seed product as provenance; full quantitative accuracy across arms lives in the
  stage-7 Compare notebook and the `Teacher-Size-Comparison` analysis — the demo is the
  *qualitative*, interactive view.
- **Cost.** Each run issues one endpoint invoke per candidate product. Keep the candidate
  count modest (default 8) and lower concurrency if you hit throttling.
- **Region.** Defaults to your environment (`AWS_REGION` / profile); override in the
  sidebar if the endpoint lives elsewhere.
