# Blog asset drop manifest

Every chart the blog shows lives in `blog/assets/`; every raw result it renders lives in
`blog/results/`. When a run finishes, copy the files out of the run's `results/` folder and rename
them to the target names below. The blog already references these paths, so once the file is in
place the image renders — no blog edit needed for the images.

## Where each run writes its files

A run writes into `<output_s3-or-local>/results/`:

```
reliability.png            comparison.png
confusion_<model-variant>.png     (one per model, for the headline `workload` question;
                                   e.g. confusion_fine-tuned.png, confusion_released_recalibrated.png)
metrics.json               metrics.csv            confusion.json            per_question.json
```

## Charts  ->  blog/assets/

| from run `results/`                   | synthetic run rename to                | real/mix run rename to                  |
|---------------------------------------|----------------------------------------|-----------------------------------------|
| `comparison.png`                      | `synthetic_comparison.png`             | `real_comparison.png`                   |
| `reliability.png`                     | `synthetic_reliability.png`            | `real_reliability.png`                  |
| `confusion_fine-tuned.png`            | `synthetic_confusion_workload_finetuned.png` | `real_confusion_workload_finetuned.png` |
| `confusion_released_recalibrated.png` | `synthetic_confusion_workload_released.png`  | `real_confusion_workload_released.png`  |

(The `_+_isotonic` confusion PNGs are identical to their non-isotonic twin — isotonic never changes
the argmax — so skip them.)

## Raw results  ->  blog/results/  (I turn these into the blog tables)

| from run `results/` | synthetic run rename to    | real/mix run rename to |
|---------------------|----------------------------|------------------------|
| `metrics.json`      | `synthetic_metrics.json`   | `real_metrics.json`    |
| `confusion.json`    | `synthetic_confusion.json` | `real_confusion.json`  |

## Fastest path

Drop the entire run `results/` folder into `blog/assets/results_real/` (or `results_synthetic/`).
That path is git-ignored, so the 1 MB `predictions.jsonl` and friends never hit the repo. I then
copy out the curated `real_*` / `synthetic_*` PNGs and JSON, render the number tables and the
confusion read-out into the blog, and commit + push. You don't have to rename anything by hand.
