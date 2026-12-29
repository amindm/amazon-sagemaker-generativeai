# Judge validation — human labeling sheet

**Purpose (S2-R1 / root R-01):** the stage-2 selection now picks the teacher on verdict
**correctness** against a single LLM judge (Claude Sonnet 5, `VERDICT_JUDGE_SYS`). "Correct
verdict" currently *means* "the judge's verdict" — an unvalidated assumption. This sheet lets you
check the judge against your own judgment before trusting the correctness numbers (and before
deciding whether a larger/ensemble judge is worth the cost).

## Files
- `judge_validation_sheet.csv` — one row per prompt to label. **65 prompts**, chosen because they
  are the *hard* cases: prompts where the prompt-variants disagreed with each other or where a
  variant disagreed with the judge (that's where the judge's correctness is actually under test —
  not the easy prompts everything agrees on).
- `judge_validation_reasoning.jsonl` — the full teacher reasoning traces per `row_id` (too long
  for a spreadsheet cell), if you want to see *why* a variant landed where it did.

## How to label
1. Open the CSV. For each row, read `need_text` and decide the correct verdict **yourself**, from
   the record + need only — do NOT look at the machine columns first (avoid anchoring).
2. Put `good_fit`, `partial_fit`, or `poor_fit` in the `human_verdict` column. Optional `human_notes`.
3. The machine calls are in the later columns (`judge_verdict`, `s1_verdict`, `s5_verdict`,
   `s7_verdict`, `baseline_verdict`) — compare only *after* you've committed your own label.
4. Use the same rubric the pipeline uses: `good_fit` iff every MUST-HAVE stated is satisfied by a
   stated attribute (missing nice-to-have doesn't matter); `poor_fit` iff a MUST-HAVE is
   contradicted; `partial_fit` ONLY for a genuine toss-up / unconfirmable decision-critical
   must-have. Weigh only what the record states.

## Reading the result
- **Judge-vs-human agreement** (especially on decisive good/poor rows) is the headline number. If
  it's high (~90%+ on decisive cases), Sonnet 5 is a trustworthy arbiter and a bigger judge buys
  little. If it's low, the correctness-based teacher selection rests on a shaky judge → try Claude
  Opus and/or a multi-judge panel and re-score this same sheet.
- Rows where `human_verdict` disagrees with `judge_verdict` are the ones to inspect in the
  reasoning JSONL — they show whether the judge or the teacher is the one erring.

Note: these 65 are a biased (hard) sample, so agreement here is a *lower bound* on the judge's
overall agreement — the easy prompts (not included) would push it higher.
