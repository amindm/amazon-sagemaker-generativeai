"""Support code for the SeqKD appliances notebook.

Nothing in this package is part of the method. It is the plumbing the notebook would otherwise
spend a screenful on before getting to the point, split by what it does:

    stats.py     the two statistics every rate in the notebook is quoted with
    report.py    the report widgets the section 5 and section 9 reports are built from
    records.py   raw Amazon Reviews metadata -> the flat dict the prompts render, plus the
                 shingle/overlap/garbled text helpers that screen and decontaminate records
    parsing.py   pull a JSON block out of a model response

Anything that changes what the models see or how they are judged stays in the notebook on
purpose: prompts, model IDs, the rubric, the gate thresholds, the generation loop.

The notebook enables `%autoreload 2`, so edits to any module here take effect on the next cell
without a kernel restart and without re-running generation.
"""

from .parsing import parse_json_block
from .records import garbled_ratio, normalize, overlap, richness, shingle_hash
from .report import (BAD, MUTED, OK, SCORE_COLORS, WARN, apply_plot_style, banner, chips,
                     plot_ab_panels, plot_arm_eval, show_arm_samples, plot_eval_report, plot_teacher_ab,
                     plot_filter_report, plot_prefilter,
                     plot_score_dist, rate_bar, style_accuracy, style_deltas,
                     style_scorecard, plot_quality_axes, plot_failure_modes, plot_confusion_grid, plot_training_cost, plot_quality_single, style_compare_table, save_fig)
from .stats import sign_test, wilson

# Called here rather than as an import side effect inside report.py, so that importing the
# package is what changes your figures and it is visible where that happens.
apply_plot_style()

__all__ = [
    "BAD", "MUTED", "OK", "SCORE_COLORS", "WARN",
    "apply_plot_style", "banner", "chips", "plot_ab_panels", "plot_arm_eval", "show_arm_samples", "plot_eval_report", "plot_teacher_ab",
    "plot_filter_report", "plot_prefilter", "plot_score_dist", "rate_bar",
    "style_accuracy", "style_deltas", "style_scorecard",
    "plot_quality_axes", "plot_failure_modes", "plot_confusion_grid", "plot_training_cost", "plot_quality_single", "style_compare_table", "save_fig",
    "garbled_ratio", "normalize", "overlap", "richness", "shingle_hash",
    "parse_json_block",
    "sign_test", "wilson",
]
