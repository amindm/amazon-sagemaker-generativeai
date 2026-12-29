"""Report widgets shared by the section 5 filter report and the section 9 judge report.

What these draw matters in the notebook; how they draw it does not, which is why they live here.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from IPython.display import display, HTML
from .stats import wilson

OK, WARN, BAD, MUTED = "#2e7d32", "#ef6c00", "#c62828", "#616161"
SCORE_COLORS = plt.cm.RdYlGn(np.linspace(0.12, 0.88, 5))   # 1 = red ... 5 = green


def apply_plot_style():
    """One look for every figure in the notebook. Called from the package __init__."""
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False})


def banner(text, colour, sub=""):
    """The one sentence a reader should leave the section with."""
    display(HTML(
        f"<div style='border-left:6px solid {colour};background:{colour}14;"
        f"padding:12px 16px;margin:6px 0;font-family:system-ui,sans-serif'>"
        f"<div style='font-size:17px;font-weight:600;color:{colour}'>{text}</div>"
        f"<div style='font-size:13px;color:#444;margin-top:4px'>{sub}</div></div>"))


def chips(series, n=8, colour=BAD):
    """Top-n value counts as inline pills - a frequency list is easier to scan this way than
    as a column of numbers. Takes either a flat sequence of labels or a column of per-row lists
    and flattens it here rather than at each call site: a row whose generation or judging failed
    never got a claim list, so the column holds NaN for it, and NaN is not iterable."""
    flat = []
    for v in series:
        if isinstance(v, str):
            flat.append(v)
        elif isinstance(v, (list, tuple, set, pd.Series, np.ndarray)):
            flat.extend(v)
        # anything else - NaN from a row that never produced claims - contributes nothing
    top = pd.Series(flat, dtype=object).value_counts().head(n)
    if top.empty:
        return "<span style='color:#999;font-size:12px'>none flagged</span>"
    return " ".join(
        f"<span style='display:inline-block;background:{colour}18;color:{colour};"
        f"border:1px solid {colour}55;border-radius:11px;padding:1px 9px;margin:2px;"
        f"font-size:12px'>{str(k)[:46]} <b>x{v}</b></span>" for k, v in top.items())


def rate_bar(ax, labels, values, colors, title, xlabel="share", errs=None, fmt="{:.0%}"):
    """Horizontal rate bars with optional 95% intervals. Used for keep rate, rejection
    reasons, verdict accuracy and failure rates."""
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, height=0.6)
    if errs is not None:
        ax.errorbar(values, y, xerr=errs, fmt="none", ecolor="#222", capsize=4, lw=1.2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    # The value text sits clear of the upper interval bound, not under it -- a label struck
    # through by its own error bar is the fastest way to make an honest chart look sloppy.
    upper = np.asarray(errs[1], dtype=float) if errs is not None else np.zeros(len(values))
    tops = np.asarray(values, dtype=float) + upper
    reach = float(np.nanmax(tops)) if np.any(np.isfinite(tops)) else 1.0
    ax.set_xlim(0, max(1.0, reach * 1.15))
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")
    for i, v in enumerate(values):
        if not np.isnan(v):
            ax.text(v + upper[i], i, "  " + fmt.format(v), va="center", fontsize=8)
    return ax


def plot_score_dist(ax, counts, title, gate=None, xlabel="share of examples"):
    """Stacked 1-5 distribution, one row per column of `counts` (a DataFrame indexed 1..5).
    A mean of 3.0 can be everyone-scored-3 or a half-and-half split of 1s and 5s; only the
    distribution tells them apart. `gate` marks the pass/fail boundary per row."""
    cols = list(counts.columns)
    y = np.arange(len(cols))
    frac = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0)
    left = np.zeros(len(cols))
    for score in range(1, 6):
        w = frac.loc[score].values if score in frac.index else np.zeros(len(cols))
        ax.barh(y, w, left=left, color=SCORE_COLORS[score-1], height=0.6, label=str(score))
        left += w
    if gate:
        for i, c in enumerate(cols):
            floor = gate.get(c)
            if floor:
                cut = frac.loc[[s for s in range(1, 6) if s < floor], c].sum()
                ax.plot([cut, cut], [i-0.34, i+0.34], color="#111", lw=2.2, zorder=5)
    ax.set_yticks(y, cols)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")
    return ax


def plot_eval_report(summary, jr, valid, deltas, arm_order, arm_color, tenets,
                     maj_base, maj_class, save_prefix=None, hist_by_arm=None, confusion_by_arm=None):
    """The section 9 eval figures: a 2x3 panel (tenets, failure modes, reasoning-quality
    distribution, verdict accuracy vs. the majority baseline, the capacity-wall scatter, tenet-mean
    deltas) and a row of per-arm verdict confusion matrices. Pure drawing over tables the notebook
    has already computed -- the interpretation of each panel is in the section 9 markdown, so only
    the matplotlib mechanics live here."""
    short = {a: a.replace("student ", "").replace("Qwen3-235B", "").replace(" 1.7B (untuned)", "")
                .strip() for a in arm_order}
    labels = [short[a] for a in arm_order]
    colors = [arm_color.get(a, "#777") for a in arm_order]
    y = np.arange(len(arm_order))

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7))

    # 1. spec tenets side by side -- the panel the claim rests on
    a = ax[0, 0]
    w = 0.2
    for j, t in enumerate(tenets + ["reasoning_q"]):
        a.bar(np.arange(len(arm_order)) + (j - 1.5) * w, summary.loc[arm_order, t].values,
              width=w, label=t, color=["#7fb2dd", "#f0b27a", "#c39bd3", "#8fbf95"][j],
              edgecolor="white")
    a.set_xticks(np.arange(len(arm_order)), labels, rotation=20, ha="right")
    a.set_ylim(1, 5); a.set_ylabel("judge score (1-5)")
    a.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center")
    a.set_title("1. Spec tenets  (the claim)", loc="left", fontweight="bold")

    # 2. failure modes: lower is better on all three, none gameable by guessing a class
    a = ax[0, 1]
    a.barh(y - 0.25, summary.loc[arm_order, "hallucination_rate"].values, height=0.23,
           color="#c0504d", label="invented a specific")
    a.barh(y, summary.loc[arm_order, "bluff_rate"].values, height=0.23,
           color="#b06a00", label="bluffed from category")
    a.barh(y + 0.25, summary.loc[arm_order, "unparseable"].values, height=0.23,
           color="#e2a3a1", label="no parseable verdict")
    a.set_yticks(y, labels); a.invert_yaxis(); a.set_xlim(0, 1)
    a.set_xlabel("share of answers"); a.legend(fontsize=7, frameon=False, loc="lower right")
    a.set_title("2. Failure modes (lower better)", loc="left", fontweight="bold")

    # 3. reasoning-quality distribution -- a mean of 3 can hide a bimodal split
    hist_by_arm = hist_by_arm or {}
    def _rq_counts(arm):
        vc = valid[valid["arm"] == arm]["reasoning_quality"].value_counts().reindex(range(1, 6), fill_value=0)
        if vc.sum() == 0 and arm in hist_by_arm:            # reference arm: no per-row rows -> use rollup hist
            h = hist_by_arm[arm]
            return pd.Series({s: h.get(s, h.get(str(s), 0)) for s in range(1, 6)})
        return vc
    rq = pd.DataFrame({short[arm]: _rq_counts(arm) for arm in arm_order})
    plot_score_dist(ax[0, 2], rq, "3. Reasoning quality\nred 1 \u2192 green 5",
                    xlabel="share of answers")

    # 4. verdict accuracy -- secondary, readable only against the dashed baseline
    a = ax[1, 0]
    acc = summary.loc[arm_order, "verdict_acc"].values
    err = np.array([acc - summary.loc[arm_order, "ci_lo"].values,
                    summary.loc[arm_order, "ci_hi"].values - acc])
    rate_bar(a, labels, acc, colors, "4. Verdict accuracy (95% CI)",
             xlabel="verdict accuracy", errs=err, fmt="{:.2f}")
    if not np.isnan(maj_base):
        a.axvline(maj_base, color="#c62828", ls="--", lw=1.4, zorder=4)
        a.set_xlabel(f'verdict accuracy   (dashed: always "{maj_class}" = {maj_base:.0%})')
        a.set_xlim(0, max(1.0, float(np.nanmax(acc)) * 1.15, maj_base * 1.1))

    # 5. THE capacity-wall diagnostic: length climbing with flat accuracy = format, not reasoning
    a = ax[1, 1]
    for k, arm in enumerate(arm_order):
        a.scatter(summary.loc[arm, "mean_chars"], summary.loc[arm, "verdict_acc"], s=140,
                  color=arm_color.get(arm, "#777"), edgecolor="white", zorder=3, linewidth=1.5)
        a.annotate(short[arm], (summary.loc[arm, "mean_chars"], summary.loc[arm, "verdict_acc"]),
                   textcoords="offset points", xytext=(0, 12 if k % 2 == 0 else -17),
                   ha="center", fontsize=7.5)
    if not np.isnan(maj_base):
        a.axhline(maj_base, color="#c62828", ls="--", lw=1.2, zorder=2)
        a.text(0.01, maj_base, "majority baseline", transform=a.get_yaxis_transform(),
               color="#c62828", fontsize=6.5, va="bottom")
    a.set_xlabel("mean answer length (chars)"); a.set_ylabel("verdict accuracy")
    a.set_title("5. Capacity wall check", loc="left", fontweight="bold")
    a.margins(0.22)

    # 6. gap to the teacher ceiling — a single headline number (the panel is a scorecard, not a
    # one-bar chart: with a 2-arm report there is exactly one delta, so show it as a metric).
    a = ax[1, 2]
    a.axis("off")
    if not deltas.empty and "tenet_mean" in deltas:
        _dv = deltas["tenet_mean"].astype(float).fillna(0).values
        _gap = float(_dv[0]) if len(_dv) else float("nan")   # student - teacher (negative = below)
        # colour: green if the student is at/above the ceiling, red if below.
        _col = "#2e7d32" if _gap >= 0 else "#c62828"
        _sign = "+" if _gap >= 0 else ""
        a.text(0.5, 0.62, f"{_sign}{_gap:.2f}", ha="center", va="center",
               fontsize=34, fontweight="bold", color=_col, transform=a.transAxes)
        a.text(0.5, 0.34, "tenet-mean gap to\nthe teacher ceiling", ha="center", va="center",
               fontsize=10, color="#333", transform=a.transAxes)
        a.text(0.5, 0.12, "(0 = matches teacher; negative = below)", ha="center", va="center",
               fontsize=7.5, color="#777", transform=a.transAxes)
    a.set_title("6. Gap to teacher", loc="left", fontweight="bold")
    plt.tight_layout()
    if save_prefix: save_fig(fig, f"{save_prefix}-eval_report")
    plt.show()

    # confusion matrices, one small heatmap per arm
    classes = ["good_fit", "partial_fit", "poor_fit"]
    fig, axs = plt.subplots(1, len(arm_order), figsize=(3.1 * len(arm_order), 3.0))
    axs = np.atleast_1d(axs)
    confusion_by_arm = confusion_by_arm or {}
    for a, arm in zip(axs, arm_order):
        g = jr[jr["arm"] == arm]
        if len(g):
            m = pd.crosstab(g["ref_verdict"], g["pred_verdict"].fillna("<none>"))
            m = m.reindex(index=classes, columns=classes + ["<none>"], fill_value=0)
        elif arm in confusion_by_arm:
            # reference arm (not re-scored here): build from the persisted {ref:{pred:count}} matrix.
            _c = confusion_by_arm[arm]
            m = pd.DataFrame({pc: {rc: _c.get(rc, {}).get(pc, 0) for rc in classes}
                              for pc in classes + ["<none>"]}).reindex(index=classes)
        else:
            m = pd.DataFrame(0, index=classes, columns=classes + ["<none>"])
        a.imshow(m.values, cmap="Blues", vmin=0)
        a.set_xticks(range(m.shape[1]), [c.replace("_fit", "") for c in m.columns],
                     rotation=45, ha="right", fontsize=7)
        a.set_yticks(range(3), [c.replace("_fit", "") for c in classes], fontsize=7)
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                v = m.values[r, c]
                a.text(c, r, v, ha="center", va="center", fontsize=8,
                       color="white" if v > m.values.max() * 0.6 else "#222")
        a.set_title(short[arm], fontsize=9, fontweight="bold")
        a.grid(False)
    axs[0].set_ylabel("reference", fontsize=8)
    fig.suptitle("7. Verdict confusion  (rows = reference, cols = predicted)", x=0.02, ha="left",
                 fontweight="bold", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    if save_prefix: save_fig(fig, f"{save_prefix}-confusion")
    plt.show()
    return short


def plot_ab_panels(fail, paired, keep_rates, models, mcolor, shared, ab,
                   gate, no_trace_label, best, rest, pfmt):
    """The section-4b A/B figure: (1) what the gate rejects per model, (2) paired wins per measure
    with p-values, (3) yield under the gate with a 95% interval and mean trace length. Pure drawing
    over tables the cell has already computed; the shared-vs-diverge decision and the banners stay
    in the notebook."""
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 3.9))
    yy = np.arange(len(fail))
    h = 0.8 / max(len(models), 1)
    for j, m in enumerate(models):
        ax[0].barh(yy + j * h - 0.4 + h / 2, fail[m].values, height=h, color=mcolor[m], label=m,
                   edgecolor="white")
    ax[0].set_yticks(yy, [i if i == no_trace_label else f"{i}  (<{gate[i]})" for i in fail.index],
                     fontsize=8)
    ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].set_xlabel("share of traces rejected")
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    ax[0].set_title("1. What the gate rejects\n" +
                    ("bars of similar height = not a teacher problem" if shared else
                     "the models diverge here"), loc="left", fontweight="bold", fontsize=9.5)

    if paired is not None:
        pr = paired.iloc[::-1]
        py = np.arange(len(pr))
        ax[1].barh(py, -pr["worse"].values, height=0.6, color=mcolor[rest])
        ax[1].barh(py, pr["better"].values, height=0.6, color=mcolor[best])
        lim = max(1.0, float(max(pr["worse"].max(), pr["better"].max())))
        ax[1].set_xlim(-lim * 1.15, lim * 1.75)
        ax[1].set_yticks(py, pr.index, fontsize=8)
        ax[1].axvline(0, color="#333", lw=1)
        for i, pval in enumerate(pr["p"]):
            ax[1].text(lim * 1.72, i, pfmt(pval).replace("&lt;", "<"), ha="right", va="center",
                       fontsize=7, color=OK if pval < 0.05 else "#888",
                       fontweight="bold" if pval < 0.05 else "normal")
        ax[1].set_xlabel(f"\u2190 {rest} better      {best} better \u2192   (paired, ties not drawn)",
                         fontsize=7.5)
        ax[1].set_title("2. Same question, both teachers\npaired wins per measure", loc="left",
                        fontweight="bold", fontsize=9.5)

    kr = [keep_rates[m][0] for m in models]
    klabels = [f"{m}\n{ab[ab['model'] == m]['chars'].mean():.0f} chars/trace" for m in models]
    rate_bar(ax[2], klabels, kr, [mcolor[m] for m in models],
             "3. What it costs\nyield under the gate, 95% CI", xlabel="keep rate",
             errs=np.array([[keep_rates[m][0] - keep_rates[m][1] for m in models],
                            [keep_rates[m][2] - keep_rates[m][0] for m in models]]))
    # get_title() reads the centre title; rate_bar wrote a left one, so the default would blank it.
    ax[2].set_title(ax[2].get_title(loc="left"), loc="left", fontweight="bold", fontsize=9.5)
    ax[2].tick_params(axis="y", labelsize=8)
    plt.tight_layout(); plt.show()


def plot_prefilter(nl, nls, need_floor, need_tries, n_prod, n_att):
    """Section-5 stage-1 figure: generations needed per product, difficulty of every attempt with
    the floor marked, and why the rejected needs were too easy. Pure drawing over the need_log."""
    fig0, ax0 = plt.subplots(1, 3, figsize=(11.5, 2.9))
    tries = nl.groupby("asin").size().value_counts().reindex(range(1, need_tries + 1), fill_value=0)
    rate_bar(ax0[0], [f"{i} try" if i == 1 else f"{i} tries" for i in tries.index],
             (tries / max(n_prod, 1)).values, [OK, WARN, BAD][:len(tries)],
             "1. Generations needed per product", xlabel="share of products")
    dd = nls["difficulty"].value_counts().reindex(range(1, 6), fill_value=0)
    plot_score_dist(ax0[1], pd.DataFrame({"difficulty": dd}),
                    "2. Difficulty of every attempt", gate={"difficulty": need_floor},
                    xlabel="share of attempts")
    why = nl.loc[~nl["accepted"], "reason"].value_counts()   # includes outcome_leaked
    if why.empty:
        ax0[2].text(0.5, .5, "nothing rejected", ha="center", va="center", color="#999")
        ax0[2].set_xticks([]); ax0[2].set_yticks([])
        ax0[2].set_title("3. Why needs were too easy", loc="left", fontweight="bold")
    else:
        rate_bar(ax0[2], list(why.index), (why / n_att).values,
                 [{"constraints_independent": BAD, "single_attribute_lookup": WARN,
                   "answer_obvious_from_title": "#d81b60",
                   "outcome_leaked": "#455a64"}.get(r, MUTED) for r in why.index],
                 "3. Why needs were too easy", xlabel="share of attempts")
    plt.tight_layout(); plt.show()


def plot_filter_report(keep_rate, lo, hi, reasons, n_gen, fl, axes, gate, bal, skew):
    """Section-5 stage-2 figure: survival with its interval, which gate rejected (overlapping),
    the 1-5 score distributions with the floor marked, and verdict balance before/after. Pure
    drawing; bal/skew are computed in the notebook because the banner and tables reuse them."""
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.4))
    rate_bar(ax[0, 0], ["kept", "rejected"], [keep_rate, 1 - keep_rate], [OK, BAD],
             "1. Survival after judging",
             errs=np.array([[keep_rate - lo, 0], [hi - keep_rate, 0]]))

    rcolor = {"grounding": BAD, "calibration": "#d81b60", "coverage": "#0288d1",
              "consistency": "#8e44ad", "difficulty": WARN, "keep=False": "#455a64",
              "judge_unparseable": MUTED, "judge_error": MUTED}
    if reasons.empty:
        ax[0, 1].text(0.5, 0.5, "nothing rejected", ha="center", va="center", color="#999")
        ax[0, 1].set_title("2. Rejection reasons", loc="left", fontweight="bold")
        ax[0, 1].set_xticks([]); ax[0, 1].set_yticks([])
    else:
        rate_bar(ax[0, 1], list(reasons.index), (reasons / n_gen).values,
                 [rcolor.get(r.split("<")[0], MUTED) for r in reasons.index],
                 "2. Rejection reasons (overlapping)", xlabel="share of generated")

    dist = pd.DataFrame({c: fl[c].value_counts().reindex(range(1, 6), fill_value=0) for c in axes})
    plot_score_dist(ax[1, 0], dist, "3. Judge scores (tick = gate floor)", gate=gate)
    ax[1, 0].legend(title="score", fontsize=7, title_fontsize=7, frameon=False, ncol=5,
                    loc="upper center", bbox_to_anchor=(0.5, -0.28))

    a = ax[1, 1]
    yb = np.arange(len(bal))
    a.barh(yb - 0.19, bal["share_before"], height=0.36, color="#b0bec5", label="generated")
    a.barh(yb + 0.19, bal["share_after"], height=0.36, color="#2f6fb5", label="kept")
    a.set_yticks(yb, list(bal.index)); a.invert_yaxis(); a.set_xlim(0, 1)
    a.set_xlabel("share of set"); a.legend(fontsize=7, frameon=False, loc="lower right")
    a.set_title(f"4. Verdict balance (max shift {skew:.0%})", loc="left", fontweight="bold",
                color=BAD if skew > 0.10 else "#222")
    plt.tight_layout(); plt.show()


_CAPTION_STYLE = [{"selector": "caption",
                   "props": [("caption-side", "bottom"), ("font-size", "12px"),
                             ("color", "#666"), ("padding-top", "6px")]}]


def _short_teacher(tid):
    """A compact, readable label for a Bedrock model id, e.g.
    'qwen.qwen3-235b-a22b-2507-v1:0' -> 'qwen3-235b'. Falls back to the raw id."""
    body = tid.split(".", 1)[-1]              # drop provider prefix
    body = body.split(":")[0]                 # drop version suffix
    if body.startswith("gpt-oss-"):           # multi-token family name: 'gpt-oss-120b-1' -> 'gpt-oss-120b'
        return "gpt-oss-" + body.split("-")[2]
    parts = body.split("-")
    # keep the family token + the first size-looking token (…b / a…b)
    fam = parts[0] if parts else body
    size = next((p for p in parts[1:] if p and (p[-1] == "b" or p[0].isdigit())), "")
    return f"{fam}-{size}" if size else fam


def _teacher_size_b(tid):
    """Best-effort TOTAL parameter size in billions parsed from a model id, e.g.
    'qwen.qwen3-235b-a22b-2507-v1:0' -> 235.0, 'qwen.qwen3-32b-v1:0' -> 32.0.
    Returns None if no size token is found (so callers must not assume a size claim is possible)."""
    import re as _re
    body = tid.split(".", 1)[-1].split(":")[0]
    # match the FIRST standalone '<number>b' token (total params), not the 'a22b' active-params token
    for tok in body.split("-"):
        m = _re.fullmatch(r"(\d+(?:\.\d+)?)b", tok.lower())
        if m:
            return float(m.group(1))
    return None


def _paired_axis_stats(candidates, axes, ta, tb, sign_test):
    """For each judge axis, tally paired wins/losses between two teachers on the SAME prompt
    (ties dropped) and, if a sign_test is supplied, its exact two-sided p-value. Returns a dict
    axis -> {wins, losses, n, delta, p} where wins are ta's, delta = (wins-losses)/n signed for ta."""
    by_prompt = {}
    for c in candidates:
        msgs = c.get("prompt_messages") or []
        if not msgs:
            continue
        key = msgs[0].get("content")
        by_prompt.setdefault(key, {})[c["teacher_id"]] = c.get("judge") or {}
    out = {}
    for ax_ in axes:
        wins = losses = 0
        for pair in by_prompt.values():
            if ta in pair and tb in pair:
                sa, sb = pair[ta].get(ax_), pair[tb].get(ax_)
                if sa is None or sb is None or sa == sb:
                    continue
                wins += sa > sb
                losses += sa < sb
        n = wins + losses
        p = sign_test(wins, losses) if (sign_test and n) else None
        out[ax_] = {"wins": wins, "losses": losses, "n": n,
                    "delta": (wins - losses) / n if n else 0.0, "p": p}
    return out


def _axis_score_counts(candidates, axes, tid):
    """DataFrame indexed 1..5, one column per axis, of how many of `tid`'s traces got each
    judge score on each axis. Feeds plot_score_dist so the reader sees the whole distribution,
    not just a mean (a 3.1 mean can be 'everyone 3' or 'half 2s, half 4s' — very different)."""
    counts = {ax_: {s: 0 for s in range(1, 6)} for ax_ in axes}
    for c in candidates:
        if c["teacher_id"] != tid:
            continue
        judge = c.get("judge") or {}
        for ax_ in axes:
            s = judge.get(ax_)
            if s in counts[ax_]:
                counts[ax_][s] += 1
    return pd.DataFrame({ax_: pd.Series(counts[ax_]) for ax_ in axes}).reindex(range(1, 6))


def _fmt_p(p):
    """Compact p-value for a chart label: '<1e-99', '3.5e-24', '0.021', 'n/a'."""
    if p is None:
        return "n/a"
    if p == 0 or p < 1e-99:
        return "<1e-99"
    if p < 1e-3:
        return f"{p:.0e}".replace("e-0", "e-")
    return f"{p:.3f}"


def plot_teacher_ab(assessment, vdist, candidates, axes, winner_id, *,
                    sign_test=None, alpha=0.05, correctness=None):
    """Teacher-selection visual: *why* one candidate teacher was chosen over the others.

    Works for any number of auditioned teachers (stage-2a Step 1b multi-select). The paired
    head-to-head (banner + panel 2) compares the winner with the RUNNER-UP; with a single
    auditioned teacher it is omitted.

    Emits a one-line headline banner (the conclusion + the deciding evidence) and a 2x2 figure:

      1. Per-axis score DISTRIBUTIONS (stacked 1-5) for each teacher, side by side. Means hide
         shape; the distribution shows *why* one teacher leads (mass moved from 2s to 4s).
      2. Paired significance: (wins - losses)/n per axis on prompts the two decide differently,
         with the exact sign-test p-value printed per bar. This is the honest head-to-head — it
         controls for prompt difficulty by comparing the two teachers on the SAME prompt.
      3. Verdict-collapse check: verdict shares per teacher against the 0.85 line. Kept honest —
         a teacher can win on reasoning yet skew its verdict mix; that tension is annotated, not
         hidden, because a collapsed target set teaches the student the prior, not the reasoning.
      4. Selection summary: overall score, sample size, max-class share, and the decision.

    assessment : {teacher_id: {axis: mean, ..., 'overall': mean, 'n': int}}
    vdist      : {teacher_id: Counter({good_fit/partial_fit/poor_fit: n})}
    candidates : list of per-(prompt,teacher) dicts with 'teacher_id','judge'(axis->score),
                 'verdict','prompt_messages' — the source for the paired test and distributions.
    axes       : ordered list of judge axes.
    winner_id  : the chosen teacher (highlighted).
    sign_test  : stats.sign_test(wins, losses) -> p; enables the paired significance panel.
    alpha      : significance threshold for the banner headline and the ★ markers.
    correctness: optional {teacher_id: {'accuracy','decisiveness','commit_precision',...}} from
                 `teacher.score_correctness`. When supplied, verdict CORRECTNESS is shown as the
                 PRIMARY selection criterion (S2-09): the headline leads with the winner's verdict
                 accuracy + commit precision, and panel 4 lists per-teacher correctness above the
                 reasoning-quality tiebreaker. The Decision block is derived from these numbers
                 (and from the actual candidate sizes), never hardcoded.
    """
    tids = list(assessment.keys())
    short = {t: _short_teacher(t) for t in tids}
    winner = short.get(winner_id, winner_id)
    classes = ["good_fit", "partial_fit", "poor_fit"]

    def _maxclass(t):
        tot = sum(vdist.get(t, {}).values()) or 1
        return (max(vdist.get(t, {}).values()) / tot) if vdist.get(t) else 0.0

    # -- paired stats drive both the banner and panel 2 --
    # Head-to-head is always winner vs RUNNER-UP (the best of the rest by the same criterion that
    # picked the winner: verdict accuracy, then reasoning-quality overall), so it works for any
    # audition of >=2 teachers. With one auditioned teacher there is nothing to pair.
    paired = None
    loser_id = None
    if len(tids) >= 2 and sign_test is not None:
        others = [t for t in tids if t != winner_id] or tids[1:]
        def _rank_key(t):
            acc = ((correctness or {}).get(t) or {}).get("accuracy")
            return (acc if acc is not None else -1.0, assessment[t].get("overall") or 0)
        loser_id = max(others, key=_rank_key)
        paired = _paired_axis_stats(candidates, axes, winner_id, loser_id, sign_test)

    # -- headline banner: the conclusion in one sentence, backed by the deciding numbers --
    if paired:
        won = [ax_ for ax_ in axes if paired[ax_]["delta"] > 0]
        sig = [ax_ for ax_ in axes if (paired[ax_]["p"] is not None and paired[ax_]["p"] < alpha
                                       and paired[ax_]["delta"] > 0)]
        worst_p = max((paired[ax_]["p"] for ax_ in sig), default=None)
        collapsed = _maxclass(winner_id) > 0.85
        colour = OK if (len(sig) == len(axes) and not collapsed) else WARN
        lead = (f"Chosen: {winner} — leads on all {len(axes)} reasoning axes"
                if len(won) == len(axes) else
                f"Chosen: {winner} — leads on {len(won)}/{len(axes)} reasoning axes")
        sig_txt = (f"every margin significant (paired sign test, p < {_fmt_p(worst_p)})"
                   if len(sig) == len(axes) else
                   f"{len(sig)}/{len(axes)} margins significant at p<{alpha:g} (paired sign test)")
        overall = {t: assessment[t].get("overall") for t in tids}
        sub = (f"overall {overall.get(winner_id):.2f} vs "
               f"{overall.get(loser_id):.2f}; {sig_txt}. "
               + (f"{winner} does not collapse onto one verdict class (&lt;0.85)."
                  if not collapsed else
                  f"note: {winner}'s verdicts skew toward its top class "
                  f"({_maxclass(winner_id):.0%}) but stay under the 0.85 collapse line."))
        # Facts-only headline: report the winner id (as passed in) + the measured accuracy gap and
        # whether the CIs overlap. No "best/leads/justifies" — the reader judges significance/cost.
        if correctness and (correctness.get(winner_id) or {}).get("accuracy") is not None:
            wc = correctness[winner_id]; oc = correctness.get(loser_id) or {}
            acc_w, acc_o = wc.get("accuracy"), oc.get("accuracy")
            nw, no = wc.get("n") or 0, oc.get("n") or 0
            lo_w, hi_w = wilson(round(acc_w * nw), nw) if nw else (0, 0)
            corr_lead = f"{winner}: verdict accuracy {acc_w:.0%} (95% CI {lo_w:.0%}\u2013{hi_w:.0%}, n={nw})"
            if acc_o is not None and no:
                lo_o, hi_o = wilson(round(acc_o * no), no)
                overlap = not (lo_w > hi_o or lo_o > hi_w)
                cp = wc.get("commit_precision")
                corr_sub = (f"vs {short[loser_id]} {acc_o:.0%} (CI {lo_o:.0%}\u2013{hi_o:.0%}); "
                            f"gap {acc_w-acc_o:+.0%}, CIs "
                            + ("OVERLAP \u2014 not significant. " if overlap
                               else "do not overlap. ")
                            + (f"commit precision {cp:.0%}." if cp is not None else ""))
            else:
                corr_sub = ""
            banner(corr_lead, colour, corr_sub)
        else:
            banner(lead + " on the same prompts", colour, sub)

    # Layout: a top full-width VERDICT-CORRECTNESS panel (the primary criterion, S2-09) over the
    # existing 2x2 (reasoning distribution / paired margin / verdict balance / decision summary).
    # When no correctness is supplied, the top row collapses to zero height (legacy 2x2 look).
    fig = plt.figure(figsize=(13.5, 12.2 if correctness else 9.5))
    outer = fig.add_gridspec(2, 1, height_ratios=([0.9, 3.0] if correctness else [0.0001, 3.0]),
                             hspace=0.34)
    top = fig.add_subplot(outer[0])
    grid = outer[1].subgridspec(2, 2, hspace=0.42, wspace=0.22)
    ax = np.empty((2, 2), dtype=object)
    for r in range(2):
        for c in range(2):
            ax[r, c] = fig.add_subplot(grid[r, c])

    # --- TOP panel: verdict CORRECTNESS per teacher (accuracy / decisiveness / commit precision) ---
    # This is the criterion that actually selects the teacher, so it leads the figure. Grouped bars
    # per teacher; the winner's bars are highlighted and its group labeled ★.
    if correctness:
        metrics = [("accuracy", "verdict\naccuracy"), ("decisiveness", "decisiveness"),
                   ("commit_precision", "commit\nprecision")]
        ranked_c = sorted([t for t in tids],
                          key=lambda t: (correctness.get(t) or {}).get("accuracy") or -1, reverse=True)
        xm = np.arange(len(metrics))
        wbar = 0.8 / max(1, len(ranked_c))
        for i, t in enumerate(ranked_c):
            c = correctness.get(t) or {}
            vals = [c.get(k) if c.get(k) is not None else 0.0 for k, _ in metrics]
            is_win = (t == winner_id)
            bars = top.bar(xm + i * wbar, vals, wbar, color=(OK if is_win else MUTED),
                           edgecolor="white", linewidth=0.6,
                           label=short[t] + (" \u2605" if is_win else ""))
            for rect, v in zip(bars, vals):
                top.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.0%}",
                         ha="center", va="bottom", fontsize=8,
                         fontweight="bold" if is_win else "normal")
        top.set_xticks(xm + wbar * (len(ranked_c) - 1) / 2, [lbl for _, lbl in metrics], fontsize=9)
        top.set_ylim(0, 1.08); top.set_ylabel("share", fontsize=8.5)
        top.set_title("Verdict correctness vs the independent judge  \u2014  PRIMARY selection criterion "
                      "(decisive AND correct)", loc="left", fontweight="bold", fontsize=11)
        top.legend(fontsize=9, framealpha=0.9, loc="upper right", ncol=len(ranked_c))
        top.grid(axis="y", alpha=0.3)
        # n annotation
        n_any = next((( correctness.get(t) or {}).get("n") for t in ranked_c
                      if (correctness.get(t) or {}).get("n")), None)
        if n_any:
            top.text(1.0, -0.16, f"n={n_any} prompts", transform=top.transAxes,
                     ha="right", va="top", fontsize=7.5, color=MUTED)
    else:
        top.axis("off")

    # --- panel 1: per-axis score DISTRIBUTIONS, one stacked 1-5 bar chart per teacher ---
    # Shows HOW GOOD each teacher's reasoning is (absolute score shape per axis) — complements
    # panel 2, which shows WHO WINS head-to-head and whether the gap is significant.
    a_host = ax[0, 0]
    a_host.axis("off")
    # Reserve a title band at the top of the host cell; the two distribution subplots sit below
    # it (top=0.86) so the host title never collides with the per-teacher subplot titles.
    a_host.text(0.0, 1.02, "1. Reasoning quality \u2014 how good (score shape, red 1 \u2192 green 5)",
                transform=a_host.transAxes, fontweight="bold", fontsize=10, va="bottom")
    gs = a_host.get_subplotspec().subgridspec(2, max(1, len(tids)),
                                              height_ratios=[0.12, 0.88], wspace=0.55, hspace=0.05)
    ranked = sorted(tids, key=lambda t: assessment[t].get("overall") or 0, reverse=True)
    for j, t in enumerate(ranked):
        sub_ax = fig.add_subplot(gs[1, j])
        counts = _axis_score_counts(candidates, axes, t)
        star = "  \u2605" if t == winner_id else ""
        plot_score_dist(sub_ax, counts, "",
                        xlabel="share of traces" if j == 0 else "")
        sub_ax.set_title(f"{short[t]}{star}   overall {assessment[t].get('overall', float('nan')):.2f}",
                         loc="center", fontsize=8.5, fontweight="bold", pad=4)
        sub_ax.tick_params(axis="y", labelsize=7.5)
        if j == 0:
            sub_ax.legend(title="judge score", fontsize=6.5, title_fontsize=6.5, frameon=False,
                          ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    # --- panel 2: paired significance per axis (the honest head-to-head) ---
    a = ax[0, 1]
    if paired:
        y = np.arange(len(axes))
        deltas = [paired[ax_]["delta"] for ax_ in axes]
        colours = [OK if d > 0 else BAD for d in deltas]
        a.barh(y, deltas, color=colours, edgecolor="white", height=0.62)
        a.axvline(0, color="#333", lw=1)
        lim = max(0.05, max(abs(d) for d in deltas) * 1.35)
        a.set_xlim(-lim, lim)
        a.set_yticks(y, axes, fontsize=8.5)
        a.invert_yaxis()
        a.set_xlabel(f"\u2190 {short[loser_id]} better      "
                     f"{winner} better \u2192\n(paired win\u2212loss margin, ties dropped)",
                     fontsize=8)
        a.set_title("2. Reasoning quality \u2014 who wins (paired, same prompt + significance)"
                    + (f"\n   \u2605 vs runner-up {short[loser_id]} (of {len(tids)} auditioned)"
                       if len(tids) > 2 else ""),
                    loc="left", fontweight="bold")
        for i, ax_ in enumerate(axes):
            d, p, n = paired[ax_]["delta"], paired[ax_]["p"], paired[ax_]["n"]
            sig = p is not None and p < alpha
            star = "\u2605 " if sig else ""
            side = 1 if d >= 0 else -1
            a.text(d + side * lim * 0.03, i, f"{star}p={_fmt_p(p)}  (n={n})",
                   va="center", ha="left" if d >= 0 else "right",
                   fontsize=7.5, color=OK if sig else MUTED,
                   fontweight="bold" if sig else "normal")
    else:
        a.axis("off")
        a.text(0.5, 0.5, "paired panel needs at least 2 auditioned\nteachers and a sign_test",
               ha="center", va="center", color=MUTED)
        a.set_title("2. Paired significance", loc="left", fontweight="bold")

    # --- panel 3: verdict-collapse check (kept honest) ---
    a = ax[1, 0]
    xc = np.arange(len(classes))
    w = 0.8 / max(1, len(tids))
    for i, t in enumerate(ranked):
        tot = sum(vdist.get(t, {}).values()) or 1
        shares = [vdist.get(t, {}).get(c, 0) / tot for c in classes]
        colour = OK if t == winner_id else MUTED
        bars = a.bar(xc + i * w, shares, w, label=short[t], color=colour,
                     edgecolor="white", linewidth=0.5)
        for rect, s in zip(bars, shares):
            a.text(rect.get_x() + rect.get_width() / 2, s + 0.01, f"{s:.0%}",
                   ha="center", va="bottom", fontsize=7)
    a.axhline(0.85, ls="--", color=BAD, lw=1.2)
    a.text(len(classes) - 0.5, 0.865, "collapse line (0.85)", color=BAD, fontsize=7, ha="right")
    a.set_xticks(xc + w * (len(tids) - 1) / 2, [c.replace("_", "\n") for c in classes], fontsize=8)
    a.set_ylim(0, 1.0); a.set_ylabel("share of verdicts")
    winner_mc = _maxclass(winner_id)
    honest = ("" if winner_mc <= 0.85 else "  \u26a0 skewed but eligible")
    a.set_title(f"3. Verdict balance \u2014 collapse check{honest}",
                loc="left", fontweight="bold",
                color=BAD if winner_mc > 0.85 else "#222")
    a.legend(fontsize=8, framealpha=0.9, loc="upper right")
    a.grid(axis="y", alpha=0.3)

    # --- panel 4: decision summary (text) — the tables are now CHARTED above (top correctness
    #     panel + panels 1/3), so this panel is slimmed to the rationale + honest caveats only,
    #     rather than repeating numbers already on screen. --
    a = ax[1, 1]; a.axis("off")
    # FACTS ONLY. This panel reports measured numbers, not conclusions — the reader draws the
    # decision. `winner_id` is marked with a neutral ★ (the id the caller passed in), but no
    # causal claim ("leads", "chosen because", "justifies the cost") is made, since those depend
    # on judgments (cost tolerance, significance) the plot cannot make and can't keep accurate.
    lines = []
    ranked_all = sorted(tids, key=lambda t: (correctness.get(t) or {}).get("accuracy")
                        if correctness else (assessment[t].get("overall") or 0), reverse=True)

    if correctness:
        lines.append("Verdict correctness (vs independent judge)")
        lines.append(f"{'teacher':11s} {'acc':>4s} {'95% CI':>11s} {'dec':>4s} {'c-prec':>6s}")
        for t in ranked_all:
            c = correctness.get(t) or {}
            acc, n = c.get("accuracy"), c.get("n") or 0
            star = " \u2605" if t == winner_id else "  "
            if acc is None:
                lines.append(f"{short[t]:11s}  (no correctness data){star}")
                continue
            lo, hi = wilson(round(acc * n), n) if n else (0, 0)
            dec = c.get("decisiveness"); cp = c.get("commit_precision")
            lines.append(f"{short[t]:11s} {acc:4.0%} [{lo:3.0%},{hi:3.0%}] "
                         f"{(dec if dec is not None else 0):4.0%} "
                         f"{(cp if cp is not None else 0):6.0%}{star}")
        # accuracy gap between the top two, with an honest note on whether the CIs overlap.
        if len(ranked_all) >= 2:
            ca = correctness.get(ranked_all[0]) or {}; cb = correctness.get(ranked_all[1]) or {}
            aa, ab, na, nb = ca.get("accuracy"), cb.get("accuracy"), ca.get("n") or 0, cb.get("n") or 0
            if None not in (aa, ab) and na and nb:
                loa, hia = wilson(round(aa*na), na); lob, hib = wilson(round(ab*nb), nb)
                overlap = not (loa > hib or lob > hia)
                lines.append("")
                lines.append(f"acc gap {short[ranked_all[0]]}\u2212{short[ranked_all[1]]}: "
                             f"{aa-ab:+.0%}  (n={na}/{nb})")
                lines.append(f"95% CIs {'OVERLAP' if overlap else 'do not overlap'} "
                             f"\u2014 difference {'not ' if overlap else ''}significant")
        lines.append("")

    # Reasoning quality (the five-axis judge): overall + paired significance count. Facts only.
    lines.append("Reasoning quality (5-axis judge)")
    lines.append(f"{'teacher':11s} {'overall':>7s} {'n':>4s} {'top-cls':>7s}")
    for t in ranked_all:
        o = assessment[t].get("overall")
        mc = _maxclass(t)
        star = " \u2605" if t == winner_id else "  "
        flag = " \u26a0>0.85" if mc > 0.85 else ""
        lines.append(f"{short[t]:11s} {(o if o is not None else 0):7.2f} "
                     f"{assessment[t].get('n','?'):>4} {mc:6.0%}{star}{flag}")
    if paired:
        n_sig = sum(1 for ax_ in axes if paired[ax_]["p"] is not None
                    and paired[ax_]["p"] < alpha and paired[ax_]["delta"] > 0)
        lines.append(f"paired: {short[winner_id]} wins {n_sig}/{len(axes)} axes at p<{alpha:g}")

    # Model sizes (a fact — no cost verdict). Lets the reader weigh cost themselves.
    sizes = [(t, _teacher_size_b(t)) for t in ranked_all]
    if any(s is not None for _, s in sizes):
        lines.append("")
        lines.append("Model size (total params)")
        for t, s in sizes:
            star = " \u2605" if t == winner_id else "  "
            lines.append(f"{short[t]:11s} {('~%gB' % s) if s is not None else 'n/a':>7s}{star}")
    # (no cost/hardware editorializing — reader decides if any gap is worth the size difference)

    # -- Watch / caveats: honest drawbacks, derived from the same stats so they stay accurate
    #    if a future re-run flips the winner. Only surfaced when the data warrants them. --
    watch = []
    mc_win = _maxclass(winner_id)
    if paired:
        # (1) verdict skew — winner leans on ONE class more than the runner-up does on the SAME
        #     class. Compare like-for-like (winner's top class vs the loser's share of that same
        #     class), not each teacher's own max — those can be different classes and mislead.
        win_counts = vdist.get(winner_id, {})
        if win_counts:
            top_cls = max(win_counts, key=win_counts.get)          # winner's dominant class
            win_tot = sum(win_counts.values()) or 1
            lose_counts = vdist.get(loser_id, {})
            lose_tot = sum(lose_counts.values()) or 1
            win_share = win_counts.get(top_cls, 0) / win_tot
            lose_share = lose_counts.get(top_cls, 0) / lose_tot     # SAME class, other teacher
            if win_share >= 0.55 and win_share > lose_share + 0.10:
                lbl = top_cls.replace("_fit", "")
                watch.append(f"verdict mix skews to {lbl} ({win_share:.0%} vs "
                             f"{lose_share:.0%} for {short[loser_id]}) \u2014 under 0.85 but")
                watch.append("    downstream verdict-accuracy reads near baseline")
        # (2) narrow / non-significant axis — the win is not uniform across axes.
        sig_ps = [paired[ax_]["p"] for ax_ in axes
                  if paired[ax_]["p"] is not None and paired[ax_]["delta"] > 0]
        weak = [ax_ for ax_ in axes
                if paired[ax_]["delta"] > 0 and paired[ax_]["p"] is not None
                and paired[ax_]["p"] > alpha]
        if weak:
            watch.append("not significant on: " + ", ".join(weak)
                         + f" (p>{alpha:g}) \u2014 teachers ~tied there")
        elif sig_ps:
            worst_ax = max((ax_ for ax_ in axes
                            if paired[ax_]["p"] is not None and paired[ax_]["delta"] > 0),
                           key=lambda ax_: paired[ax_]["p"])
            # flag the weakest margin only if it is orders of magnitude softer than the median win
            srt = sorted(sig_ps)
            med = srt[len(srt) // 2] if srt else 1.0
            if paired[worst_ax]["p"] > max(med * 1e6, alpha / 10):
                watch.append(f"{worst_ax} margin is the narrowest "
                             f"(p={_fmt_p(paired[worst_ax]['p'])}) \u2014 near-tied on that axis")
    elif mc_win >= 0.55:
        watch.append(f"verdict mix skews to one class ({mc_win:.0%}) \u2014 watch downstream")
    # (3) single-judge selection is always true — the whole ranking rests on one grader.
    judge_name = None
    for c in candidates:
        jm = c.get("judge_model_id") or c.get("meta", {}).get("judge_model_id")
        if jm:
            judge_name = _short_teacher(jm)
            break
    judge_name = judge_name or "gpt-6-sol"
    watch.append(f"single-judge selection ({judge_name}); unvalidated vs human (R-01)")

    if watch:
        lines.append("")
        lines.append("Notes (measured):")
        for wln in watch:
            lines.append(wln if wln.startswith("  ") else "  \u2022 " + wln)

    a.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=8.0, family="monospace")
    a.set_title(f"4. Measured facts  (\u2605 = passed-in selection: {winner})",
                loc="left", fontweight="bold")

    fig.suptitle("Teacher selection \u2014 why this teacher", fontsize=14, fontweight="bold",
                 x=0.02, ha="left", y=0.995)
    # NOTE: no tight_layout — it conflicts with the nested add_subplot in panel 1 and the manual
    # outer gridspec; spacing is set explicitly via hspace/wspace on the gridspecs above.
    # Display here (like the other plot_* helpers) so a bare `fig` in the calling cell does NOT
    # trigger a SECOND inline render. Call as `_ = plot_teacher_ab(...)`.
    plt.show()
    return fig


def style_scorecard(card, tenets):
    """Section-9 reasoning scorecard styler: blue bars on the 1-5 axes, red gradient on the
    failure-rate columns. Pure presentation over a prepared table."""
    return (card.style
            .bar(subset=tenets + ["reasoning_q", "tenet_mean"], vmin=1, vmax=5, color="#9ec7e8")
            .background_gradient(subset=["hallucination_rate", "bluff_rate", "unparseable"],
                                 cmap="Reds", vmin=0, vmax=1)
            .format({**{t: "{:.2f}" for t in tenets},
                     "reasoning_q": "{:.2f}", "tenet_mean": "{:.2f}",
                     "hallucination_rate": "{:.1%}", "bluff_rate": "{:.1%}",
                     "unparseable": "{:.1%}"}, na_rep="-")
            .set_caption("blue bars: higher is better (1-5) &nbsp;|&nbsp; red: lower is better. "
                         "None of these axes can be gamed by guessing one verdict class.")
            .set_table_styles(_CAPTION_STYLE))


def style_accuracy(acc_card):
    """Section-9 verdict-accuracy styler: green/red on the lift, red on mode-collapse share."""
    return (acc_card.style
            .background_gradient(subset=["acc_lift"], cmap="RdYlGn", vmin=-0.2, vmax=0.2)
            .background_gradient(subset=["top_class_share"], cmap="Reds", vmin=0.4, vmax=1.0)
            .format({"majority baseline": "{:.1%}", "acc_lift": "{:+.1%}",
                     "top_class_share": "{:.0%}", "unparseable": "{:.1%}"}, na_rep="-")
            .set_caption("acc_lift = accuracy minus the majority-class baseline &nbsp;|&nbsp; "
                         "top_class_share = share of answers given the arm's single most "
                         "frequent verdict; near the baseline it is mode collapse, not skill")
            .set_table_styles(_CAPTION_STYLE))


def style_deltas(deltas, tenets):
    """Section-9 comparison-delta styler: the reasoning columns carry the claim, verdict_acc last."""
    return (deltas.style
            .background_gradient(subset=["verdict_acc"], cmap="RdYlGn", vmin=-0.3, vmax=0.3)
            .background_gradient(subset=tenets + ["reasoning_q", "tenet_mean"], cmap="RdYlGn",
                                 vmin=-1.5, vmax=1.5)
            .format({"verdict_acc": "{:+.3f}", **{t: "{:+.2f}" for t in tenets},
                     "reasoning_q": "{:+.2f}", "tenet_mean": "{:+.2f}"}, na_rep="")
            .set_caption("the reasoning columns carry the claim; verdict_acc is last on purpose")
            .set_table_styles(_CAPTION_STYLE))


def plot_arm_eval(arm, texts, preds, refs, metrics, *, errors=None, n_samples=2,
                  sample_chars=None, show_samples=True,
                  verdicts=("good_fit", "partial_fit", "poor_fit")):
    """Per-arm evaluation health check — run this right after scoring an arm, BEFORE the
    cross-arm comparison, to answer one question: *did the model actually work, or is the
    endpoint broken?* A broken endpoint (every call errors) yields 0% accuracy that looks
    exactly like a terrible model unless you separate the two — so this leads with that.

    arm     : label, e.g. "live" or "offline_k64".
    texts   : list[str] raw generations, aligned to refs (from kd_serve.score_endpoint).
    preds   : list[verdict|None] parsed from texts (kd_eval.extract_verdict).
    refs    : list[verdict|None] reference verdicts.
    metrics : dict from kd_eval.verdict_metrics (accuracy, unparseable, confusion, ...).
    errors  : optional list[str|None] from score_endpoint(return_errors=True); a non-None
              entry is a GENERATION ERROR (endpoint failed), counted separately from a
              valid-but-unparseable answer.
    sample_chars: max chars of each sample raw output to show. Default None = show the FULL
              response (nothing hidden — important when debugging unparseable answers); set
              an int only if you want to cap very long outputs.

    Draws a health banner + a 3-panel figure (confusion matrix; predicted vs reference
    verdict mix; answer-health bars) and prints a few sample raw outputs.
    """
    n = len(refs)
    errors = errors or [None] * len(texts)
    n_err = sum(1 for e in errors if e)
    # An answer is "unparseable" only if it was produced but didn't yield a verdict —
    # i.e. not a generation error. That separation is the whole point.
    n_unparse = sum(1 for p, e in zip(preds, errors) if p is None and not e)
    n_parsed = n - n_err - n_unparse
    acc = metrics.get("accuracy")
    err_rate = n_err / n if n else 0.0
    unparse_rate = n_unparse / n if n else 0.0

    # mode-collapse check on what actually parsed
    pred_counts = Counter(p for p in preds if p in verdicts)
    top_share = (max(pred_counts.values()) / sum(pred_counts.values())) if pred_counts else 0.0

    # ---- health banner: lead with generation errors, THEN model quality ----
    if err_rate >= 0.5:
        banner(f"{arm}: \u26a0 ENDPOINT BROKEN \u2014 {n_err}/{n} generations FAILED ({err_rate:.0%})",
               BAD,
               "This is not a model-quality result. Most calls to the endpoint errored, so any "
               "accuracy number here is meaningless. Check the deploy step / inference-component "
               "invoke before trusting the score. Sample errors below.")
    elif err_rate > 0:
        banner(f"{arm}: {n_err}/{n} generations errored ({err_rate:.0%}) \u2014 partial endpoint trouble",
               WARN,
               f"Accuracy is computed over the {n - n_err} answers that came back. Fix the errored "
               "calls for a complete picture.")
    elif unparse_rate > 0.10:
        banner(f"{arm}: {unparse_rate:.0%} of answers had no parseable verdict",
               WARN,
               "The endpoint worked, but many answers didn't end in a good_fit/partial_fit/poor_fit "
               "the parser could read \u2014 a format problem, not a dead endpoint. Check samples below.")
    elif top_share > 0.85:
        top_cls = max(pred_counts, key=pred_counts.get)
        banner(f"{arm}: healthy endpoint, but predictions collapse onto '{top_cls}' ({top_share:.0%})",
               WARN,
               "The model answers, but it's guessing one class for almost everything \u2014 accuracy "
               "here mostly reflects the class balance, not real skill.")
    else:
        sub = f"accuracy {acc:.0%}" if acc is not None else "scored"
        banner(f"{arm}: endpoint healthy \u2014 answers came back and parsed",
               OK, f"{sub} on {n} eval examples; {n_err} generation errors, {n_unparse} unparseable.")

    # ---- figure: confusion | predicted-vs-reference | answer health ----
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    classes = list(verdicts)

    # 1. confusion matrix (rows=reference, cols=predicted, plus an <none> column)
    a = ax[0]
    conf = metrics.get("confusion") or {}
    cols = classes + ["unparseable"]
    M = np.array([[ (conf.get(rc, {}) or {}).get(pc, 0) for pc in cols] for rc in classes],
                 dtype=float)
    a.imshow(M, cmap="Blues", vmin=0)
    a.set_xticks(range(len(cols)), [c.replace("_fit", "").replace("unparseable", "none")
                                    for c in cols], rotation=40, ha="right", fontsize=8)
    a.set_yticks(range(len(classes)), [c.replace("_fit", "") for c in classes], fontsize=8)
    mx = M.max() if M.size else 1
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            v = int(M[r, c])
            a.text(c, r, v, ha="center", va="center", fontsize=8.5,
                   color="white" if v > mx * 0.6 else "#222")
    a.set_xlabel("predicted"); a.set_ylabel("reference")
    a.set_title("1. Confusion (rows=truth, cols=pred)", loc="left", fontweight="bold", fontsize=9.5)
    a.grid(False)

    # 2. predicted vs reference verdict mix — reveals mode collapse at a glance
    a = ax[1]
    ref_counts = Counter(r for r in refs if r in verdicts)
    x = np.arange(len(classes)); w = 0.38
    ref_sh = [ref_counts.get(c, 0) / n if n else 0 for c in classes]
    pred_sh = [pred_counts.get(c, 0) / n if n else 0 for c in classes]
    a.bar(x - w/2, ref_sh, w, label="reference", color="#b0bec5", edgecolor="white")
    a.bar(x + w/2, pred_sh, w, label="predicted", color="#2f6fb5", edgecolor="white")
    a.set_xticks(x, [c.replace("_fit", "") for c in classes], fontsize=8)
    a.set_ylim(0, 1); a.set_ylabel("share of eval set")
    a.legend(fontsize=7.5, frameon=False)
    a.set_title("2. Verdict mix: predicted vs truth", loc="left", fontweight="bold", fontsize=9.5)
    a.grid(axis="y", alpha=0.3)

    # 3. answer health: parsed / unparseable / generation-error (counts)
    a = ax[2]
    cats = ["parsed", "unparseable", "gen error"]
    vals = [n_parsed / n if n else 0, unparse_rate, err_rate]
    cols3 = [OK, WARN, BAD]
    rate_bar(a, cats, vals, cols3, "3. Answer health (of all eval rows)", xlabel="share")
    for i, cnt in enumerate([n_parsed, n_unparse, n_err]):
        a.text(0.01, i, f"  n={cnt}", va="center", fontsize=7.5, color="#333")
    a.set_title(a.get_title(loc="left"), loc="left", fontweight="bold", fontsize=9.5)
    plt.tight_layout(); plt.show()

    # When show_samples=False the caller wants the FIGURE ONLY (e.g. drawing several arms'
    # diagnostics side by side, then printing all the sample traces together at the end so the
    # graphs stay comparable). Return before emitting the trace table in that case.
    if not show_samples:
        return fig

    show_arm_samples(arm, texts, preds, refs, errors=errors, n_samples=n_samples,
                     sample_chars=sample_chars)
    return fig


def show_arm_samples(arm, texts, preds, refs, *, errors=None, n_samples=2, sample_chars=None):
    """Render the sample-raw-outputs table for one arm (a few correct / wrong / unparseable /
    errored examples). Split out of plot_arm_eval so a caller can draw ALL arms' diagnostic
    figures first and then print every arm's traces together at the end — keeping the graphs
    comparable instead of interleaving each figure with a wall of trace text."""
    n = len(refs)
    errors = errors or [None] * len(texts)
    # ---- sample raw outputs: a few correct, wrong, unparseable, and errored ----
    def _pick(kind):
        idx = []
        for i in range(n):
            if kind == "correct" and preds[i] == refs[i] and preds[i] is not None:
                idx.append(i)
            elif kind == "wrong" and preds[i] is not None and refs[i] is not None and preds[i] != refs[i] and not errors[i]:
                idx.append(i)
            elif kind == "unparseable" and preds[i] is None and not errors[i]:
                idx.append(i)
            elif kind == "errored" and errors[i]:
                idx.append(i)
        return idx[:n_samples]

    def _esc(s):
        return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

    rows_html = []
    for kind, colour, label in [("errored", BAD, "GEN ERROR"), ("unparseable", WARN, "UNPARSEABLE"),
                                ("wrong", "#d81b60", "WRONG"), ("correct", OK, "CORRECT")]:
        for i in _pick(kind):
            shown = str(errors[i] if kind == "errored" else (texts[i] or ""))
            snippet = _esc(shown if sample_chars is None else shown[:sample_chars])
            snippet += ("\u2026" if sample_chars is not None and len(shown) > sample_chars else "")
            rows_html.append(
                f"<tr style='border-top:1px solid #eee'>"
                f"<td style='padding:4px 8px;vertical-align:top;white-space:nowrap'>"
                f"<span style='color:{colour};font-weight:600;font-size:11px'>{label}</span></td>"
                f"<td style='padding:4px 8px;vertical-align:top;font-size:11px;white-space:nowrap'>"
                f"truth={_esc(refs[i])}<br>pred={_esc(preds[i])}</td>"
                f"<td style='padding:4px 8px;font-family:ui-monospace,monospace;font-size:11px;"
                f"color:#333;white-space:pre-wrap;word-break:break-word'>"
                f"{snippet or '<i>(empty)</i>'}</td></tr>")
    if rows_html:
        display(HTML(
            f"<div style='font-family:system-ui,sans-serif'>"
            f"<div style='font-weight:600;margin:6px 0'>Sample raw outputs \u2014 {arm} "
            f"<span style='color:#777;font-weight:400'>(eyeball whether it's reasoning or "
            f"emitting garbage)</span></div>"
            f"<table style='border-collapse:collapse;width:100%;table-layout:fixed'>"
            # Pin the two short columns (label ~90px, truth/pred ~120px) so the response column takes
            # all remaining width — the response is what you actually read, so give it the room.
            f"<colgroup><col style='width:90px'><col style='width:120px'><col></colgroup>"
            f"{''.join(rows_html)}</table></div>"))


# ============================================================================
# Cross-technique QUALITY visuals (stage-7 Compare). Consume the persisted
# reasoning-quality rollups (kd_eval.quality_rollup) — the four judge axes and
# the failure-mode rates — and render them as polished, data-scaled bar charts.
# ============================================================================

QUALITY_AXES = ["groundedness", "completeness", "calibration", "reasoning_quality"]
_AXIS_LABEL = {"groundedness": "grounded", "completeness": "complete",
               "calibration": "calibrated", "reasoning_quality": "reasoning"}
_FAILURE_MODES = [("mean_n_invented", "invented claims", "#c0504d"),
                  ("mean_n_unsupported", "unsupported inferences", "#b06a00"),
                  ("mean_n_unaddressed", "unaddressed needs", "#0288d1")]


def _judged_quality_df(df):
    """Rows that were reasoning-quality judged (reasoning_quality present). Accuracy-only arms
    (e.g. the smaller offline top-k, which are verdict-accuracy-only by design) are dropped from
    the quality panels rather than drawn as zero — a missing judgement is not a score of zero."""
    q = df[df["reasoning_quality"].notna()].copy()
    q["label"] = q["arm"].astype(str)
    return q


def _nice_ylim(values, floor=1.0, cap=5.0, pad_frac=0.15):
    """Zoom the y-axis to the DATA range (with padding) instead of the full 1-5 rail, so a
    2.1-vs-3.1 gap is visually obvious rather than flattened. Never inverts; clamps to [floor,cap]
    and always keeps a minimum span so near-identical bars don't blow up to full height."""
    import numpy as _np
    vals = [v for v in values if v is not None and not (isinstance(v, float) and _np.isnan(v))]
    if not vals:
        return (floor, cap)
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 0.4)                      # minimum visible span
    pad = span * pad_frac
    y0 = max(floor, lo - pad)
    y1 = min(cap, hi + pad)
    if y1 - y0 < 0.4:                              # guard degenerate equal-value case
        mid = (y0 + y1) / 2
        y0, y1 = max(floor, mid - 0.25), min(cap, mid + 0.25)
    return (y0, y1)


def plot_quality_axes(df, tech_color, *, teacher_tech="teacher-ceiling",
                      baseline_tech="baseline", labels_only_techniques=("sft-labels",),
                      title="Reasoning quality by technique"):
    """Grouped-bar comparison of the four judge reasoning axes across techniques.

    df: the Compare DataFrame (one row per arm) with columns arm, technique, and the four
        QUALITY_AXES. Only judged arms are drawn. tech_color maps technique -> hex.

    labels_only_techniques: techniques trained on VERDICT LABELS ONLY (no reasoning trace). Their
    output is a bare verdict, so the judge axes for those arms measure the ABSENCE of reasoning,
    not grounded reasoning — e.g. groundedness rails high (nothing false is stated because almost
    nothing is stated) while completeness/reasoning floor. Such arms are marked with * and a caption
    explains it, so a reader does not misread a labels-only arm's high groundedness as strong
    reasoning. Pass () to disable.

    The y-axis is scaled to the data (see _nice_ylim) so real differences between arms are
    visible; the 1-5 rail is annotated in the axis label so the zoom is not misread."""
    q = _judged_quality_df(df)
    if q.empty:
        fig, ax = plt.subplots(figsize=(6, 2)); ax.axis("off")
        ax.text(0.5, 0.5, "No reasoning-quality-judged arms yet.", ha="center", va="center",
                color=MUTED, fontsize=11)
        return fig

    arms = list(q["arm"]); n_arms = len(arms)
    axes_present = [a for a in QUALITY_AXES if q[a].notna().any()]
    n_ax = len(axes_present)
    # SINGLE visual, grouped by metric: each metric is a cluster on the x-axis with one bar per
    # arm. The y-axis starts at 1.0 (the judge floor — no answer scores below 1), not 0, so the
    # usable 1–5 range fills the panel and mid-scale gaps (e.g. 2.3 vs 3.0) read clearly instead
    # of being compressed against a 0 baseline. A tall figure + per-bar value labels keep it
    # legible even with an arm that rails a metric to 1 or 5.
    x = np.arange(n_ax)
    w = min(0.82 / max(n_arms, 1), 0.14)
    fig, ax = plt.subplots(figsize=(max(9, 1.4 * n_ax * n_arms * w * 3.2), 5.4))
    _has_labels_only = False
    for bi, row in enumerate(q.itertuples()):
        vals = [getattr(row, a) for a in axes_present]
        color = tech_color.get(row.technique, "#777")
        offset = (bi - (n_arms - 1) / 2) * w
        is_labels_only = row.technique in set(labels_only_techniques)
        _has_labels_only = _has_labels_only or is_labels_only
        lbl = f"{row.arm} *" if is_labels_only else row.arm
        ax.bar(x + offset, vals, width=w, color=color, edgecolor="white", linewidth=0.5,
               label=lbl, hatch="xx" if is_labels_only else None)
        for xi, v in zip(x + offset, vals):
            if v is not None and not np.isnan(v):
                ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 1.5),
                            ha="center", fontsize=6, color="#444", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([_AXIS_LABEL[a] for a in axes_present], fontsize=11, fontweight="bold")
    ax.set_ylim(1.0, 5.0)                      # judge floor..ceiling; starts at 1 so range fills panel
    ax.set_yticks(np.arange(1, 6))
    ax.set_ylabel("judge score (1 = worst … 5 = best)")
    ax.set_title(title, fontweight="bold", loc="left", fontsize=12)
    ax.legend(fontsize=8, ncol=min(n_arms, 6), frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.07))
    ax.grid(alpha=0.3, axis="y")
    ax.set_axisbelow(True)
    if _has_labels_only:
        fig.text(0.02, -0.02,
                 "* labels-only baseline: trained to emit the verdict with NO reasoning trace, so "
                 "these axes measure the ABSENCE of reasoning — groundedness rails high because "
                 "almost nothing is stated, while completeness/reasoning floor. Not comparable to "
                 "the reasoning students as 'grounded reasoning'.",
                 fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)
    plt.tight_layout()
    return fig


def plot_failure_modes(df, tech_color, *, labels_only_techniques=("sft-labels",),
                       title="Reasoning failure modes (lower is better)"):
    """Grouped horizontal bars of the per-answer failure-mode rates — invented claims,
    unsupported inferences, unaddressed needs — across judged techniques. These are the signals
    verdict accuracy cannot show: an arm can post a fine accuracy while inventing specs or
    ignoring most of the buyer's needs. Lower is better on all three. Only judged arms are drawn;
    the x-axis is scaled to the data so differences are apparent.

    labels_only_techniques: verdict-only baselines (no reasoning trace). Their invented/unsupported
    rates are ~0 trivially — there is no reasoning in which to invent or bluff — so a 0 here is the
    ABSENCE of reasoning, not clean reasoning. Such arms are marked * with a caption."""
    q = _judged_quality_df(df)
    present = [(k, lab, c) for (k, lab, c) in _FAILURE_MODES if k in q.columns and q[k].notna().any()]
    if q.empty or not present:
        fig, ax = plt.subplots(figsize=(6, 2)); ax.axis("off")
        ax.text(0.5, 0.5, "No failure-mode data for judged arms.", ha="center", va="center",
                color=MUTED, fontsize=11)
        return fig

    _lo = set(labels_only_techniques)
    arms = [f"{a} *" if t in _lo else a for a, t in zip(q["arm"], q["technique"])]
    _has_labels_only = any(t in _lo for t in q["technique"])
    n_arms = len(arms)
    n_modes = len(present)
    fig, axes = plt.subplots(1, n_modes, figsize=(4.2 * n_modes, max(2.6, 0.5 * n_arms + 1.4)),
                             squeeze=False)
    y = np.arange(n_arms)
    for mi, (key, lab, c) in enumerate(present):
        a = axes[0][mi]
        vals = [getattr(r, key) if getattr(r, key) is not None else np.nan for r in q.itertuples()]
        colors = [tech_color.get(t, "#777") for t in q["technique"]]
        a.barh(y, vals, color=colors, edgecolor="white", linewidth=0.6)
        for yi, v in zip(y, vals):
            if not np.isnan(v):
                a.annotate(f"{v:.2f}", (v, yi), textcoords="offset points", xytext=(3, 0),
                           va="center", fontsize=7, color="#333")
        a.set_yticks(y); a.set_yticklabels(arms, fontsize=8)
        a.invert_yaxis()
        vmax = max([v for v in vals if not np.isnan(v)] + [0.01])
        a.set_xlim(0, vmax * 1.25)                 # scale to data, leave room for labels
        a.set_xlabel("mean per answer")
        a.set_title(f"{lab}", fontsize=9, color=c, fontweight="bold", loc="left")
        a.grid(alpha=0.3, axis="x")
    fig.suptitle(title, fontweight="bold", x=0.02, ha="left")
    if _has_labels_only:
        fig.text(0.02, -0.04,
                 "* labels-only baseline: emits a bare verdict with no reasoning, so invented / "
                 "unsupported are ~0 trivially (no reasoning to contain them) while unaddressed "
                 "needs is high (it weighs none of them). A 0 here is the absence of reasoning, "
                 "not clean reasoning.",
                 fontsize=7.5, color=MUTED, ha="left", va="top", wrap=True)
    plt.tight_layout()
    return fig


def plot_confusion_grid(records, *, per_row=4, order=None,
                        classes=("good_fit", "partial_fit", "poor_fit"),
                        pred_extra=(),
                        title="Row-normalized confusion per arm  (diagonal = correct; drift to partial = hedging)"):
    """Row-normalized verdict confusion, one small heatmap per arm, WRAPPED onto multiple rows
    (per_row per line) so a large lineup of arms stays readable instead of being squeezed into a
    single unreadable strip.

    records: the list of persisted arm records (each with metrics.confusion = {ref:{pred:count}}).
    per_row: max heatmaps per row (default 4). classes: reference/pred verdict classes on the
    diagonal; pred_extra: extra predicted-only columns to append (default none — unparseable
    is dropped since it is ~0 across arms and only adds a dead column)."""
    ref_classes = list(classes)
    pred_classes = list(classes) + list(pred_extra)
    arms = [(r.get("technique") or "?", r["arm"]) for r in records]
    by_arm = {(r.get("technique") or "?", r["arm"]): r for r in records}
    # Skip arms with an empty confusion (e.g. a baseline benchmarked by an older path that recorded
    # accuracy but no per-cell counts) — a blank heatmap is more confusing than an omission.
    arms = [a for a in arms if any(by_arm[a]["metrics"].get("confusion", {}).get(rc)
                                   for rc in ref_classes)]
    # Optional explicit ordering: `order` is a list of (technique, arm) tuples OR bare technique
    # strings (matching any arm of that technique). Arms present but not named in order are appended
    # after, in their original sequence; names in order that aren't present are skipped. This lets
    # the caller lay the grid out as a deliberate narrative (e.g. references on top, sweep below).
    if order:
        def _rank(a):
            tech, arm = a
            for pos, key in enumerate(order):
                if key == a or key == tech or key == arm:
                    return pos
            return len(order) + arms.index(a)   # unnamed arms keep original relative order, after
        arms = sorted(arms, key=_rank)
    n = len(arms)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 2)); ax.axis("off")
        ax.text(0.5, 0.5, "No arms to plot.", ha="center", va="center", color=MUTED)
        return fig

    ncol = min(per_row, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.1 * nrow), squeeze=False)
    im = None
    for idx, (tech, arm) in enumerate(arms):
        ri_, ci_ = divmod(idx, ncol)
        ax = axes[ri_][ci_]
        conf = by_arm[(tech, arm)]["metrics"]["confusion"]
        M = np.zeros((len(ref_classes), len(pred_classes)))
        for i, rc in enumerate(ref_classes):
            row = conf.get(rc, {}); tot = sum(row.values()) or 1
            for j, cc in enumerate(pred_classes):
                M[i, j] = row.get(cc, 0) / tot
        # Per-cell GOODNESS for coloring (text still shows the true proportion M). Correctness
        # drives the hue, and the scale is anchored so that only meaningful cells get saturated:
        #   - CORRECT cells (diagonal): map value -> green as it grows (0.5=yellow ... 1=green).
        #     A correct rate below ~0.5 tips toward yellow/red — a weak diagonal is not "good".
        #   - ERROR cells (off-diagonal, incl. unparseable): a SMALL error stays neutral (near
        #     yellow), a LARGE error saturates to red. Low error does NOT reward green — otherwise
        #     an empty column (e.g. ~0 unparseable) would blaze green and read as a great result.
        # RdYlGn: 0=red, 0.5=yellow, 1=green.
        G = np.full_like(M, 0.5)
        for i, rc in enumerate(ref_classes):
            for j, cc in enumerate(pred_classes):
                if cc == rc:                                   # correct: reward high
                    G[i, j] = 0.5 + 0.5 * M[i, j]              # 0->yellow, 1->green
                else:                                          # error: penalize high, else neutral
                    G[i, j] = 0.5 - 0.5 * M[i, j]              # 0->yellow, 1->red
        im = ax.imshow(G, cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(pred_classes)))
        ax.set_xticklabels(pred_classes, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(ref_classes)))
        ax.set_yticklabels(ref_classes, fontsize=7.5)
        ax.set_title(f"{tech}\n{arm}", fontsize=8.5)
        for i in range(len(ref_classes)):
            for j in range(len(pred_classes)):
                if M[i, j] > 0.005:
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="#222")   # dark text: RdYlGn mid/high tones are light
        if ci_ == 0:
            ax.set_ylabel("reference", fontsize=8)
    # hide any unused axes in the last row
    for idx in range(n, nrow * ncol):
        axes[divmod(idx, ncol)[0]][divmod(idx, ncol)[1]].axis("off")
    fig.suptitle(title, fontweight="bold", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_training_cost(df, tech_color, *, title="Training cost vs quality"):
    """Training-time cost per technique alongside its accuracy — built to make TWO things honest
    that a raw seconds-vs-accuracy scatter hid:

      1. Offline logit-KD is not just its per-k student job: it depends on a one-time PRECOMPUTE
         pass (teacher logits) that every offline arm reuses. Each offline bar is therefore STACKED
         — student-training seconds + precompute seconds — so the full cost to obtain that arm is
         visible, not just the cheap student leg.
      2. The legs run on DIFFERENT instance types (precompute on the teacher's large GPU box;
         students on a smaller box; the live arm on the large box throughout). Raw seconds across
         unlike instances are not directly comparable, so each bar is annotated with its instance(s)
         and the seconds are labelled per-segment. This presents the components; it does not convert
         to a single cost number or declare a winner (that framing is left to the reader).

    df: Compare DataFrame with billable_seconds/instance and, for offline arms, the
    student_billable_seconds / precompute_billable_seconds / precompute_instance / total fields."""
    r = df[df["billable_seconds"].notna() | df.get("total_billable_seconds", pd.Series(dtype=float)).notna()].copy()
    if r.empty:
        fig, ax = plt.subplots(figsize=(6, 2)); ax.axis("off")
        ax.text(0.5, 0.5, "No training-cost data (arms have no billable seconds).",
                ha="center", va="center", color=MUTED, fontsize=11)
        return fig

    arms = list(r["arm"]); y = np.arange(len(arms))
    fig, (axc, axa) = plt.subplots(1, 2, figsize=(13, max(2.8, 0.55 * len(arms) + 1.6)),
                                   gridspec_kw={"width_ratios": [2.4, 1]})

    # ---- left: stacked training seconds ----
    def _num(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    for yi, row in zip(y, r.itertuples()):
        color = tech_color.get(row.technique, "#777")
        precomp = _num(getattr(row, "precompute_billable_seconds", None))
        student = _num(getattr(row, "student_billable_seconds", None))
        if precomp is not None and student is not None:
            # offline: stacked student (own instance) + precompute (teacher box)
            axc.barh(yi, student, color=color, edgecolor="white")
            axc.barh(yi, precomp, left=student, color=color, alpha=0.45, hatch="//",
                     edgecolor="white")
            axc.annotate(f"{int(student)}s ({getattr(row,'instance','?')})",
                         (student / 2, yi), ha="center", va="center", fontsize=6.5, color="white")
            axc.annotate(f"+{int(precomp)}s precompute ({getattr(row,'precompute_instance','?')})",
                         (student + precomp, yi), ha="left", va="center", fontsize=6.5,
                         color="#333", xytext=(4, 0), textcoords="offset points")
        else:
            secs = row.billable_seconds
            if secs is None or (isinstance(secs, float) and np.isnan(secs)):
                continue
            axc.barh(yi, secs, color=color, edgecolor="white")
            axc.annotate(f"{int(secs)}s ({getattr(row,'instance','?')})",
                         (secs, yi), ha="left", va="center", fontsize=6.5, color="#333",
                         xytext=(4, 0), textcoords="offset points")
    axc.set_yticks(y); axc.set_yticklabels(arms, fontsize=8); axc.invert_yaxis()
    axc.set_xlabel("billable training seconds  (offline = student + precompute; see instance labels)")
    axc.set_title("Training time  (hatched = shared precompute leg)", fontsize=9,
                  fontweight="bold", loc="left")
    axc.grid(alpha=0.3, axis="x"); axc.set_axisbelow(True)

    # ---- right: accuracy, same arm order ----
    accs = [getattr(row, "accuracy", np.nan) for row in r.itertuples()]
    axa.barh(y, accs, color=[tech_color.get(t, "#777") for t in r["technique"]], edgecolor="white")
    for yi, a in zip(y, accs):
        if a is not None and not (isinstance(a, float) and np.isnan(a)):
            axa.annotate(f"{a:.3f}", (a, yi), ha="left", va="center", fontsize=7,
                         xytext=(3, 0), textcoords="offset points", color="#333")
    axa.set_yticks(y); axa.set_yticklabels([]); axa.invert_yaxis()
    lo = min([a for a in accs if a == a] + [0]); hi = max([a for a in accs if a == a] + [0.1])
    axa.set_xlim(0, min(1.0, hi * 1.2))
    axa.set_xlabel("verdict accuracy"); axa.set_title("Quality", fontsize=9, fontweight="bold",
                                                       loc="left")
    axa.grid(alpha=0.3, axis="x"); axa.set_axisbelow(True)

    fig.suptitle(title, fontweight="bold", x=0.02, ha="left", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_quality_single(quality, *, arm="", judge_rows=None, tenet_color="#16a085",
                        title=None):
    """Single-arm reasoning-quality visual — for a stage notebook that judged ONE representative
    arm (e.g. the precompute top-k sweep's QUALITY_JUDGE_K). Shows the four judge axes as scored
    bars (1-5, colored by score via RdYlGn) and the per-answer failure-mode rates alongside, so the
    reasoning profile is a graph, not just a printed dict.

    quality: the quality rollup dict (kd_eval.quality_rollup) — groundedness/completeness/
             calibration/reasoning_quality + mean_n_invented/unaddressed/unsupported + n/n_judge_failed.
    arm: label for the title. judge_rows: optional per-row records (kd_eval.judge_answers) to draw
    a reasoning-quality distribution histogram; if omitted, that panel is skipped."""
    axes_keys = ["groundedness", "completeness", "calibration", "reasoning_quality"]
    axis_label = {"groundedness": "grounded", "completeness": "complete",
                  "calibration": "calibrated", "reasoning_quality": "reasoning"}
    fail = [("mean_n_invented", "invented"), ("mean_n_unsupported", "unsupported"),
            ("mean_n_unaddressed", "unaddressed")]

    have_dist = judge_rows is not None and any(
        r.get("reasoning_quality") is not None for r in judge_rows)
    ncols = 3 if have_dist else 2
    fig, axs = plt.subplots(1, ncols, figsize=(4.4 * ncols, 4.2), squeeze=False)

    # --- panel 1: the four judge axes as scored bars (1-5), colored by score ---
    a = axs[0][0]
    vals = [quality.get(k) for k in axes_keys]
    xs = np.arange(len(axes_keys))
    for xi, v in zip(xs, vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        color = plt.cm.RdYlGn((v - 1) / 4.0)              # 1->red, 5->green
        a.bar(xi, v, color=color, edgecolor="white", width=0.7)
        a.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 2),
                   ha="center", fontsize=9, color="#222")
    a.set_xticks(xs); a.set_xticklabels([axis_label[k] for k in axes_keys], fontsize=10)
    a.set_ylim(1, 5); a.set_yticks(np.arange(1, 6))
    a.set_ylabel("judge score (1 = worst … 5 = best)")
    a.set_title("Reasoning axes", fontsize=10, fontweight="bold", loc="left")
    a.grid(alpha=0.3, axis="y"); a.set_axisbelow(True)

    # --- panel 2: failure-mode rates (lower is better) ---
    a = axs[0][1]
    fvals = [quality.get(k) for k, _ in fail]
    fy = np.arange(len(fail))
    a.barh(fy, [v if v is not None else np.nan for v in fvals], color="#c0504d",
           edgecolor="white")
    for yi, v in zip(fy, fvals):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            a.annotate(f"{v:.2f}", (v, yi), textcoords="offset points", xytext=(3, 0),
                       va="center", fontsize=9, color="#222")
    a.set_yticks(fy); a.set_yticklabels([lab for _, lab in fail], fontsize=10)
    a.invert_yaxis()
    _fmax = max([v for v in fvals if v is not None and not (isinstance(v, float) and np.isnan(v))]
                + [0.01])
    a.set_xlim(0, _fmax * 1.3)
    a.set_xlabel("mean per answer")
    a.set_title("Failure modes (lower better)", fontsize=10, fontweight="bold", loc="left")
    a.grid(alpha=0.3, axis="x"); a.set_axisbelow(True)

    # --- optional panel 3: reasoning-quality score distribution ---
    if have_dist:
        a = axs[0][2]
        scores = [r.get("reasoning_quality") for r in judge_rows
                  if r.get("reasoning_quality") is not None]
        counts = pd.Series(scores).value_counts().reindex(range(1, 6), fill_value=0)
        colors = [plt.cm.RdYlGn((s - 1) / 4.0) for s in range(1, 6)]
        a.bar(range(1, 6), counts.values, color=colors, edgecolor="white")
        a.set_xticks(range(1, 6))
        a.set_xlabel("reasoning-quality score"); a.set_ylabel("answers")
        a.set_title("Reasoning-quality distribution", fontsize=10, fontweight="bold", loc="left")
        a.grid(alpha=0.3, axis="y"); a.set_axisbelow(True)

    n = quality.get("n"); njf = quality.get("n_judge_failed")
    suptitle = title or f"Reasoning quality — {arm}".strip(" —")
    if n is not None:
        suptitle += f"   (n={n}" + (f", {njf} judge-failed excluded" if njf else "") + ")"
    fig.suptitle(suptitle, fontweight="bold", x=0.02, ha="left", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# Columns where LOWER is better (failure modes, cost, unparseable/judge-failures); everything else
# numeric is treated as higher-is-better. Used by style_compare_table to pick which extreme is
# "best" (bold) vs "worst" (italic).
_LOWER_IS_BETTER = {
    "unparseable", "n_judge_failed", "mean_n_invented", "mean_n_unsupported", "mean_n_unaddressed",
    "billable_seconds", "student_billable_seconds", "precompute_billable_seconds",
    "total_billable_seconds",
}
# Columns to NOT highlight (identifiers / constant / redundant with a total).
_NO_HIGHLIGHT = {"n", "instance", "precompute_instance", "technique", "arm", "top_k"}


def style_compare_table(df, *, lower_is_better=None, skip=None, precision=3):
    """Return a pandas Styler for the consolidated Compare table that BOLDS the best value and
    ITALICIZES the worst value in each numeric column — so the eye lands on the winner/loser per
    metric at a glance. Direction-aware: higher-is-better columns bold their max / italicize their
    min; lower-is-better columns (failure modes, cost, unparseable) do the reverse. Identifier and
    constant columns are left untouched.

    df: the Compare DataFrame. lower_is_better / skip: optional overrides of the module defaults.
    Ties (multiple cells equal to the extreme) are all marked."""
    lower = set(lower_is_better if lower_is_better is not None else _LOWER_IS_BETTER)
    skip = set(skip if skip is not None else _NO_HIGHLIGHT)

    def _style_col(col):
        # returns a list of CSS strings aligned to the column's rows
        import pandas as _pd
        s = col
        out = [""] * len(s)
        if col.name in skip or not _pd.api.types.is_numeric_dtype(s):
            return out
        vals = s.astype(float)
        if vals.notna().sum() == 0:
            return out
        hi, lo = vals.max(), vals.min()
        if hi == lo:                      # all equal -> nothing to distinguish
            return out
        best, worst = (lo, hi) if col.name in lower else (hi, lo)
        for i, v in enumerate(vals):
            if _pd.isna(v):
                continue
            if v == best:
                out[i] = "font-weight:700"          # best -> bold
            elif v == worst:
                out[i] = "font-style:italic;color:#777"  # worst -> italic, muted
        return out

    styler = (df.style
              .apply(_style_col, axis=0)
              .format(precision=precision, na_rep="—")
              .set_caption("Consolidated per-arm metrics — <b>bold</b> = best in column, "
                           "<i>italic</i> = worst (direction-aware: cost / failure-mode / "
                           "unparseable columns are lower-is-better)"))
    return styler


def save_fig(fig, name, *, results_dir="../results", dpi=110, ext="png"):
    """Persist a matplotlib figure to the shared results dir under a stable, identifiable name.

    Every notebook saves its plots here so the whole run's visuals live in one place alongside the
    metric JSONs. Name plots with a stage/section prefix so they sort and self-identify, e.g.
    '05_03-accuracy' for logit-KD live (stage 5, notebook 03). Creates results_dir if missing;
    returns the written path. Pass fig=None to fall back to the current figure (plt.gcf()).
    """
    import os, re
    fig = fig or plt.gcf()
    os.makedirs(results_dir, exist_ok=True)
    fname = re.sub(r"[^A-Za-z0-9_.-]", "-", str(name))
    path = os.path.join(results_dir, f"{fname}.{ext}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"saved plot -> {path}")
    return path
