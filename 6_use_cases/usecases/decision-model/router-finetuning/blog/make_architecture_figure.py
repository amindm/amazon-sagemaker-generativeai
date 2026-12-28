#!/usr/bin/env python3
"""Render the end-to-end architecture diagram for the blog.

    python blog/make_architecture_figure.py   ->  blog/assets/architecture.png

Three lanes, left to right: data generation on Amazon Bedrock; a single-GPU Amazon SageMaker
training job (prepare -> fine-tune -> calibrate -> evaluate); and serving + monitoring. Artifacts
move between lanes through Amazon S3.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets", "architecture.png")

LANES = [
    ("Amazon Bedrock\n(data generation)", "#EEF3FB", "#4C78A8", [
        "Workload spec\n(routing taxonomy)",
        "Generate requests\n(frontier model)",
        "Label + verify\n(stronger frontier model)",
        "Gold dataset\ntrain / cal / dev",
    ]),
    ("Amazon SageMaker\ntraining job (1 GPU)", "#FDF0E6", "#F58518", [
        "Prepare",
        "Fine-tune\ninit_from: LoRA +\npointer head, frozen-KL",
        "Calibrate\ntemperature + isotonic",
        "Evaluate\nacc / ECE / coverage",
    ]),
    ("Serving + monitoring", "#EAF4EC", "#54A24B", [
        "Decision model\n(serve, ~1 fwd pass)",
        "Gateway routes on\nthresholded confidence",
        "Log decisions +\nconfidence",
        "Monitor &\nrecalibrate",
    ]),
]

BW, BH, GX = 3.0, 1.15, 3.9          # box width/height, x gap
X0 = 3.2                              # left margin for lane labels
LANE_Y = {0: 6.2, 1: 3.6, 2: 1.0}    # top to bottom


def box(ax, x, y, text, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=face, ec=edge, lw=1.6))
    ax.text(x + BW / 2, y + BH / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x1, y1, x2, y2, color="#555555", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=16, lw=1.6, color=color))


def main():
    fig, ax = plt.subplots(figsize=(14, 7.2))
    for li, (label, face, edge, boxes) in enumerate(LANES):
        y = LANE_Y[li]
        ax.text(0.1, y + BH / 2, label, ha="left", va="center", fontsize=10,
                fontweight="bold", color=edge)
        for bi, text in enumerate(boxes):
            x = X0 + bi * GX
            box(ax, x, y, text, face, edge)
            if bi > 0:
                arrow(ax, x - GX + BW, y + BH / 2, x, y + BH / 2)

    # S3 hand-offs between lanes (last box of a lane -> first box of the next)
    def center_bottom(li, bi):
        return X0 + bi * GX + BW / 2, LANE_Y[li]

    def center_top(li, bi):
        return X0 + bi * GX + BW / 2, LANE_Y[li] + BH

    for src, dst in ((0, 1), (1, 2)):
        x1, y1 = center_bottom(src, 3)
        x2, y2 = center_top(dst, 0)
        arrow(ax, x1, y1, x2, y2, color="#1F77B4")
        ax.text((x1 + x2) / 2 + 0.2, (y1 + y2) / 2, "Amazon S3", fontsize=8.5,
                style="italic", color="#1F77B4", ha="left", va="center")

    # monitoring feedback loop: monitor -> (recalibrate feeds back to calibrate)
    xm, ym = X0 + 3 * GX + BW / 2, LANE_Y[2] + BH
    xc, yc = X0 + 2 * GX + BW / 2, LANE_Y[1]
    ax.add_patch(FancyArrowPatch((xm, ym), (xc, yc), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.3, color="#54A24B", linestyle=(0, (4, 3)),
                                 connectionstyle="arc3,rad=-0.25"))
    ax.text(xm + 0.3, ym + 0.9, "periodic recalibration\non real traffic", fontsize=8.5,
            style="italic", color="#54A24B", ha="left")

    ax.set_xlim(0, X0 + 4 * GX)
    ax.set_ylim(0.2, 8.2)
    ax.axis("off")
    ax.set_title("End-to-end: generate on Bedrock, fine-tune + calibrate on SageMaker, serve with "
                 "thresholded confidence", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
