#!/usr/bin/env python3
"""Plot DDIM step-count results for the CFD cases.

Run from the repository root:
    python3 docs/plot_ddim_step_sweep.py

Writes a PNG and SVG to images/ddim_step_sweep.*. Empty table entries are
omitted, so additional cases can be filled in as results become available.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# One record per DDIM step count. Use None for unavailable measurements.
RESULTS = {
    "Lid Driven": [
        dict(steps=1000, time=15.875, u=0.142917, v=0.134637, p=0.046853, div=0.13596, mom=0.0498726),
        dict(steps=500, time=6.799, u=0.120949, v=0.112977, p=0.04164, div=0.118095, mom=0.0467131),
        dict(steps=250, time=4.023, u=0.106243, v=0.103233, p=0.0383253, div=0.115768, mom=0.04877),
        dict(steps=125, time=2.883, u=0.0987369, v=0.103758, p=0.0368012, div=0.11265, mom=0.05938),
        dict(steps=65, time=2.449, u=0.0972813, v=0.110962, p=0.0376566, div=0.118613, mom=0.0743666),
        dict(steps=10, time=1.558, u=0.106593, v=0.157011, p=0.0416919, div=0.174585, mom=0.136009),
    ],
    "Wall Barrier": [
        dict(steps=1000, time=10.897, u=41.1706, v=54.8424, p=27.4582, div=42.51248, mom=1981.0957),
        dict(steps=500, time=7.698, u=40.7343, v=52.9064, p=25.4964, div=39.64968, mom=1882.32983),
        dict(steps=250, time=3.954, u=40.3136, v=50.8228, p=22.7755, div=39.76204, mom=1690.80664),
        dict(steps=125, time=2.684, u=40.0072, v=48.3949, p=20.3664, div=40.5291, mom=1627.1),
        dict(steps=65, time=2.121, u=40.0867, v=47.3992, p=18.6493, div=39.58305, mom=1779.59253),
        dict(steps=10, time=1.646, u=41.9128, v=52.0645, p=16.0931, div=37.9026, mom=3292.62),
    ],
    "Inlet Outlet": [
        dict(steps=1000, time=17.183, u=8.52197, v=4.73846, p=0.0797536, div=9.29734, mom=134.516),
        dict(steps=500, time=12.373, u=8.16419, v=4.73267, p=0.0762754, div=9.17131, mom=141.188),
        dict(steps=250, time=8.209, u=7.50322, v=4.55348, p=0.0680351, div=8.92703, mom=139.839),
        dict(steps=125, time=4.158, u=6.59036, v=3.76903, p=0.055658, div=7.84126, mom=116.528),
        dict(steps=65, time=2.27, u=5.63553, v=2.86606, p=0.0444931, div=6.06314, mom=111.492),
        dict(steps=10, time=2.047, u=5.53893, v=3.56527, p=0.0365558, div=8.39105, mom=238.213),
    ],
    "Flow Past Cylinder": [],
    "Backward Facing Step": [],
}

METRICS = [
    ("time", "Inference time", "Seconds"),
    ("u", "Velocity RMSE: u", "RMSE"),
    ("v", "Velocity RMSE: v", "RMSE"),
    ("p", "Pressure RMSE", "RMSE"),
    ("div", "Divergence", "div"),
    ("mom", "Momentum residual", "mom res"),
]
COLORS = {"Lid Driven": "#2878B5", "Wall Barrier": "#E07A21", "Inlet Outlet": "#31966B"}
MARKERS = ["o", "s", "D", "^", "v", "P"]


def main():
    cases = [(name, rows) for name, rows in RESULTS.items() if rows]
    if not cases:
        raise SystemExit("No results to plot yet. Add data to RESULTS first.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(len(cases), len(METRICS), figsize=(15, 3.4 * len(cases)))
    fig.suptitle("DDIM steps: speed, accuracy, and physics residuals", fontsize=16, fontweight="bold", y=0.995)
    axes = np.atleast_2d(axes)

    for row, (case, records) in enumerate(cases):
        records = sorted(records, key=lambda item: item["steps"], reverse=True)
        steps = [d["steps"] for d in records]
        for col, (key, title, ylabel) in enumerate(METRICS):
            ax = axes[row, col]
            values = [d.get(key) for d in records]
            points = [(s, v) for s, v in zip(steps, values) if v is not None]
            if points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, color=COLORS.get(case, "#555555"), marker=MARKERS[row],
                        linewidth=1.9, markersize=5, markeredgecolor="white", markeredgewidth=.5)
                # Label exact values without cluttering the plotted points.
                for x, y in points:
                    ax.annotate(f"{y:g}", (x, y), xytext=(0, 6), textcoords="offset points",
                                ha="center", fontsize=7, color="#444444")
            ax.set_xscale("log")
            ax.set_xticks([10, 65, 125, 250, 500, 1000], labels=["10", "65", "125", "250", "500", "1000"])
            ax.set_xlim(7, 1400)
            ax.invert_xaxis()  # fewer steps toward the right: the faster end of the sweep
            ax.grid(True, color="#dce2e8", linewidth=.7)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, loc="left", fontweight="semibold")
            if col == 0:
                ax.set_ylabel(f"{case}\n{ylabel}", fontweight="semibold")
            else:
                ax.set_ylabel(ylabel)
            ax.set_xlabel("DDIM steps (fewer →)")

    fig.text(.5, .015, "Each row is an independent CFD case; lower values are better. Blank cases are omitted until data is added.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .04, 1, .97), h_pad=1.7, w_pad=1.0)

    output = Path("images")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "ddim_step_sweep.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(output / "ddim_step_sweep.svg", bbox_inches="tight", facecolor="white")
    print(f"Saved {output / 'ddim_step_sweep.png'} and {output / 'ddim_step_sweep.svg'}")


if __name__ == "__main__":
    main()
