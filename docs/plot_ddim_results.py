"""Plot DDIM sampling results transcribed from DiT_CFD_infer.out."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Each record: calls, elapsed seconds, RMSE u/v/speed/p, median |div u|, median momentum residual.
data = {
    "Sudden contraction": [
        dict(calls=20, time=1.749, u=.0858139, v=.0121350, speed=.0849079, p=.0097989, div=.292485, mom=349.392),
        dict(calls=15, time=1.691, u=.0858810, v=.0119216, speed=.0849978, p=.00950243, div=.288971, mom=345.275),
        dict(calls=10, time=None,  u=.0880851, v=.0118856, speed=.0871183, p=.00914971, div=.288032, mom=342.539),
        dict(calls=5,  time=1.521, u=.0992387, v=.0128166, speed=.0980907, p=.00920256, div=.302817, mom=341.85016),
    ],
    "Wall bump": [
        dict(calls=20, time=2.169, u=.0271207, v=.00782091, speed=.0270148, p=.00632151, div=.118629, mom=247.73575, mismatch=True),
        dict(calls=15, time=2.071, u=.0263918, v=.00752971, speed=.0262892, p=.00604934, div=.116384, mom=209.43243),
        dict(calls=5,  time=1.565, u=.0244241, v=.00645984, speed=.0243254, p=.0055969, div=.112881, mom=210.14935),
    ],
    "Flow past cylinder": [
        dict(calls=20, time=1.724, u=.0100468, v=.00327647, speed=.00991141, p=.00243542, div=.049195, mom=3.99709),
        dict(calls=5,  time=1.668, u=.00909437, v=.00319821, speed=.00901946, p=.00226037, div=.0470187, mom=4.01259),
    ],
}

colors = {
    "Sudden contraction": "#2166ac",
    "Wall bump": "#1b9e77",
    "Flow past cylinder": "#d95f02",
}
markers = {"Sudden contraction": "o", "Wall bump": "s", "Flow past cylinder": "^"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.titlesize": 15,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.8))
fig.suptitle("DDIM sampling trade-offs across CFD cases", fontweight="bold", y=.985)
fig.text(.5, .948,
         "All logged points are plotted; wall-bump 20-call run requested Re=1.18156, reference Re=1.39608.",
         ha="center", va="bottom", fontsize=8.5, color="#444444")

panels = [
    ("uv", "Velocity component RMSE", "RMSE (m/s)"),
    ("speed", "Speed RMSE", "RMSE (m/s)"),
    ("p", "Pressure RMSE", "RMSE (Pa)"),
    ("div", "Median interior divergence", r"Median $|\nabla\cdot u|$ (s$^{-1}$)"),
    ("mom", "Median interior momentum residual", r"Median magnitude (m/s$^2$)"),
    ("time", "Inference time", "Sampling + VAE decode (s)"),
]

for ax, (key, title, ylabel) in zip(axs.flat, panels):
    for name, records in data.items():
        col, marker = colors[name], markers[name]
        pts_all = [d for d in records if key != "time" or d["time"] is not None]
        pts_all.sort(key=lambda d: d["calls"])
        if key == "uv":
            for component, style, mk, label in [("u", "-", marker, "u"), ("v", "--", "x", "v")]:
                pts = [d for d in pts_all if d[component] is not None]
                ax.plot([d["calls"] for d in pts], [d[component] for d in pts],
                        color=col, linestyle=style, marker=mk, linewidth=1.7, markersize=5,
                        label=f"{name} ({label})")
        else:
            pts = pts_all
            ys = [d[key] if key != "time" else d["time"] for d in pts]
            ax.plot([d["calls"] for d in pts], ys, color=col, marker=marker,
                    linewidth=1.8, markersize=5, label=name)
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.set_xlabel("Total DiT model calls")
    ax.set_ylabel(ylabel)
    ax.set_xticks([5, 10, 15, 20])
    ax.grid(True, color="#d9dee5", linewidth=.65, alpha=.85)
    ax.set_axisbelow(True)

# Shared legends: dataset color/shape and u/v line style.
case_handles = [Line2D([0], [0], color=colors[n], marker=markers[n], lw=1.8, label=n) for n in data]
style_handles = [Line2D([0], [0], color="#333333", marker="o", lw=1.7, label="u component (solid)"),
                 Line2D([0], [0], color="#333333", marker="x", lw=1.7, linestyle="--", label="v component (dashed)")]
fig.legend(handles=case_handles + style_handles, loc="lower center",
           bbox_to_anchor=(.5, .015), ncol=3, frameon=False, columnspacing=1.8, handlelength=2.4)
fig.subplots_adjust(left=.075, right=.99, bottom=.19, top=.89, hspace=.36, wspace=.30)
fig.savefig("images/ddim_sampling_comparison.png", dpi=240, bbox_inches="tight", facecolor="white")
fig.savefig("images/ddim_sampling_comparison.svg", bbox_inches="tight", facecolor="white")
fig.savefig("images/images.png", dpi=240, bbox_inches="tight", facecolor="white")
