"""
figure 6.py
-----------
Figure 6: ML refinement performance vs SNR (4-QAM, 2 targets).
  Panel a: Range  — top: MAE_R lines / bottom: error reduction % bars
  Panel b: Velocity — top: MAE_V lines / bottom: error reduction % bars

Two layouts exported:
  fig  — 1×2 double-column (7.16 in)
  fig2 — 2×1 single-column (3.5 in)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

# ── 1. Data ───────────────────────────────────────────────────────────────────
SNR = np.array([8, 12, 16, 20])

mae_r     = np.array([2.88e-3, 1.77e-3, 1.36e-3, 1.06e-3])
mae_r_ml  = np.array([2.82e-3, 1.65e-3, 1.12e-3, 7.78e-4])
mae_r_qf  = np.array([2.86e-3, 1.76e-3, 1.34e-3, 1.03e-3])

mae_v     = np.array([1.16e-3, 7.85e-4, 5.80e-4, 4.16e-4])
mae_v_ml  = np.array([1.14e-3, 7.36e-4, 5.02e-4, 3.20e-4])
mae_v_qf  = np.array([1.16e-3, 7.82e-4, 5.69e-4, 4.09e-4])

r_ml = np.array([2.20,  7.10, 17.50, 26.50])
r_qf = np.array([0.70,  0.80,  1.70,  2.50])
v_ml = np.array([2.00,  6.20, 13.30, 23.10])
v_qf = np.array([0.30,  0.30,  1.90,  1.80])

# ── 2. IEEE double-column style ───────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "Arial",
    "font.size":          8,
    "axes.labelsize":     8,
    "axes.titlesize":     8,
    "legend.fontsize":    7,
    "xtick.labelsize":    7,
    "ytick.labelsize":    7,
    "axes.linewidth":     0.5,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "xtick.minor.width":  0.35,
    "ytick.minor.width":  0.35,
    "xtick.major.size":   2.5,
    "ytick.major.size":   2.5,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
})

COL_ORIG   = "#1f77b4"
COL_ML     = "#d46a1a"
COL_QF     = "#3a7d44"
COL_ML_BAR = "#f0a868"
COL_QF_BAR = "#72c285"


def draw_bar_2d5(ax, x_c, height, width, color, dx, dy):
    """Pseudo-3D (2.5D) bar with front / top / side faces."""
    c = np.array(mcolors.to_rgb(color))
    c_top  = tuple(np.clip(c + 0.18, 0, 1))
    c_side = tuple(c * 0.58)
    l, r, b, t = x_c - width / 2, x_c + width / 2, 0, height
    for verts, fc in [
        ([(l, b), (r, b), (r, t), (l, t)],                        color),
        ([(l, t), (r, t), (r + dx, t + dy), (l + dx, t + dy)],   c_top),
        ([(r, b), (r + dx, b + dy), (r + dx, t + dy), (r, t)],   c_side),
    ]:
        ax.add_patch(Polygon(verts, closed=True,
                             facecolor=fc, edgecolor="none", zorder=3))


# ── 3. Figure layout ──────────────────────────────────────────────────────────
fig = plt.figure(figsize=(7.16, 3.4), dpi=300)
# height_ratios=[1,1]: equal height for MAE and bar rows
gs = GridSpec(2, 2, figure=fig,
              height_ratios=[1, 1], hspace=0, wspace=0.42)

x  = np.arange(len(SNR))
bw = 0.36

panel_info = [
    {
        "mae_orig": mae_r,    "mae_ml": mae_r_ml, "mae_qf": mae_r_qf,
        "red_ml":   r_ml,     "red_qf": r_qf,
        "mae_label": "MAE",
        "annot": "Range",     "panel": "a",
    },
    {
        "mae_orig": mae_v,    "mae_ml": mae_v_ml, "mae_qf": mae_v_qf,
        "red_ml":   v_ml,     "red_qf": v_qf,
        "mae_label": "MAE",
        "annot": "Velocity",  "panel": "b",
    },
]


def draw_panel_pair(ax_top, ax_bot, info, show_legend=False):
    """Draw one panel pair (MAE lines on ax_top, bars on ax_bot)."""
    # ── Top: MAE curves ───────────────────────────────────────────────────
    line_styles = [
        (info["mae_orig"], COL_ORIG, "o", "-", 5),
        (info["mae_ml"],   COL_ML,   "s", "-", 7),
        (info["mae_qf"],   COL_QF,   "^", "-", 6),
    ]
    for vals, c, mk, ls, zo in line_styles:
        ax_top.semilogy(x, vals, color=c, linewidth=1.0, linestyle=ls,
                        marker=mk, markersize=6.5,
                        markerfacecolor="white", markeredgewidth=0.6,
                        zorder=zo)

    ax_top.set_yscale("log")
    ax_top.set_ylabel(info["mae_label"], labelpad=4)
    ax_top.tick_params(axis="y", width=0.5, length=2.5)
    ax_top.grid(True, which="major", linewidth=0.4, alpha=0.28, zorder=0)
    ax_top.grid(True, which="minor", linewidth=0.25, alpha=0.13, zorder=0)
    ax_top.minorticks_on()
    ax_top.set_axisbelow(True)

    # Dashed separator; hide x-tick labels of top subplot
    ax_top.spines["bottom"].set_visible(True)
    ax_top.spines["bottom"].set_linestyle((0, (4, 3)))
    ax_top.spines["bottom"].set_linewidth(0.7)
    ax_top.spines["bottom"].set_color("#555555")
    ax_top.tick_params(bottom=False, labelbottom=False)
    for sp in ["left", "right", "top"]:
        ax_top.spines[sp].set_linewidth(0.5)

    # Panel label + annotation side by side at top-left
    ax_top.text(0.02, 1.0, info["panel"],
                transform=ax_top.transAxes,
                fontsize=8, fontweight="bold",
                va="bottom", ha="left", clip_on=False)
    ax_top.text(0.10, 1.0, info["annot"],
                transform=ax_top.transAxes,
                fontsize=7, va="bottom", ha="left", clip_on=False)

    # ── Bottom: reduction % bars ──────────────────────────────────────────
    ymax_bar = max(info["red_ml"].max(), info["red_qf"].max())
    dx_3d = bw * 0.30
    dy_3d = ymax_bar * 0.055

    for xi, h_ml, h_qf in zip(x, info["red_ml"], info["red_qf"]):
        draw_bar_2d5(ax_bot, xi - bw / 2, h_ml, bw, COL_ML_BAR, dx_3d, dy_3d)
        draw_bar_2d5(ax_bot, xi + bw / 2, h_qf, bw, COL_QF_BAR, dx_3d, dy_3d)

    ax_bot.set_xlim(-0.55, len(SNR) - 0.45)
    ax_bot.set_ylim(0, ymax_bar + dy_3d * 2)
    ax_bot.set_ylabel("Reduction (%)", labelpad=4)
    ax_bot.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
    ax_bot.tick_params(axis="y", width=0.5, length=2.5)
    ax_bot.grid(True, which="major", linewidth=0.4, alpha=0.28, zorder=0)
    ax_bot.set_axisbelow(True)

    ax_bot.spines["top"].set_visible(False)
    for sp in ["left", "right", "bottom"]:
        ax_bot.spines[sp].set_linewidth(0.5)

    # x-axis labels only on bottom subplot
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(SNR)
    ax_bot.set_xlabel("SNR (dB)")

    # ── Legend ────────────────────────────────────────────────────────────
    if show_legend:
        ax_top.legend(
            handles=[
                Line2D([0], [0], color=COL_ORIG, lw=1.0, marker="o",
                       markersize=6.5, markerfacecolor="white",
                       markeredgewidth=0.6, label="Original"),
                Line2D([0], [0], color=COL_ML, lw=1.0, marker="s",
                       markersize=6.5, markerfacecolor="white",
                       markeredgewidth=0.6, label="ML refinement"),
                Line2D([0], [0], color=COL_QF, lw=1.0, marker="^",
                       markersize=6.5, markerfacecolor="white",
                       markeredgewidth=0.6, label="Quadratic fitting"),
            ],
            loc="upper right", fontsize=7,
            frameon=True, framealpha=0.85, edgecolor="none",
            handlelength=1.4, handletextpad=0.4,
        )
        ax_bot.legend(
            handles=[
                Patch(facecolor=COL_ML_BAR, edgecolor="none",
                      label="ML reduc. (%)"),
                Patch(facecolor=COL_QF_BAR, edgecolor="none",
                      label="QF reduc. (%)"),
            ],
            loc="upper left", fontsize=7,
            frameon=True, framealpha=0.85, edgecolor="none",
            handlelength=1.2, handletextpad=0.4,
        )


# ── Double-column figure (1×2) ────────────────────────────────────────────────
for col, info in enumerate(panel_info):
    ax_top = fig.add_subplot(gs[0, col])
    ax_bot = fig.add_subplot(gs[1, col], sharex=ax_top)
    draw_panel_pair(ax_top, ax_bot, info, show_legend=(col == 0))



# ── 5. Export (double-column) ─────────────────────────────────────────────────
fig.tight_layout(pad=0.0)
fig.savefig("figure_9_double.pdf", bbox_inches="tight", pad_inches=0.01)

# ── 6. Single-column figure (2×1, shorter subplot height) ────────────────────
# Each subplot ≈ 0.82" (vs double-col ≈ 1.43"), using nested GridSpec.
# Outer: 2 rows (Range pair / Velocity pair), hspace=0.35 between pairs.
# Inner each pair: 2 rows, hspace=0 with dashed separator.
fig2 = plt.figure(figsize=(3.5, 4.5), dpi=300)
outer2 = GridSpec(2, 1, figure=fig2, hspace=0.35)

for row, info in enumerate(panel_info):
    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer2[row],
                                    hspace=0, height_ratios=[1, 1])
    ax_top = fig2.add_subplot(inner[0])
    ax_bot = fig2.add_subplot(inner[1], sharex=ax_top)
    draw_panel_pair(ax_top, ax_bot, info, show_legend=(row == 0))


fig2.tight_layout(pad=0.0)
fig2.savefig("figure_9.pdf", bbox_inches="tight", pad_inches=0.01)
plt.show()
