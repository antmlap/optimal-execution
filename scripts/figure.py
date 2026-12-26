"""Plot inventory and the modeled efficient frontier from an execution run."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def draw(folder):
    def load(name):
        return np.genfromtxt(folder / name, names=True, delimiter=",")
    inventory = load("inventory.csv")
    frontier = load("frontier.csv")
    with (folder / "costs.csv").open() as f:
        rows = list(csv.DictReader(f))

    ink = "#142638"
    colors = ["#006d66", "#cf5828", "#4566ad"]
    labels = ["Almgren–Chriss", "TWAP", "Forecast VWAP"]
    styles = ["-", "--", ":"]
    plt.rcParams.update({"text.color": ink, "font.size": 10, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "svg.hashsalt": "execution",
                         "svg.fonttype": "none", "font.family": "DejaVu Sans"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.0))
    fig.subplots_adjust(left=.08, bottom=.17, right=.97, top=.73, wspace=.32)
    fig.text(.028, .905, "What does lower execution risk cost?", size=19, weight="bold")
    for ax, title in zip((left, right), ("Remaining inventory", "Expected shortfall vs. risk")):
        ax.set_title(title, loc="left", pad=13, size=13, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(color="#dde4e8", linewidth=.8)
        ax.set_axisbelow(True)
    for row, color, label, style in zip(rows, colors, labels, styles):
        q = inventory[row["strategy"].lower()]
        left.plot(inventory["step"], q / q[0], color=color, linestyle=style, linewidth=2.8, label=label)
        right.scatter(float(row["sd_bp"]), float(row["expected_bp"]), color=color, s=84,
                      zorder=3, edgecolor="white", linewidth=1.4)
    left.set(xlim=(0, inventory["step"][-1]), ylim=(-.01, 1.02), xlabel="Completed slices")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    floor = min(float(row["expected_bp"]) for row in rows)
    ceiling = max(float(row["expected_bp"]) for row in rows)
    gap = max(ceiling - floor, .1 * floor, .01)
    right.plot(frontier["sd_bp"], frontier["expected_bp"], color="#8097a4", linewidth=2)
    right.set(ylim=(floor - gap * .2, ceiling + .6 * gap),
              xlabel="Standard deviation (bp)", ylabel="Expected shortfall (bp)")
    right.autoscale(enable=True, axis="x")
    # Trim the costly end of the frontier while retaining all benchmark points.
    points = [float(row["sd_bp"]) for row in rows]
    width = max(max(points) - min(points), .1 * max(points), .1)
    right.set_xlim(max(-.01, min(points) - width * .31), max(points) + width * .16)
    for ax in (left, right):
        ax.xaxis.labelpad = 9
    handles, names = left.get_legend_handles_labels()
    fig.legend(handles, names, ncol=3, frameon=False, loc="upper right",
               bbox_to_anchor=(.986, .976), handlelength=2.5, columnspacing=1.5)
    fig.savefig(folder / "study.svg", metadata={"Date": None})
    plt.close(fig)
    svg = folder / "study.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
