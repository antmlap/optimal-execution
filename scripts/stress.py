"""Measure model misspecification with the original execution schedule frozen."""

import csv
from pathlib import Path
import sys

import numpy as np


def objective(x, cfg, eta, sigma):
    n = len(x) - 1
    q = -np.diff(x)
    permanent = cfg["gamma"] * (cfg["shares"] - x[:-1])
    expected = q @ (cfg["spread"] + permanent + eta * n * q)
    variance = (x[1:] @ x[1:]) * sigma**2 / n
    return (expected + cfg["lambda"] * variance) * 1e4 / (cfg["spot"] * cfg["shares"])


def study(folder):
    cfg = np.genfromtxt(folder / "inputs.csv", names=True, delimiter=",")
    x = np.genfromtxt(folder / "inventory.csv", names=True, delimiter=",")
    rows = []
    for eta_factor in (.5, 1., 2., 4.):
        for sigma_factor in (.5, 1., 2.):
            eta, sigma = eta_factor * cfg["eta"], sigma_factor * cfg["sigma"]
            if eta * cfg["steps"] <= cfg["gamma"] / 2:
                continue  # Outside the assumed convex cost model.
            fixed = objective(x["ac"], cfg, eta, sigma)
            twap = objective(x["twap"], cfg, eta, sigma)
            rows.append((eta_factor, sigma_factor, fixed, twap, fixed - twap))
    with (folder / "stress.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["eta_multiple", "sigma_multiple", "fixed_ac_objective_bp", "twap_objective_bp", "gap_bp"])
        out.writerows(rows)
    return rows


if __name__ == "__main__":
    study(Path(sys.argv[1]))
