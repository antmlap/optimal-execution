"""Replay fixed schedules on a single instrument's equal-bucket intraday data."""

import argparse
import csv
from datetime import date
from pathlib import Path

import numpy as np


def sessions(filename, steps):
    """Yield (day, pre-trade midpoint, bucket volume), rejecting partial days."""
    with Path(filename).open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames or not {"date", "step", "mid", "volume"} <= set(rows.fieldnames):
            raise ValueError("CSV requires date,step,mid,volume")
        current = None
        data = []
        for row in rows:
            day = date.fromisoformat(row["date"])
            if day != current:
                if current is not None:
                    if day < current or len(data) != steps:
                        raise ValueError(f"unsorted or incomplete day {current}")
                    yield current, *np.asarray(data).T
                data = []
                current = day
            if int(row["step"]) != len(data) or len(data) >= steps:
                raise ValueError(f"steps must be 0..{steps - 1} once each on {day}")
            mid, volume = float(row["mid"]), float(row["volume"])
            if not (np.isfinite(mid) and np.isfinite(volume) and mid > 0 and volume >= 0):
                raise ValueError(f"invalid mid or volume on {day}")
            data.append((mid, volume))
        if not data or len(data) != steps:
            raise ValueError("missing or incomplete final day")
        yield current, *np.asarray(data).T


def shortfall(mid, trades, gamma, eta, spread):
    """Compute the trade proceeds directly, independently of C++ cost moments."""
    quantity = trades.sum()
    prior_sales = np.cumsum(trades) - trades
    execution_price = mid - gamma * prior_sales - spread - eta * len(mid) * trades
    arrival_value = mid[0] * quantity
    return 1e4 * (arrival_value - execution_price @ trades) / arrival_value


def replay(folder, filename, lookback):
    if lookback < 1:
        raise ValueError("lookback must be positive")
    with (folder / "inputs.csv").open() as f:
        cfg = next(csv.DictReader(f))
    n = int(cfg["steps"])
    shares = float(cfg["shares"])
    params = tuple(float(cfg[k]) for k in ("gamma", "eta", "spread"))
    x = np.genfromtxt(folder / "inventory.csv", names=True, delimiter=",")
    if x.shape != (n + 1,) or not np.array_equal(x["step"], np.arange(n + 1)):
        raise ValueError("schedule does not match model")
    for inventory in (x["ac"], x["twap"]):
        if (inventory[0] != shares or inventory[-1] != 0 or
                not np.isfinite(inventory).all() or np.any(np.diff(inventory) > 0)):
            raise ValueError("schedule does not match model")
    ac, twap = -np.diff(x["ac"]), -np.diff(x["twap"])
    history = []
    rows = []
    for day, mid, volume in sessions(filename, n):
        if volume.sum() <= 0:
            raise ValueError(f"zero daily volume on {day}")
        # Do not use today's volume to forecast today's schedule.
        if len(history) == lookback:
            forecast = shares * np.mean(history, axis=0)
            costs = [shortfall(mid, q, *params) for q in (ac, twap, forecast)]
            rows.append((day.isoformat(), *costs))
            history.pop(0)
        history.append(volume / volume.sum())
    if not rows:
        raise ValueError("need at least one session after the lookback")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output folder of a completed C++ study")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--lookback", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("run/replay.csv"))
    args = parser.parse_args()
    if args.csv.resolve() == args.out.resolve():
        parser.error("input and output must be different files")
    try:
        rows = replay(args.folder, args.csv, args.lookback)
    except (ValueError, OSError, KeyError, TypeError, StopIteration) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["date", "ac_bp", "twap_bp", "forecast_vwap_bp"])
        writer.writerows(rows)
    print(f"{len(rows)} replay sessions after {args.lookback} warm-up sessions")
    for label, col in zip(("AC", "TWAP", "Forecast VWAP"), zip(*[r[1:] for r in rows])):
        print(f"{label:14} mean {np.mean(col):9.3f} bp   p95 {np.quantile(col, .95, method='inverted_cdf'):9.3f} bp")


if __name__ == "__main__":
    main()
