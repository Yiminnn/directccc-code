"""Summarize the archived simulation metrics, resampling whole replicates."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def interval(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(x), size=(10000, len(x)))
    lo, hi = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
    return x.mean(), lo, hi


def summarize(metrics):
    for study, data in metrics[metrics.rule == "neutral"].groupby("set"):
        ap = data.pivot(index="rep", columns=["method", "beta"], values="ap")
        for method, rows in data.groupby("method"):
            row = {"set": study, "method": method}
            for beta, value in rows.groupby("beta").ap.mean().items():
                row[f"AP_{beta:g}"] = value
            direction = rows[rows.beta == 1].sort_values("rep").dir_acc.dropna()
            row["n_direction"] = len(direction)
            row["direction"], row["dir_low"], row["dir_high"] = interval(direction)
            diff = (ap["PM"] - ap[method]).reindex(columns=[0.25, 0.5, 1.0])
            paired = diff.dropna().mean(axis=1)
            row["n_paired"] = len(paired)
            row["PM_minus_method"], row["diff_low"], row["diff_high"] = interval(paired)
            yield row


if __name__ == "__main__":
    metrics = pd.read_csv(Path(__file__).with_name("replicates.csv"))
    pd.DataFrame(summarize(metrics)).to_csv(sys.stdout, index=False, float_format="%.6f")
