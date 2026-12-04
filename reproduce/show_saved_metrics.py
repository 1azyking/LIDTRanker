"""Summarize preserved sulfide–selenide outputs without training a model."""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
args = parser.parse_args()
root = args.archive / "source_data" / "selenide_evaluation"
parts = [pd.read_csv(p).assign(run=p.parent.name) for p in sorted(root.glob("*/metrics.csv"))]
frame = pd.concat(parts, ignore_index=True)
frame = frame[frame.strategy.isin(["s_only", "se_only", "joint"])]
stats = frame.groupby(["model", "strategy", "test_system"])[["pacc", "spc"]].agg(["mean", "std", "count"])
print(stats.to_string(float_format=lambda n: f"{n:.6f}"))
