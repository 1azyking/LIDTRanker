"""Compare saved screening rankings to the reported candidate table."""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
args = parser.parse_args()
root = args.archive
rankings = pd.read_csv(root / "source_data" / "screening" / "screening_saved_predictions.csv")
si = pd.read_csv(root / "source_data" / "si_table_s9_screening_candidates.csv")
si = si.loc[si["Rank"].between(1, 111), "Database ID"].tolist()
for key in ["rank_by_mean_score", "rank_by_mean_rank"]:
    baseline = rankings.loc[rankings["is_reference"], key].item()
    subset = rankings.loc[rankings["in_si_ncs_list"]].sort_values(key).database_id.tolist()
    print(f"{key}: {baseline - 1} compounds above reference; "
          f"{sum(x == y for x, y in zip(si, subset))}/{len(si)} SI list positions match.")
