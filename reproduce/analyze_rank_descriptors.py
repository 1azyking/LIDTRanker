"""Recreate individual descriptor coefficients and the inter-descriptor matrix."""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("matrix", type=Path, help="Original screened-sulfide table with matID and avg_rank.")
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = args.archive / "source_data" / "descriptor_analysis"
features = pd.read_csv(source / "fig2c_single_descriptor_spearman.csv").descriptor.tolist()
ranks = pd.read_csv(args.archive / "source_data" / "screening" / "screening_saved_predictions.csv",
                    dtype={"matID": str})
matids = set(ranks.loc[~ranks.is_reference, "matID"])
data = pd.read_csv(args.matrix, dtype={"matID": str})
if data.matID.duplicated().any() or set(data.matID) != matids:
    parser.error("Provide the original table with one row per screened candidate (963 rows).")
columns = features + ["avg_rank"]
missing_columns = set(columns) - set(data)
if missing_columns:
    parser.error(f"Missing original analysis columns: {', '.join(sorted(missing_columns))}")
values = data[columns].apply(pd.to_numeric, errors="raise")
coefficients = values.corr(method="spearman", min_periods=5)
args.output.mkdir(parents=True, exist_ok=True)
coefficients.loc[features, "avg_rank"].rename("spearman_rho").rename_axis("descriptor").to_csv(
    args.output / "fig2c_single_descriptor_spearman.csv")
coefficients.loc[features, features].rename_axis("descriptor").to_csv(
    args.output / "fig_s4_descriptor_spearman_matrix.csv")
