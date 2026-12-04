"""Search descriptor formulas using the published notebook's operation set."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ========= 工具函数 =========
def calc_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)

    if mask.sum() < 5:
        return np.nan

    corr, _ = spearmanr(x[mask], y[mask])

    return corr


def dedup_formulas_by_val_corr(
    df_input: pd.DataFrame,
    corr_threshold: float = 0.95,
    use_abs_corr: bool = True,
    val_col: str = "val",
    score_col: str = "abs_spearman",
):
    """
    根据 formula 的 val 之间的 Spearman 相关性去重。
    如果两个 formula 的 val 相关性高于阈值，仅保留 abs_spearman 更高的那个。
    """

    df_in = df_input.copy()

    # 按目标相关性从高到低，保证先遇到的一定是当前组里更好的 formula
    df_in = df_in.sort_values(score_col, ascending=False).reset_index(drop=True)

    vals = np.vstack(df_in[val_col].apply(np.asarray).to_numpy())

    # 每个 formula 的 val 转成 rank 后，用 Pearson corr 等价于 Spearman corr
    ranks = pd.DataFrame(vals.T).rank(axis=0, method="average").to_numpy()

    corr_mat = np.corrcoef(ranks, rowvar=False)

    if use_abs_corr:
        sim_mat = np.abs(corr_mat)
    else:
        sim_mat = corr_mat

    n = len(df_in)
    keep = np.ones(n, dtype=bool)

    for i in range(n):
        if not keep[i]:
            continue

        # 删除后面与当前 formula 高度相似的 formula
        redundant = sim_mat[i] >= corr_threshold
        redundant[:i + 1] = False
        keep[redundant] = False

    dedup_df = df_in.loc[keep].reset_index(drop=True)

    return dedup_df, pd.DataFrame(
        corr_mat,
        index=df_in["formula"],
        columns=df_in["formula"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="Original table with matID, descriptors and avg_rank.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--composition-only", action="store_true")
    args = parser.parse_args()
    df = pd.read_csv(args.matrix)
    if len(df) != 963 or df["matID"].duplicated().any() or "avg_rank" not in df:
        parser.error("Expected the original 963-row analysis table and its avg_rank target.")
    if args.composition_only:
        df = df.drop(columns=["bandgap_alignn", "eform_alignn", "maxRefr"])
    feature_cols = [name for name in df if name not in ("matID", "avg_rank")]
    X = df[feature_cols]
    y = df["avg_rank"].to_numpy()
    results = []
    eps = 1e-12

    # ========= 单变量 =========
    for f in feature_cols:

        x = df[f]

        transforms = {
            f"{f}": x,
            f"abs({f})": np.abs(x),
        }

        for name, val in transforms.items():

            corr = calc_spearman(val, y)

            results.append({
                "formula": name,
                "spearman": corr,
                "abs_spearman": abs(corr),
                "features": (f,),
                "val": np.array(val)
            })


    # ========= 双变量组合 =========
    for f1, f2 in combinations(feature_cols, 2):

        x1 = df[f1]
        x2 = df[f2]

        exprs = {
            f"{f1}+{f2}": x1 + x2,
            f"{f1}-{f2}": x1 - x2,
            f"{f1}*{f2}": x1 * x2,
            f"{f1}/{f2}": x1 / (x2 + eps),

            f"{f1}+log({f2})": x1 + np.log(np.abs(x2) + eps),
            f"log({f1})+log({f2})": np.log(np.abs(x1) + eps) + np.log(np.abs(x2) + eps),

            f"{f1}*log({f2})": x1 * np.log(np.abs(x2) + eps),
        }

        for name, val in exprs.items():

            corr = calc_spearman(val, y)

            results.append({
                "formula": name,
                "spearman": corr,
                "abs_spearman": abs(corr),
                "features": (f1, f2),
                "val": np.array(val)
            })

    # ========= 三变量组合 =========
    for f1, f2, f3 in combinations(feature_cols, 3):

        x1 = pd.to_numeric(df[f1], errors="coerce")
        x2 = pd.to_numeric(df[f2], errors="coerce")
        x3 = pd.to_numeric(df[f3], errors="coerce")

        exprs = {
            # ---- linear / additive ----
            f"{f1}+{f2}+{f3}": x1 + x2 + x3,
            f"{f1}+{f2}-{f3}": x1 + x2 - x3,
            f"{f1}-{f2}-{f3}": x1 - x2 - x3,

            # ---- product / ratio ----
            f"{f1}*{f2}*{f3}": x1 * x2 * x3,
            f"({f1}*{f2})/{f3}": (x1 * x2) / (x3 + eps),
            f"{f1}/({f2}*{f3})": x1 / (x2 * x3 + eps),
            f"({f1}+{f2})/{f3}": (x1 + x2) / (x3 + eps),
            f"{f1}/({f2}+{f3})": x1 / (x2 + x3 + eps),

            # ---- normalized contrast ----
            f"({f1}-{f2})/({f1}+{f2}+{f3})":
                (x1 - x2) / (x1 + x2 + x3 + eps),

            f"({f1}-{f2})/({f3})":
                (x1 - x2) / (x3 + eps),

            f"({f1}-{f2})/({f1}+{f2}+eps)":
                (x1 - x2) / (x1 + x2 + eps),

            # ---- geometric-like ----
            f"sqrt(abs({f1}*{f2}))/{f3}":
                np.sqrt(np.abs(x1 * x2)) / (x3 + eps),

            f"{f1}*sqrt(abs({f2}))/{f3}":
                x1 * np.sqrt(np.abs(x2)) / (x3 + eps),

            f"sqrt(abs({f1}*{f2}*{f3}))":
                np.sqrt(np.abs(x1 * x2 * x3)),

            # ---- log-ratio ----
            f"log(abs({f1})+eps)+log(abs({f2})+eps)-log(abs({f3})+eps)":
                np.log(np.abs(x1) + eps)
                + np.log(np.abs(x2) + eps)
                - np.log(np.abs(x3) + eps),

            f"log(abs(({f1}*{f2})/{f3})+eps)":
                np.log(np.abs((x1 * x2) / (x3 + eps)) + eps),

            f"log(abs({f1}/{f2})+eps)/{f3}":
                np.log(np.abs(x1 / (x2 + eps)) + eps) / (x3 + eps),

            # ---- inverse / harmonic-like ----
            f"1/({f1}+{f2}+{f3}+eps)":
                1 / (x1 + x2 + x3 + eps),

            f"{f1}/(1+abs({f2}-{f3}))":
                x1 / (1 + np.abs(x2 - x3)),

            f"({f1}+{f2})/(1+abs({f1}-{f3}))":
                (x1 + x2) / (1 + np.abs(x1 - x3)),
        }

        for name, val in exprs.items():

            corr = calc_spearman(val, y)

            if np.isfinite(corr):
                results.append({
                    "formula": name,
                    "spearman": corr,
                    "abs_spearman": abs(corr),
                    "features": (f1, f2, f3),
                    "val": np.array(val)
                })


    # ========= 排序 =========
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "abs_spearman",
        ascending=False
    )

    candidates = results_df.loc[results_df.abs_spearman > 0.5].copy()
    candidates["n_features"] = candidates.features.map(len)
    dedup, _ = dedup_formulas_by_val_corr(candidates, corr_threshold=0.9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dedup.drop(columns="val").to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
