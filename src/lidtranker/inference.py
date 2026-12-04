"""Rank CIF structures or precomputed 256-dimensional eg_mp embeddings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lidtranker.model import LIDTScorer, LIDTRanker

FEATURES = [f"feat{i}" for i in range(1, 257)]


def rank_embeddings(frame, checkpoints):
    """Return both ensemble summaries saved in the paper notebooks."""
    if frame.empty or frame["matID"].duplicated().any():
        raise ValueError("Provide at least one embedding and unique material IDs.")
    matrix = frame[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be finite.")
    paths = sorted(Path(checkpoints).glob("model_*.pth"))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 ensemble checkpoints, found {len(paths)}.")
    values = torch.from_numpy(matrix)
    scores = []
    for path in paths:
        model = LIDTRanker(LIDTScorer(256, hidden_dims=[64]), device="cpu")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        scores.append(model.score(values))
    scores = np.asarray(scores)
    mean_score = scores.mean(axis=0)
    mean_rank = (-scores).argsort(axis=1).argsort(axis=1).mean(axis=0) + 1
    return pd.DataFrame({
        "matID": frame["matID"].to_numpy(),
        "mean_score": mean_score,
        "rank_by_mean_score": (-mean_score).argsort().argsort() + 1,
        "mean_rank": mean_rank,
        "rank_by_mean_rank": mean_rank.argsort().argsort() + 1,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", type=Path)
    source.add_argument("--cif", type=Path, nargs="+")
    parser.add_argument("--encoder", type=Path, help="Original ALIGNN mp_gappbe_alignn ZIP.")
    parser.add_argument("--reference", type=Path, help="CSV with the fixed reference embedding.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sort-by", choices=["mean-score", "mean-rank"], default="mean-rank")
    args = parser.parse_args(argv)
    if args.cif:
        if not args.encoder:
            parser.error("--encoder is required with --cif.")
        from lidtranker.embeddings import extract_embeddings
        frame = extract_embeddings(args.cif, args.encoder)
    else:
        frame = pd.read_csv(args.embeddings, dtype={"matID": str})
    if args.reference:
        reference = pd.read_csv(args.reference, dtype={"matID": str})
        if len(reference) != 1:
            parser.error("--reference must contain one embedding.")
        frame = pd.concat([frame, reference], ignore_index=True)
    order = {"mean-score": "rank_by_mean_score", "mean-rank": "rank_by_mean_rank"}[args.sort_by]
    result = rank_embeddings(frame, args.weights).sort_values(order)
    if args.reference:
        ref_id = reference.iloc[0]["matID"]
        ref_rank = result.loc[result["matID"] == ref_id, order].iloc[0]
        result["relative_to_reference"] = np.where(
            result["matID"] == ref_id, "reference", np.where(result[order] < ref_rank, "above", "below"))
    if args.output:
        result.to_csv(args.output, index=False)
    else:
        print(result.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
