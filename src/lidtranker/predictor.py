"""Use the published ensemble to compare or rank candidate crystal structures."""
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from lidtranker.assets import default_model_dir, model_files
from lidtranker.inference import rank_embeddings


class Predictor:
    """Rank structures on CPU using a model directory prepared by download-models."""

    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir()

    def predict(self, cif):
        """Compare a single CIF with the paper's fixed BaZnSnS4 reference."""
        return self.rank([cif], reference=True)

    def compare(self, first, second):
        """Rank two CIFs by their relative laser-damage resistance."""
        return self.rank([first, second])

    def rank(self, cifs, *, reference=False):
        """Rank a list of CIF paths and optionally include the reference."""
        from lidtranker.embeddings import extract_embeddings

        ensemble, encoder = model_files(self.model_dir, encoder=True)
        paths = [Path(cif) for cif in cifs]
        if not paths or any(p.suffix.lower() != ".cif" or not p.is_file() for p in paths):
            raise ValueError("Provide existing CIF files.")
        if len({path.stem for path in paths}) != len(paths):
            raise ValueError("Give each input CIF a unique filename stem.")
        return self._rank(extract_embeddings(paths, encoder), ensemble, reference)

    def rank_embeddings(self, csv_path, *, reference=False):
        """Rank a CSV with matID and the 256 eg_mp feature columns."""
        ensemble, _ = model_files(self.model_dir, encoder=False)
        frame = pd.read_csv(csv_path, dtype={"matID": str})
        return self._rank(frame, ensemble, reference)

    @staticmethod
    def _rank(frame, ensemble, reference):
        if reference:
            resource = files("lidtranker").joinpath("reference_eg_mp.csv")
            with resource.open("r") as stream:
                benchmark = pd.read_csv(stream, dtype={"matID": str})
            reference_id = benchmark.at[0, "matID"]
            frame = pd.concat([frame, benchmark], ignore_index=True)
        result = rank_embeddings(frame, ensemble).sort_values("rank_by_mean_rank")
        output = result[["matID", "rank_by_mean_rank", "mean_rank"]].rename(
            columns={"rank_by_mean_rank": "rank"}).copy()
        if reference:
            is_reference = output.matID == reference_id
            ref_rank = output.loc[is_reference, "mean_rank"].item()
            output["relative_to_reference"] = np.select(
                [is_reference, output.mean_rank < ref_rank, output.mean_rank > ref_rank],
                ["reference", "above", "below"], default="tied")
        return output.reset_index(drop=True)
