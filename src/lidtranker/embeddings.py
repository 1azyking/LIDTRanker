"""Extract vectors from the readout layer of the original ALIGNN band-gap model."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import torch


def extract_embeddings(cif_paths, encoder_zip):
    from alignn.graphs import Graph
    from alignn.models.alignn import ALIGNN, ALIGNNConfig
    from jarvis.core.atoms import Atoms

    from lidtranker.assets import _manifest

    expected_hash = _manifest()["alignn_encoder"]["sha256"]
    with Path(encoder_zip).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError("Unrecognized ALIGNN ZIP. Run lidtranker download-models for the pinned encoder.")
        stream.seek(0)
        with ZipFile(stream) as archive:
            config = json.loads(archive.read("mp_gappbe_alignnn/config.json"))
            state = archive.read("mp_gappbe_alignnn/checkpoint_300.pt")
    encoder = ALIGNN(ALIGNNConfig(**config["model"]))
    # The pinned upstream archive predates weights-only serialization.
    checkpoint = torch.load(BytesIO(state), map_location="cpu", weights_only=False)
    encoder.load_state_dict(checkpoint["model"])
    encoder.eval()

    from lidtranker.inference import FEATURES
    rows = []
    encoded = []
    hook = encoder.readout.register_forward_hook(lambda _, _input, output: encoded.append(output.detach()))
    try:
        for path in cif_paths:
            atoms = Atoms.from_cif(str(path), use_cif2cell=False)
            graph, line_graph = Graph.atom_dgl_multigraph(
                atoms, cutoff=config["cutoff"], max_neighbors=config["max_neighbors"],
                atom_features=config["atom_features"], use_canonize=config["use_canonize"],
                neighbor_strategy=config["neighbor_strategy"],
            )
            encoded.clear()
            with torch.no_grad():
                encoder([graph, line_graph, torch.as_tensor(atoms.lattice_mat)])
            vector = encoded[0].flatten().tolist()
            if len(vector) != len(FEATURES):
                raise ValueError(f"{path}: expected a {len(FEATURES)}-component embedding.")
            rows.append([path.stem, *vector])
    finally:
        hook.remove()
    return pd.DataFrame(rows, columns=["matID", *FEATURES])
