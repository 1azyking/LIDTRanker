# Model setup

The companion `LIDTRanker_data_and_weights.tar.gz` holds the 100 LIDTRanker checkpoints. `download-models` checks each checkpoint against the repository's [model manifest](../src/lidtranker/model_manifest.json). For CIF inputs it also installs the public ALIGNN Materials Project PBE band-gap encoder from the [upstream distribution](https://github.com/usnistgov/alignn/blob/main/alignn/pretrained.py) or [Zenodo mirror](https://zenodo.org/records/15772850).

## Install or reuse a model directory

```bash
lidtranker download-models --archive /path/to/LIDTRanker_data_and_weights.tar.gz \
  --model-dir /path/to/lidtranker-models
lidtranker predict candidate.cif --model-dir /path/to/lidtranker-models
```

`--archive` accepts an extracted directory containing `weights/ensemble`, the compressed data release, or an HTTPS URL to that release. A verified model directory can be copied to an offline machine. Its layout is:

```text
lidtranker-models/
├── ensemble/    # model_*.pth from the companion archive
└── encoder.zip  # ALIGNN mp_gappbe_alignn checkpoint
```

If the encoder has already been downloaded, place the ZIP at `encoder.zip` in the model directory. Running `download-models` again verifies the installed assets.

## Use precomputed embeddings

Install the base package with `python -m pip install .`. Provide a CSV with a unique `matID` and columns `feat1` through `feat256` produced by the same `eg_mp` encoder. This path uses the 100 LIDTRanker weights and skips ALIGNN.

```bash
lidtranker download-models --archive /path/to/LIDTRanker_data_and_weights.tar.gz --embeddings-only
lidtranker rank-embeddings examples/candidate_eg_mp.csv --reference --output ranking.csv
```

Fixed paper results use the archived features. Use those features when reproducing figures or comparing outputs with the archived screening results.
