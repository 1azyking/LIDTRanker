# LIDTRanker

LIDTRanker ranks crystal structures by relative resistance to laser-induced damage. Give it a CIF to compare with the BaZnSnS₄ benchmark, compare two CIFs directly, or rank a directory of candidates. The frozen model was developed for infrared nonlinear optical materials, with sulfides as its main screening domain.

## Quickstart

Use Python 3.11. From the repository root, install the package with CIF support and supply the companion `LIDTRanker_data_and_weights.tar.gz` archive. The setup command also fetches the published ALIGNN band-gap encoder and verifies the model files.

```bash
python -m pip install '.[cif]'
lidtranker download-models --archive /path/to/LIDTRanker_data_and_weights.tar.gz
lidtranker predict examples/MnGa2S4.cif
```

The example is predicted to rank **above** BaZnSnS₄. In the output, `baseline-67` identifies the benchmark.

An extracted archive directory also works with `--archive`. Model files are cached in the user cache directory. Set `LIDTRANKER_MODEL_DIR` or pass `--model-dir` to keep them elsewhere. See [model setup](docs/model-assets.md) for a public archive URL, offline use, and precomputed embeddings.

## Use your own CIFs

```bash
# Compare one candidate with BaZnSnS4
lidtranker predict candidate.cif

# Compare two crystal phases
lidtranker compare phase_a.cif phase_b.cif

# Rank all CIF files in a directory and save the result
lidtranker rank candidates/ --reference --output ranking.csv
```

**Read the output.** Rank 1 is the highest predicted resistance in the submitted set. `mean_rank` averages the ranks assigned by the 100 frozen models. When the benchmark is included, `relative_to_reference` reports `above`, `below`, or `tied`. Treat the result as screening priority. Absolute thresholds and ratios to AgGaS₂ require experimental measurement. Since rank depends on the comparison set, keep the same set when comparing results across runs.

## Use from Python

```python
from lidtranker import Predictor

predictor = Predictor()
result = predictor.predict("examples/MnGa2S4.cif")
print(result.to_string(index=False))
```

See the [quickstart notebook](examples/quickstart.ipynb) for examples covering one CIF, comparison, and a batch. For a table of precomputed `eg_mp` embeddings, use `lidtranker rank-embeddings`.

## Data and paper reproduction

The companion archive contains the frozen ensemble, datasets, and source data. See the [reproduction guide](docs/reproduce-paper.md) for the screening results, evaluation over five training–validation splits, and the links between repository files and manuscript figures. Citation metadata is provided in [CITATION.cff](CITATION.cff).
