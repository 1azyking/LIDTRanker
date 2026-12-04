# Reproduce the paper results

The companion data-and-weights archive contains frozen inputs, per-split output and model weights. Expand it and set `LIDTRANKER_ARCHIVE` to the archive directory. These first checks read saved results and take no training time.

```bash
python reproduce/repro_screening.py "$LIDTRANKER_ARCHIVE"
python reproduce/show_saved_metrics.py "$LIDTRANKER_ARCHIVE"
```

| Result | Data and entry point |
| --- | --- |
| Sulfide screening and Table S9 | `source_data/screening/screening_saved_predictions.csv` in the archive and `reproduce/repro_screening.py`. The two archived aggregation columns document how the candidate counts differ. The software defaults to mean rank. |
| Fig. 2b | `source_data/fig2b_sulfide_test_ensemble.csv` preserves the frozen test ranking. |
| Fig. S2 | `source_data/selenide_evaluation/` preserves training, validation and test memberships, predictions and metrics for five splits. `reproduce/show_saved_metrics.py` summarizes the saved runs. |
| Fig. 2c and Fig. S4 | `source_data/descriptor_analysis/` includes the descriptor matrix, coefficients, formula search tables and the F1/F2 audit. Use `reproduce/analyze_rank_descriptors.py` and `reproduce/search_descriptor_formulas.py`. |
| Experimental data and other tables | `source_data/si_table_*.csv`. See the accompanying archive README for coverage. |

## Optional training workflows

Install the research dependencies with `python -m pip install '.[reproduce]'`. To repeat an evaluation, `reproduce/evaluate_ranker.py` accepts feature and pair CSV overrides, and `reproduce/selenide/` contains the three model comparison scripts. The archive manifests retain the exact memberships for all five splits. The single Optuna configuration is in `notebooks/ranker_hyperparameter_search.ipynb`.

To rebuild the ensemble from scratch, run `python reproduce/train_screening_ensemble.py "$LIDTRANKER_ARCHIVE" outputs/ensemble`. For predictions, use the distributed checkpoints from the companion archive.

## Recompute descriptor correlations

```bash
descriptors="$LIDTRANKER_ARCHIVE/source_data/descriptor_analysis/screened_sulfide_descriptors.csv"
python reproduce/analyze_rank_descriptors.py "$LIDTRANKER_ARCHIVE" "$descriptors" outputs/descriptors
python reproduce/search_descriptor_formulas.py "$descriptors" outputs/formulas.csv
```

Add `--composition-only` for the composition-only search. See the accompanying audit CSV for the saved and manuscript F2 values.
