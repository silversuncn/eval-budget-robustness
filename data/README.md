# Data Notes

The CSV files in this directory are archived derived outputs from the formal matrix. They contain numeric metrics, run metadata, sampling hashes, and class-count summaries.

## Files

- `formal_matrix_raw_results_20260726.csv`: formal raw matrix, 6480 rows.
- `results_aggregated.csv`: aggregate summary, 360 rows.
- `phase4_analysis_20260726.json`: analysis summary and paired comparison results.
- `class_count_validation_20260727.json`: validation record for class-count representation.

## Class Counts

`eval_class_counts` stores classes that appear at least once in the sampled evaluation subset. If a class ID from `0` to `n_classes - 1` is omitted, it has zero sampled examples in that row. The validation file confirms that all class-count sums match `n_eval_examples`.
