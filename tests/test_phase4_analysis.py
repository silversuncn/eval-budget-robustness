import csv
import json
from pathlib import Path

from analyze_evaluation_budget import analyze_results, contribution_gate, paired_budget_comparisons


def _write_rows(path: Path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _row(dataset, train_budget, train_seed, eval_budget, eval_seed, method, false_selection, rank_to_full):
    return {
        "dataset": dataset,
        "split": "test",
        "method": method,
        "train_budget": train_budget,
        "eval_budget": eval_budget,
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "accuracy": 0.7,
        "macro_f1": 0.7,
        "rank_to_full": rank_to_full,
        "paired_sign_agreement": 0.8,
        "false_selection": false_selection,
        "ci_width": 0.1,
        "n_train_examples": 10,
        "n_eval_examples": 32 if eval_budget == "32" else 512,
        "n_classes": 2,
        "train_ids_hash": "train",
        "eval_ids_hash": f"eval-{eval_budget}-{eval_seed}",
        "full_anchor_ids_hash": "full",
        "train_class_counts": "{}",
        "eval_class_counts": "{}",
        "requested_batch_size": 8,
        "effective_batch_size": 8,
        "duration_s": 0,
    }


def test_analysis_writes_aggregate_summary_and_gate(tmp_path):
    rows = []
    for dataset in ["a", "b"]:
        for train_seed in [13, 29]:
            for eval_seed in [101, 211]:
                rows.append(_row(dataset, 16, train_seed, "32", eval_seed, "m1", 1, 0.5))
                rows.append(_row(dataset, 16, train_seed, "512", eval_seed, "m1", 0, 1.0))
    raw = tmp_path / "raw.csv"
    _write_rows(raw, rows)

    summary = analyze_results(
        raw_csv=raw,
        output_dir=tmp_path / "analysis",
        review_dir=tmp_path / "review",
        figures_dir=tmp_path / "figures",
        tag="test",
    )

    assert summary["status"] == "PASS_PHASE4_CONTRIBUTION_GATE"
    assert summary["row_count"] == len(rows)
    assert (tmp_path / "analysis" / "results_aggregated.csv").exists()
    assert (tmp_path / "review" / "phase4_analysis_test.json").exists()
    assert (tmp_path / "analysis" / "tables" / "table_key_phase4_results_test.tex").exists()
    assert (tmp_path / "review" / "phase4_paper_input_plan_test.md").exists()
    assert summary["table_generation"]["status"] == "PASS"


def test_contribution_gate_requires_two_improving_strata():
    settings = [
        {"dataset": "a", "train_budget": 16, "false_selection_32": 0.4, "false_selection_large": 0.0, "rank_32": 0.5, "rank_large": 1.0},
        {"dataset": "b", "train_budget": 16, "false_selection_32": 0.3, "false_selection_large": 0.1, "rank_32": 0.6, "rank_large": 0.9},
    ]

    gate = contribution_gate(settings)

    assert gate["status"] == "PASS_PHASE4_CONTRIBUTION_GATE"
    assert len(gate["improving_settings"]) == 2


def test_contribution_gate_requests_strengthening_when_signal_is_single_stratum():
    settings = [
        {"dataset": "a", "train_budget": 16, "false_selection_32": 0.4, "false_selection_large": 0.0, "rank_32": 0.5, "rank_large": 1.0},
    ]

    gate = contribution_gate(settings)

    assert gate["status"] == "STOP_STRENGTHENING_REQUIRED"


def test_paired_budget_comparisons_match_eval_seeds():
    rows = [
        _row("a", 16, 13, "32", 101, "m1", 1, 0.5),
        _row("a", 16, 13, "512", 101, "m1", 0, 1.0),
        _row("a", 16, 13, "32", 211, "m1", 0, 0.9),
        _row("a", 16, 13, "512", 211, "m1", 0, 1.0),
    ]

    comparisons = paired_budget_comparisons(rows)

    assert comparisons[0]["n_pairs"] == 2
    assert comparisons[0]["mean_false_selection_reduction"] == 0.5


def test_paired_budget_comparisons_include_effect_sizes_and_bh_corrections():
    rows = []
    for dataset in ["a", "b"]:
        for eval_seed, false_selection in [(101, 1), (211, 1), (307, 0)]:
            rows.append(_row(dataset, 16, 13, "32", eval_seed, "m1", false_selection, 0.5))
            rows.append(_row(dataset, 16, 13, "512", eval_seed, "m1", 0, 1.0))

    comparisons = paired_budget_comparisons(rows)

    assert len(comparisons) == 2
    assert all("false_selection_reduction_effect_size" in item for item in comparisons)
    assert all("false_selection_reduction_q_bh" in item for item in comparisons)
    assert all("rank_gain_q_bh" in item for item in comparisons)


def test_paired_budget_comparisons_use_decision_cells_not_method_rows():
    rows = []
    for eval_seed, false_selection in [(101, 1), (211, 0)]:
        for method in ["tfidf", "minilm", "distilbert"]:
            rows.append(_row("a", 16, 13, "32", eval_seed, method, false_selection, 0.5))
            rows.append(_row("a", 16, 13, "512", eval_seed, method, 0, 1.0))

    comparisons = paired_budget_comparisons(rows)

    assert comparisons[0]["comparison_unit"] == "decision_cell"
    assert comparisons[0]["n_pairs"] == 2
    assert comparisons[0]["method_rows_collapsed"] == 6
    assert comparisons[0]["mean_false_selection_reduction"] == 0.5


def test_paired_budget_comparisons_record_exact_sign_test_fields():
    rows = []
    for eval_seed, false_selection, rank_to_full in [
        (101, 1, 0.5),
        (211, 1, 0.5),
        (307, 0, 1.0),
    ]:
        for method in ["tfidf", "minilm", "distilbert"]:
            rows.append(_row("a", 16, 13, "32", eval_seed, method, false_selection, rank_to_full))
            rows.append(_row("a", 16, 13, "512", eval_seed, method, 0, 1.0))

    comparisons = paired_budget_comparisons(rows)

    assert comparisons[0]["false_selection_reduction_positive_cells"] == 2
    assert comparisons[0]["false_selection_reduction_tied_cells"] == 1
    assert comparisons[0]["false_selection_reduction_p_exact_sign"] == 0.25
    assert comparisons[0]["rank_gain_positive_cells"] == 2
    assert comparisons[0]["rank_gain_tied_cells"] == 1
    assert comparisons[0]["rank_gain_p_exact_sign"] == 0.25
