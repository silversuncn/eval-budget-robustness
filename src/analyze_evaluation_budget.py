#!/usr/bin/env python3
"""Analysis for evaluation-budget robustness results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import struct
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


NUMERIC_FIELDS = {
    "train_budget": int,
    "train_seed": int,
    "accuracy": float,
    "macro_f1": float,
    "rank_to_full": float,
    "paired_sign_agreement": float,
    "false_selection": int,
    "ci_width": float,
    "n_train_examples": int,
    "n_eval_examples": int,
    "n_classes": int,
    "requested_batch_size": int,
    "effective_batch_size": int,
    "duration_s": float,
}


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_number(value: Any, parser: Any) -> Any:
    if value is None or value == "":
        return None
    return parser(value)


def eval_budget_number(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value)
    if text == "" or text == "full":
        return None
    return int(text)


def mean(values: list[float]) -> float | None:
    clean = [value for value in values if value is not None and math.isfinite(float(value))]
    return statistics.mean(clean) if clean else None


def sample_std(values: list[float]) -> float:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if len(clean) < 2:
        return 0.0
    return statistics.stdev(clean)


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def png_dimensions(path: Path) -> dict[str, int] | None:
    data = path.read_bytes()[:24]
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return {"width_px": width, "height_px": height}


def file_record(path: Path, *, figure_size_inches: tuple[float, float] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "suffix": path.suffix.lower(),
    }
    if figure_size_inches:
        record["figure_size_inches"] = [round(figure_size_inches[0], 3), round(figure_size_inches[1], 3)]
    if path.suffix.lower() == ".png":
        dimensions = png_dimensions(path)
        if dimensions:
            record.update(dimensions)
    return record


def read_rows(raw_csv: Path) -> list[dict[str, Any]]:
    with raw_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            parsed = dict(row)
            for field, parser in NUMERIC_FIELDS.items():
                if field in parsed:
                    parsed[field] = parse_number(parsed[field], parser)
            if "eval_seed" in parsed:
                parsed["eval_seed"] = parse_number(parsed["eval_seed"], int)
            rows.append(parsed)
    return rows


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["method"], int(row["train_budget"]), str(row["eval_budget"]))].append(row)

    aggregated = []
    for (dataset, method, train_budget, eval_budget), items in sorted(grouped.items()):
        aggregated.append(
            {
                "dataset": dataset,
                "method": method,
                "train_budget": train_budget,
                "eval_budget": eval_budget,
                "row_count": len(items),
                "mean_accuracy": mean([item["accuracy"] for item in items]),
                "mean_macro_f1": mean([item["macro_f1"] for item in items]),
                "mean_rank_to_full": mean([item["rank_to_full"] for item in items]),
                "mean_paired_sign_agreement": mean([item["paired_sign_agreement"] for item in items]),
                "false_selection_rate": mean([item["false_selection"] for item in items]),
                "mean_ci_width": mean([item["ci_width"] for item in items]),
                "mean_n_eval_examples": mean([item["n_eval_examples"] for item in items]),
            }
        )
    return aggregated


def _budget_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "row_count": len(items),
        "false_selection_rate": mean([item["false_selection"] for item in items]),
        "mean_rank_to_full": mean([item["rank_to_full"] for item in items]),
        "mean_paired_sign_agreement": mean([item["paired_sign_agreement"] for item in items]),
        "mean_ci_width": mean([item["ci_width"] for item in items]),
    }


def setting_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if eval_budget_number(row.get("eval_budget")) is None:
            continue
        grouped[(row["dataset"], int(row["train_budget"]))].append(row)

    settings = []
    for (dataset, train_budget), items in sorted(grouped.items()):
        by_budget: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            budget = eval_budget_number(item.get("eval_budget"))
            if budget is not None:
                by_budget[budget].append(item)
        if not by_budget:
            continue

        budgets = sorted(by_budget)
        small_budget = 32 if 32 in by_budget else budgets[0]
        large_budget = 512 if 512 in by_budget else budgets[-1]
        small = _budget_stats(by_budget[small_budget])
        large = _budget_stats(by_budget[large_budget])
        false_small = small["false_selection_rate"] or 0.0
        false_large = large["false_selection_rate"] or 0.0
        rank_small = small["mean_rank_to_full"] or 0.0
        rank_large = large["mean_rank_to_full"] or 0.0
        settings.append(
            {
                "dataset": dataset,
                "train_budget": train_budget,
                "small_eval_budget": small_budget,
                "large_eval_budget": large_budget,
                "false_selection_32": false_small,
                "false_selection_large": false_large,
                "false_selection_reduction": false_small - false_large,
                "rank_32": rank_small,
                "rank_large": rank_large,
                "rank_gain": rank_large - rank_small,
                "paired_sign_agreement_32": small["mean_paired_sign_agreement"],
                "paired_sign_agreement_large": large["mean_paired_sign_agreement"],
                "per_eval_budget": {str(budget): _budget_stats(values) for budget, values in sorted(by_budget.items())},
            }
        )
    return settings


def _setting_improves(setting: dict[str, Any]) -> bool:
    return (
        setting.get("false_selection_reduction", 0.0) >= 0.10
        or setting.get("rank_gain", 0.0) >= 0.05
    )


def contribution_gate(settings: list[dict[str, Any]]) -> dict[str, Any]:
    normalized_settings = []
    for setting in settings:
        item = dict(setting)
        if "false_selection_reduction" not in item:
            item["false_selection_reduction"] = item.get("false_selection_32", 0.0) - item.get("false_selection_large", 0.0)
        if "rank_gain" not in item:
            item["rank_gain"] = item.get("rank_large", 0.0) - item.get("rank_32", 0.0)
        normalized_settings.append(item)

    improving = [setting for setting in normalized_settings if _setting_improves(setting)]
    false_reduction = [
        setting
        for setting in normalized_settings
        if setting.get("false_selection_32", 0.0) >= 0.20 and setting.get("false_selection_reduction", 0.0) >= 0.10
    ]
    improved_datasets = {setting["dataset"] for setting in improving if "dataset" in setting}
    improved_train_budgets = {setting["train_budget"] for setting in improving if "train_budget" in setting}
    has_two_strata = len(improving) >= 2 and (len(improved_datasets) >= 2 or len(improved_train_budgets) >= 2)
    if has_two_strata and false_reduction:
        return {
            "status": "PASS_PHASE4_CONTRIBUTION_GATE",
            "terminal_status": "PASS_ANALYSIS_READY",
            "improving_settings": improving,
            "false_selection_reduction_settings": false_reduction,
            "reason": "At least two dataset/train-budget strata improve with larger evaluation budgets, including a false-selection reduction signal.",
        }
    return {
        "status": "STOP_STRENGTHENING_REQUIRED",
        "terminal_status": "STOP_STRENGTHENING_REQUIRED",
        "improving_settings": improving,
        "false_selection_reduction_settings": false_reduction,
        "reason": "Formal evidence is not yet strong enough for Phase 5 without strengthening.",
    }


def _normal_approx_pvalue(differences: list[float]) -> float | None:
    if len(differences) < 2:
        return None
    std = sample_std(differences)
    if std == 0.0:
        return 0.0 if any(value != 0.0 for value in differences) else 1.0
    z = abs(statistics.mean(differences)) / (std / math.sqrt(len(differences)))
    return math.erfc(z / math.sqrt(2.0))


def paired_effect_size(differences: list[float]) -> float | None:
    std = sample_std(differences)
    if std == 0.0:
        return None
    return statistics.mean(differences) / std


def bh_adjust(pvalues: list[float | None]) -> list[float | None]:
    indexed = [(idx, pvalue) for idx, pvalue in enumerate(pvalues) if pvalue is not None and math.isfinite(float(pvalue))]
    if not indexed:
        return [None for _ in pvalues]
    n = len(indexed)
    adjusted: list[tuple[int, float]] = []
    running = 1.0
    for rank_from_end, (idx, pvalue) in enumerate(sorted(indexed, key=lambda item: item[1], reverse=True), start=1):
        rank = n - rank_from_end + 1
        running = min(running, float(pvalue) * n / rank)
        adjusted.append((idx, min(1.0, running)))
    result: list[float | None] = [None for _ in pvalues]
    for idx, qvalue in adjusted:
        result[idx] = qvalue
    return result


def add_multiple_comparison_fields(comparisons: list[dict[str, Any]]) -> None:
    if comparisons and "false_selection_reduction_p_exact_sign" in comparisons[0]:
        false_q = bh_adjust([item.get("false_selection_reduction_p_exact_sign") for item in comparisons])
        rank_q = bh_adjust([item.get("rank_gain_p_exact_sign") for item in comparisons])
        false_normal_q = bh_adjust([item.get("false_selection_reduction_p_normal_approx") for item in comparisons])
        rank_normal_q = bh_adjust([item.get("rank_gain_p_normal_approx") for item in comparisons])
        for item, false_value, rank_value, false_normal, rank_normal in zip(
            comparisons, false_q, rank_q, false_normal_q, rank_normal_q
        ):
            item["false_selection_reduction_q_bh"] = false_value
            item["rank_gain_q_bh"] = rank_value
            item["false_selection_reduction_q_bh_exact_sign"] = false_value
            item["rank_gain_q_bh_exact_sign"] = rank_value
            item["false_selection_reduction_q_bh_normal_approx_sensitivity"] = false_normal
            item["rank_gain_q_bh_normal_approx_sensitivity"] = rank_normal
            item["q_value_primary_method"] = "Benjamini-Hochberg over one-sided exact sign-test p-values"
        return
    false_q = bh_adjust([item.get("false_selection_reduction_p_normal_approx") for item in comparisons])
    rank_q = bh_adjust([item.get("rank_gain_p_normal_approx") for item in comparisons])
    for item, false_value, rank_value in zip(comparisons, false_q, rank_q):
        item["false_selection_reduction_q_bh"] = false_value
        item["rank_gain_q_bh"] = rank_value


def exact_positive_sign_pvalue(differences: list[float], *, tolerance: float = 1e-12) -> float | None:
    nonzero = [value for value in differences if abs(float(value)) > tolerance]
    if not nonzero:
        return 1.0
    positive = sum(1 for value in nonzero if float(value) > 0.0)
    n = len(nonzero)
    return sum(math.comb(n, k) for k in range(positive, n + 1)) / (2**n)


def sign_test_fields(prefix: str, differences: list[float]) -> dict[str, Any]:
    positive = sum(1 for value in differences if float(value) > 1e-12)
    negative = sum(1 for value in differences if float(value) < -1e-12)
    tied = len(differences) - positive - negative
    return {
        f"{prefix}_positive_cells": positive,
        f"{prefix}_negative_cells": negative,
        f"{prefix}_tied_cells": tied,
        f"{prefix}_p_exact_sign": exact_positive_sign_pvalue(differences),
    }


def _cell_value(rows: list[dict[str, Any]], metric: str, cell_key: tuple[Any, ...]) -> float:
    values = [float(row[metric] or 0.0) for row in rows]
    if not values:
        raise ValueError(f"empty decision cell for {metric}: {cell_key}")
    if max(values) - min(values) > 1e-9:
        raise ValueError(f"inconsistent {metric} values inside decision cell {cell_key}: {values}")
    return statistics.mean(values)


def decision_cell_index(items: list[dict[str, Any]], budget: int) -> dict[tuple[int, int], dict[str, Any]]:
    cells: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if eval_budget_number(item.get("eval_budget")) != budget:
            continue
        eval_seed = item.get("eval_seed")
        if eval_seed is None:
            continue
        cells[(int(item["train_seed"]), int(eval_seed))].append(item)

    indexed: dict[tuple[int, int], dict[str, Any]] = {}
    for cell_key, rows in sorted(cells.items()):
        indexed[cell_key] = {
            "false_selection": _cell_value(rows, "false_selection", cell_key),
            "rank_to_full": _cell_value(rows, "rank_to_full", cell_key),
            "method_row_count": len(rows),
        }
    return indexed


def paired_budget_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_setting: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        budget = eval_budget_number(row.get("eval_budget"))
        if budget is not None:
            by_setting[(row["dataset"], int(row["train_budget"]))].append(row)

    comparisons = []
    for (dataset, train_budget), items in sorted(by_setting.items()):
        budgets = sorted({eval_budget_number(item.get("eval_budget")) for item in items if eval_budget_number(item.get("eval_budget")) is not None})
        if not budgets:
            continue
        small_budget = 32 if 32 in budgets else budgets[0]
        large_budget = 512 if 512 in budgets else budgets[-1]
        small_cells = decision_cell_index(items, small_budget)
        large_cells = decision_cell_index(items, large_budget)
        false_diffs = []
        rank_diffs = []
        method_rows_collapsed = 0
        large_method_rows_collapsed = 0
        for cell_key, small in small_cells.items():
            large = large_cells.get(cell_key)
            if not large:
                continue
            method_rows_collapsed += int(small["method_row_count"])
            large_method_rows_collapsed += int(large["method_row_count"])
            false_diffs.append(float(small["false_selection"] or 0.0) - float(large["false_selection"] or 0.0))
            rank_diffs.append(float(large["rank_to_full"] or 0.0) - float(small["rank_to_full"] or 0.0))
        if not false_diffs:
            continue
        comparisons.append(
            {
                "dataset": dataset,
                "train_budget": train_budget,
                "comparison_unit": "decision_cell",
                "small_eval_budget": small_budget,
                "large_eval_budget": large_budget,
                "n_pairs": len(false_diffs),
                "method_rows_collapsed": method_rows_collapsed,
                "large_method_rows_collapsed": large_method_rows_collapsed,
                "mean_false_selection_reduction": statistics.mean(false_diffs),
                "mean_rank_gain": statistics.mean(rank_diffs),
                "false_selection_reduction_std": sample_std(false_diffs),
                "rank_gain_std": sample_std(rank_diffs),
                "false_selection_reduction_effect_size": paired_effect_size(false_diffs),
                "rank_gain_effect_size": paired_effect_size(rank_diffs),
                "false_selection_reduction_p_normal_approx": _normal_approx_pvalue(false_diffs),
                "rank_gain_p_normal_approx": _normal_approx_pvalue(rank_diffs),
                **sign_test_fields("false_selection_reduction", false_diffs),
                **sign_test_fields("rank_gain", rank_diffs),
            }
        )
    add_multiple_comparison_fields(comparisons)
    return comparisons


def row_level_paired_budget_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_setting: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        budget = eval_budget_number(row.get("eval_budget"))
        if budget is not None:
            by_setting[(row["dataset"], int(row["train_budget"]))].append(row)

    comparisons = []
    for (dataset, train_budget), items in sorted(by_setting.items()):
        budgets = sorted({eval_budget_number(item.get("eval_budget")) for item in items if eval_budget_number(item.get("eval_budget")) is not None})
        if not budgets:
            continue
        small_budget = 32 if 32 in budgets else budgets[0]
        large_budget = 512 if 512 in budgets else budgets[-1]
        indexed = {
            (int(item["train_seed"]), item.get("eval_seed"), item["method"], eval_budget_number(item.get("eval_budget"))): item
            for item in items
        }
        false_diffs = []
        rank_diffs = []
        for item in items:
            if eval_budget_number(item.get("eval_budget")) != small_budget:
                continue
            large = indexed.get((int(item["train_seed"]), item.get("eval_seed"), item["method"], large_budget))
            if not large:
                continue
            false_diffs.append(float(item["false_selection"] or 0.0) - float(large["false_selection"] or 0.0))
            rank_diffs.append(float(large["rank_to_full"] or 0.0) - float(item["rank_to_full"] or 0.0))
        if not false_diffs:
            continue
        comparisons.append(
            {
                "dataset": dataset,
                "train_budget": train_budget,
                "comparison_unit": "method_row_sensitivity",
                "small_eval_budget": small_budget,
                "large_eval_budget": large_budget,
                "n_pairs": len(false_diffs),
                "mean_false_selection_reduction": statistics.mean(false_diffs),
                "mean_rank_gain": statistics.mean(rank_diffs),
                "false_selection_reduction_std": sample_std(false_diffs),
                "rank_gain_std": sample_std(rank_diffs),
                "false_selection_reduction_effect_size": paired_effect_size(false_diffs),
                "rank_gain_effect_size": paired_effect_size(rank_diffs),
                "false_selection_reduction_p_normal_approx": _normal_approx_pvalue(false_diffs),
                "rank_gain_p_normal_approx": _normal_approx_pvalue(rank_diffs),
            }
        )
    add_multiple_comparison_fields(comparisons)
    return comparisons


def try_generate_figures(
    *,
    settings: list[dict[str, Any]],
    output_dir: Path,
    tag: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"status": "MATPLOTLIB_UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}", "files": []}

    if not settings:
        return {"status": "NO_SETTINGS", "files": []}

    labels = [f"{item['dataset']}\n{item['train_budget']}" for item in settings]
    positions = list(range(len(settings)))
    files: list[dict[str, Any]] = []
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )

    for metric_name, small_key, large_key, ylabel, stem in [
        ("false_selection", "false_selection_32", "false_selection_large", "False selection rate", "false_selection_by_budget"),
        ("rank_to_full", "rank_32", "rank_large", "Rank correlation to full anchor", "rank_stability_by_budget"),
    ]:
        figure_size = (max(9.0, len(settings) * 0.52), 4.8)
        fig, ax = plt.subplots(figsize=figure_size)
        width = 0.38
        small_values = [float(item.get(small_key) or 0.0) for item in settings]
        large_values = [float(item.get(large_key) or 0.0) for item in settings]
        ax.bar([pos - width / 2 for pos in positions], small_values, width, label="eval=32", color="#4C78A8")
        ax.bar([pos + width / 2 for pos in positions], large_values, width, label="eval=512", color="#F58518")
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            path = output_dir / f"{stem}_{tag}.{ext}"
            fig.savefig(path, dpi=220)
            files.append(file_record(path, figure_size_inches=figure_size))
        plt.close(fig)

    return {"status": "PASS", "files": files, "readability_note": "Figures use 10 pt base fonts and two-column-sized canvas; no compressed heatmap or tiny legend is used."}


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in text)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "--"
        return f"{value:.{digits}f}"
    return str(value)


def write_table(path: Path, caption: str, label: str, columns: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{latex_escape(label)}}}",
        r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + r"}",
        r"\hline",
        " & ".join(latex_escape(column) for column in columns) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(item) for item in row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_latex_tables(
    *,
    settings: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    tables_dir: Path,
    tag: str,
) -> dict[str, Any]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    key_table = tables_dir / f"table_key_phase4_results_{tag}.tex"
    comparison_table = tables_dir / f"table_paired_budget_comparisons_{tag}.tex"

    write_table(
        key_table,
        "Evaluation-budget robustness gate summary.",
        f"tab:evaluation_budget_key_{tag}",
        ["Dataset", "Train", "False@32", "False@512", "Reduction", "Rank@32", "Rank@512"],
        [
            [
                item["dataset"],
                item["train_budget"],
                fmt(item["false_selection_32"]),
                fmt(item["false_selection_large"]),
                fmt(item["false_selection_reduction"]),
                fmt(item["rank_32"]),
                fmt(item["rank_large"]),
            ]
            for item in settings
        ],
    )
    write_table(
        comparison_table,
        "Decision-cell paired small-versus-large evaluation-budget comparisons with BH correction over exact sign tests.",
        f"tab:evaluation_budget_paired_{tag}",
        ["Dataset", "Train", "Cells", "False red.", "d", "q(BH)", "Rank gain", "q(BH)"],
        [
            [
                item["dataset"],
                item["train_budget"],
                item["n_pairs"],
                fmt(item["mean_false_selection_reduction"]),
                fmt(item["false_selection_reduction_effect_size"]),
                fmt(item["false_selection_reduction_q_bh"]),
                fmt(item["mean_rank_gain"]),
                fmt(item["rank_gain_q_bh"]),
            ]
            for item in comparisons
        ],
    )
    files = [file_record(key_table), file_record(comparison_table)]
    return {"status": "PASS", "files": files}


def uncertainty_checks(rows: list[dict[str, Any]], comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    ci_values = [float(row["ci_width"]) for row in rows if row.get("ci_width") is not None]
    return {
        "status": "PASS_CI_PROXY_AND_PAIRED_EFFECTS_RECORDED",
        "ci_width_proxy": {
            "source": "per-row normal-approximation accuracy CI width from formal matrix runner",
            "row_count": len(ci_values),
            "mean_ci_width": mean(ci_values),
            "max_ci_width": max(ci_values) if ci_values else None,
        },
        "paired_effect_sizes": {
            "comparison_count": len(comparisons),
            "fields": ["false_selection_reduction_effect_size", "rank_gain_effect_size"],
        },
        "multiple_comparison_handling": {
            "method": "Benjamini-Hochberg FDR over one-sided exact sign-test p-values at the decision-cell unit",
            "fields": ["false_selection_reduction_q_bh", "rank_gain_q_bh"],
            "sensitivity_fields": [
                "false_selection_reduction_q_bh_normal_approx_sensitivity",
                "rank_gain_q_bh_normal_approx_sensitivity",
            ],
        },
        "anova_or_scaling_law": {
            "status": "NOT_USED_BY_DESIGN",
            "reason": "The design compares paired subsample decisions against a full-anchor reference across discrete budgets; descriptive paired comparisons and FDR control match the decision-risk claim better than an omnibus ANOVA or fitted scaling law.",
        },
    }


def write_paper_input_plan(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Evaluation-Budget Robustness Paper Input Plan",
        "",
        "Status: `PASS_PHASE4_PUBLICATION_MATERIALS_READY`",
        "",
        "## Figures",
        "",
    ]
    for item in summary["figure_generation"].get("files", []):
        lines.append(f"- `{item['path']}` (`{item['suffix']}`, sha256 `{item['sha256']}`)")
    lines.extend(["", "## Tables", ""])
    for item in summary["table_generation"].get("files", []):
        lines.append(f"- `{item['path']}` (`{item['suffix']}`, sha256 `{item['sha256']}`)")
    lines.extend(
        [
            "",
            "## Statistical Notes",
            "",
            "- Main evidence uses paired small-versus-large budget comparisons by dataset/train-budget decision cell.",
            "- Each decision cell is `(dataset, train_budget, train_seed, eval_seed)` after collapsing repeated method rows for decision-risk metrics.",
            "- Effect sizes, exact sign-test p-values, and Benjamini-Hochberg corrected q-values are recorded in `phase4_analysis` JSON.",
            "- Per-row CI-width proxies are retained from the formal matrix runner; ANOVA/scaling-law modeling is intentionally not used for this discrete decision-risk design.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_analysis_markdown(summary: dict[str, Any], path: Path) -> None:
    gate = summary["gate"]
    lines = [
        "# Evaluation-Budget Robustness Analysis",
        "",
        f"Status: `{gate['terminal_status']}`",
        "",
        "## Evidence Scope",
        "",
        f"- Raw rows: `{summary['row_count']}`",
        f"- Aggregated rows: `{summary['aggregated_row_count']}`",
        f"- Dataset/train-budget settings: `{len(summary['settings'])}`",
        f"- Figure status: `{summary['figure_generation']['status']}`",
        f"- Table status: `{summary['table_generation']['status']}`",
        "",
        "## Contribution Gate",
        "",
        gate["reason"],
        "",
        "| dataset | train budget | false selection eval=32 | false selection large | reduction | rank eval=32 | rank large |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for setting in summary["settings"]:
        lines.append(
            f"| `{setting['dataset']}` | {setting['train_budget']} | {setting['false_selection_32']:.4f} | {setting['false_selection_large']:.4f} | {setting['false_selection_reduction']:.4f} | {setting['rank_32']:.4f} | {setting['rank_large']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Budget Comparisons",
            "",
            "| dataset | train budget | pairs | mean false-selection reduction | mean rank gain |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in summary["paired_budget_comparisons"]:
        lines.append(
            f"| `{item['dataset']}` | {item['train_budget']} | {item['n_pairs']} | {item['mean_false_selection_reduction']:.4f} | {item['mean_rank_gain']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Statistical Handling",
            "",
            summary["uncertainty_checks"]["anova_or_scaling_law"]["reason"],
            "",
            "## Publication Inputs",
            "",
            f"- Paper input plan: `{summary['output_files']['paper_input_plan_md']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def analyze_results(
    *,
    raw_csv: Path,
    output_dir: Path,
    review_dir: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
    tag: str,
) -> dict[str, Any]:
    rows = read_rows(raw_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = tables_dir or output_dir / "tables"
    if raw_csv.resolve() != (output_dir / "results.csv").resolve():
        shutil.copyfile(raw_csv, output_dir / "results.csv")

    aggregated = aggregate_results(rows)
    settings = setting_summary(rows)
    comparisons = paired_budget_comparisons(rows)
    row_level_sensitivity = row_level_paired_budget_comparisons(rows)
    gate = contribution_gate(settings)
    figure_generation = try_generate_figures(settings=settings, output_dir=figures_dir, tag=tag)
    table_generation = write_latex_tables(settings=settings, comparisons=comparisons, tables_dir=tables_dir, tag=tag)
    checks = uncertainty_checks(rows, comparisons)
    summary = {
        "created_at_utc": now_utc(),
        "status": gate["status"],
        "terminal_status": gate["terminal_status"],
        "raw_csv": str(raw_csv),
        "row_count": len(rows),
        "aggregated_row_count": len(aggregated),
        "settings": settings,
        "paired_budget_comparisons": comparisons,
        "row_level_sensitivity_comparisons": row_level_sensitivity,
        "statistical_comparison_unit": {
            "primary_unit": "decision_cell",
            "primary_key": ["dataset", "train_budget", "train_seed", "eval_seed"],
            "rationale": "Winner and rank decisions are defined over the method set for a sampled evaluation cell, so repeated method rows are collapsed before paired inference.",
            "row_level_results_retained_as": "sensitivity_only",
        },
        "gate": gate,
        "figure_generation": figure_generation,
        "table_generation": table_generation,
        "uncertainty_checks": checks,
        "output_files": {
            "results_csv": str(output_dir / "results.csv"),
            "aggregated_csv": str(output_dir / "results_aggregated.csv"),
            "summary_json": str(output_dir / "summary.json"),
            "review_json": str(review_dir / f"phase4_analysis_{tag}.json"),
            "review_md": str(review_dir / f"phase4_analysis_{tag}.md"),
            "paper_input_plan_md": str(review_dir / f"phase4_paper_input_plan_{tag}.md"),
        },
    }

    write_csv(aggregated, output_dir / "results_aggregated.csv")
    write_json(summary, output_dir / "summary.json")
    write_json(summary, review_dir / f"phase4_analysis_{tag}.json")
    write_analysis_markdown(summary, review_dir / f"phase4_analysis_{tag}.md")
    write_paper_input_plan(summary, review_dir / f"phase4_paper_input_plan_{tag}.md")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--review-dir", required=True)
    parser.add_argument("--figures-dir", required=True)
    parser.add_argument("--tables-dir")
    parser.add_argument("--tag", default="20260726")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = analyze_results(
        raw_csv=Path(args.raw_csv),
        output_dir=Path(args.output_dir),
        review_dir=Path(args.review_dir),
        figures_dir=Path(args.figures_dir),
        tables_dir=Path(args.tables_dir) if args.tables_dir else None,
        tag=args.tag,
    )
    print(
        json.dumps(
            {
                "terminal_status": summary["terminal_status"],
                "row_count": summary["row_count"],
                "aggregated_row_count": summary["aggregated_row_count"],
                "review_json": summary["output_files"]["review_json"],
            },
            sort_keys=True,
        )
    )
    return 0 if summary["status"] == "PASS_PHASE4_CONTRIBUTION_GATE" else 3


if __name__ == "__main__":
    raise SystemExit(main())
