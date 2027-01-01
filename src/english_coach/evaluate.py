from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .io import read_jsonl
from .prompts import VALID_TASKS
from .validator import (
    extract_band_scores,
    extract_course_sentences,
    is_parseable_schema,
    validate_row,
)

ERROR_PREFIX_PATTERN = re.compile(r"^[^:]+:\s*(.+)$")

TASK_LABELS = {
    "course_gen": "Sentence Gen",
    "free_speak_eval": "Rubric Eval",
    "phrase_coach": "Phrase Coach",
}


def normalize_error_bucket(error: str) -> str:
    match = ERROR_PREFIX_PATTERN.match(error)
    text = match.group(1) if match else error
    text = re.sub(r"'[^']*'", "'...'", text)
    text = re.sub(r"line \d+", "line N", text)
    text = re.sub(r"upgrade \d+", "upgrade N", text)
    text = re.sub(r"\d+", "N", text)
    return text[:90]


def reference_band_average(row: dict[str, Any]) -> float | None:
    messages = row.get("messages") or []
    if len(messages) >= 3:
        grammar, lexical = extract_band_scores(str(messages[2].get("content", "")))
        if grammar is not None and lexical is not None:
            return (grammar + lexical) / 2.0

    target = (row.get("meta") or {}).get("targetBand")
    return float(target) if isinstance(target, (int, float)) else None


def resolve_expected_band(
    row: dict[str, Any],
    references: dict[str, dict[str, Any]],
    band_source: str,
) -> float | None:
    row_id = str(row.get("id", "<missing-id>"))
    target = (row.get("meta") or {}).get("targetBand")
    reference = references.get(row_id)

    if band_source == "target":
        if isinstance(target, (int, float)):
            return float(target)
        return reference_band_average(reference) if reference else None

    if reference:
        return reference_band_average(reference)
    return float(target) if isinstance(target, (int, float)) else None


def rate_percent(count: int, total: int) -> float:
    return (count / total * 100.0) if total else 0.0


def evaluate_predictions(
    predictions_path: Path,
    reference_path: Path | None = None,
    label: str | None = None,
    max_error_buckets: int = 8,
    band_source: str = "target",
) -> dict[str, Any]:
    rows = read_jsonl(predictions_path)
    references: dict[str, dict[str, Any]] = {}
    if reference_path is not None:
        references = {
            str(row["id"]): row for row in read_jsonl(reference_path) if row.get("id") is not None
        }

    seen_sentences: set[str] = set()
    seen_ids: set[str] = set()
    error_counts: Counter[str] = Counter()
    task_totals: dict[str, dict[str, int]] = {
        task: {"total": 0, "parseable": 0, "strict_pass": 0} for task in VALID_TASKS
    }
    band_diffs: list[float] = []
    parseable_total = 0
    strict_total = 0

    for row in rows:
        row_id = str(row.get("id", "<missing-id>"))
        task = str(row.get("task", "unknown"))
        bucket = task_totals.setdefault(task, {"total": 0, "parseable": 0, "strict_pass": 0})
        bucket["total"] += 1

        parseable, _ = is_parseable_schema(row)
        if parseable:
            parseable_total += 1
            bucket["parseable"] += 1

        errors = validate_row(row, existing_sentences=seen_sentences, existing_ids=seen_ids)
        seen_ids.add(row_id)
        seen_sentences.update(extract_course_sentences(row))
        if not errors:
            strict_total += 1
            bucket["strict_pass"] += 1
        else:
            error_counts.update(normalize_error_bucket(error) for error in errors)

        if task == "free_speak_eval":
            messages = row.get("messages") or []
            assistant = str(messages[2].get("content", "")) if len(messages) >= 3 else ""
            grammar, lexical = extract_band_scores(assistant)
            if grammar is not None and lexical is not None:
                expected = resolve_expected_band(row, references, band_source)
                if expected is not None:
                    band_diffs.append(abs((grammar + lexical) / 2.0 - expected))

    total = len(rows)
    by_task = {
        task: {
            "total": counts["total"],
            "parseable": counts["parseable"],
            "parseable_rate": round(rate_percent(counts["parseable"], counts["total"]), 1),
            "strict_pass": counts["strict_pass"],
            "strict_rate": round(rate_percent(counts["strict_pass"], counts["total"]), 1),
        }
        for task, counts in task_totals.items()
        if counts["total"] > 0
    }
    mae = (sum(band_diffs) / len(band_diffs)) if band_diffs else None

    return {
        "label": label or predictions_path.stem,
        "total": total,
        "parseable": parseable_total,
        "parseable_rate": round(rate_percent(parseable_total, total), 1),
        "strict_pass": strict_total,
        "strict_rate": round(rate_percent(strict_total, total), 1),
        "band_mae": round(mae, 2) if mae is not None else None,
        "band_count": len(band_diffs),
        "by_task": by_task,
        "top_errors": [
            {"reason": reason, "count": count}
            for reason, count in error_counts.most_common(max_error_buckets)
        ],
    }


def compare_predictions(
    baseline_path: Path,
    tuned_path: Path,
    reference_path: Path | None = None,
    baseline_label: str = "Base",
    tuned_label: str = "Fine-tuned",
    band_source: str = "target",
) -> dict[str, Any]:
    baseline = evaluate_predictions(
        baseline_path, reference_path, baseline_label, band_source=band_source
    )
    tuned = evaluate_predictions(tuned_path, reference_path, tuned_label, band_source=band_source)
    band_delta = None
    if tuned["band_mae"] is not None and baseline["band_mae"] is not None:
        band_delta = round(tuned["band_mae"] - baseline["band_mae"], 2)

    return {
        "baseline": baseline,
        "tuned": tuned,
        "deltas": {
            "parseable_pp": round(tuned["parseable_rate"] - baseline["parseable_rate"], 1),
            "strict_pp": round(tuned["strict_rate"] - baseline["strict_rate"], 1),
            "band_mae": band_delta,
        },
    }


def format_pp_delta(baseline_rate: float, tuned_rate: float) -> str:
    delta = tuned_rate - baseline_rate
    sign = "+" if delta >= 0 else ""
    return f"**{sign}{delta:.1f} pp**"


def render_evaluation_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### Evaluation: {report['label']}",
        "",
        "| Metric | Score | Count |",
        "|---|---:|---:|",
        f"| Parseable Schema | {report['parseable_rate']:.1f}% | {report['parseable']}/{report['total']} |",
        f"| Strict Validator Pass | {report['strict_rate']:.1f}% | {report['strict_pass']}/{report['total']} |",
    ]

    for task in VALID_TASKS:
        metrics = report["by_task"].get(task)
        if metrics:
            lines.append(
                f"| {task} (Strict) | {metrics['strict_rate']:.1f}% | {metrics['strict_pass']}/{metrics['total']} |"
            )

    if report["band_mae"] is not None:
        lines.append(
            f"| Band MAE (lower is better) | {report['band_mae']:.2f} | n={report['band_count']} |"
        )

    if report["top_errors"]:
        lines.extend(["", "Top strict-validation error buckets:"])
        for entry in report["top_errors"]:
            lines.append(f"- `{entry['count']}` x {entry['reason']}")

    return "\n".join(lines)


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    baseline = comparison["baseline"]
    tuned = comparison["tuned"]
    lines = [
        f"| Metric | {baseline['label']} | {tuned['label']} | Δ |",
        "|---|---:|---:|---:|",
        f"| **Parseable Schema** | {baseline['parseable_rate']:.1f}% ({baseline['parseable']}/{baseline['total']}) | "
        f"**{tuned['parseable_rate']:.1f}% ({tuned['parseable']}/{tuned['total']})** | "
        f"{format_pp_delta(baseline['parseable_rate'], tuned['parseable_rate'])} |",
        f"| **Strict Validator Pass** | {baseline['strict_rate']:.1f}% ({baseline['strict_pass']}/{baseline['total']}) | "
        f"**{tuned['strict_rate']:.1f}% ({tuned['strict_pass']}/{tuned['total']})** | "
        f"{format_pp_delta(baseline['strict_rate'], tuned['strict_rate'])} |",
    ]

    for task in VALID_TASKS:
        base_metrics = baseline["by_task"].get(task)
        tuned_metrics = tuned["by_task"].get(task)
        if base_metrics and tuned_metrics:
            label = f"{TASK_LABELS.get(task, task)} ({tuned_metrics['total']})"
            lines.append(
                f"| {label} | {base_metrics['strict_rate']:.1f}% ({base_metrics['strict_pass']}/{base_metrics['total']}) | "
                f"**{tuned_metrics['strict_rate']:.1f}% ({tuned_metrics['strict_pass']}/{tuned_metrics['total']})** | "
                f"{format_pp_delta(base_metrics['strict_rate'], tuned_metrics['strict_rate'])} |"
            )

    if baseline["band_mae"] is not None and tuned["band_mae"] is not None:
        mae_delta = tuned["band_mae"] - baseline["band_mae"]
        sign = "+" if mae_delta > 0 else ""
        lines.append(
            f"| **Band MAE** *(lower is better)* | {baseline['band_mae']:.2f} | **{tuned['band_mae']:.2f}** | **{sign}{mae_delta:.2f}** |"
        )

    return "\n".join(lines)
