import json
from pathlib import Path
from typing import Any


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)
    labeled = [row for row in results if isinstance(row.get("correct"), bool)]
    hallucination_labeled = [
        row for row in results if isinstance(row.get("hallucinated"), bool)
    ]
    latencies = [float(row["latency_ms"]) for row in results if row.get("latency_ms") is not None]
    costs = [
        float(row["estimated_cost_usd"])
        for row in results
        if row.get("estimated_cost_usd") is not None
    ]
    citation_precision = [
        len(set(row.get("citations", [])) & set(row.get("expected_sources", [])))
        / max(1, len(set(row.get("citations", []))))
        for row in results
        if row.get("expected_sources") is not None
    ]
    citation_recall = [
        len(set(row.get("citations", [])) & set(row.get("expected_sources", [])))
        / max(1, len(set(row.get("expected_sources", []))))
        for row in results
        if row.get("expected_sources") is not None
    ]
    return {
        "queries": count,
        "answer_accuracy": (
            sum(row["correct"] for row in labeled) / len(labeled) if labeled else None
        ),
        "hallucination_rate": (
            sum(row["hallucinated"] for row in hallucination_labeled)
            / len(hallucination_labeled)
            if hallucination_labeled
            else None
        ),
        "citation_precision": sum(citation_precision) / len(citation_precision)
        if citation_precision
        else None,
        "citation_recall": sum(citation_recall) / len(citation_recall) if citation_recall else None,
        "mean_response_time_ms": sum(latencies) / len(latencies) if latencies else None,
        "mean_cost_per_query_usd": sum(costs) / count if costs and count else None,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as data_file:
        return [json.loads(line) for line in data_file if line.strip()]
