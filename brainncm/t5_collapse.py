"""Whole-sentence concentration diagnostics with raw and normalized strings."""

from __future__ import annotations

from collections import Counter
import math
import re


def normalize_sentence(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def sentence_concentration(rows: list[str]) -> dict[str, object]:
    counts = Counter(rows)
    total = len(rows)
    ranked = counts.most_common(10)
    probabilities = [count / total for count in counts.values()] if total else []
    entropy = -sum(value * math.log(value) for value in probabilities)
    return {
        "rows": total,
        "most_repeated": ranked,
        "top1_fraction": ranked[0][1] / total if ranked and total else 0.0,
        "top5_fraction": sum(count for _, count in ranked[:5]) / max(1, total),
        "top10_fraction": sum(count for _, count in ranked[:10]) / max(1, total),
        "multi_input_output_rows": sum(count for count in counts.values() if count > 1),
        "multi_input_output_fraction": sum(count for count in counts.values() if count > 1) / max(1, total),
        "unique_outputs": len(counts),
        "unique_output_fraction": len(counts) / max(1, total),
        "effective_modes": math.exp(entropy),
    }


def raw_and_normalized_sentence_concentration(outputs: dict[str, list[str]]) -> dict[str, dict[str, object]]:
    return {
        condition: {
            "raw": sentence_concentration(rows),
            "case_whitespace_normalized": sentence_concentration([normalize_sentence(row) for row in rows]),
        }
        for condition, rows in outputs.items()
    }
