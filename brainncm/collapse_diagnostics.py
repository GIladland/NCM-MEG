"""Prespecified descriptive diagnostics for generation mode collapse."""

from __future__ import annotations

from collections import Counter
import math


def collapse_diagnostics(outputs: dict[str, list[str]]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for condition, rows in outputs.items():
        counts = Counter(rows)
        total = len(rows)
        probabilities = [count / total for count in counts.values()] if total else []
        entropy = -sum(value * math.log(value) for value in probabilities)
        words = [row.split() for row in rows]
        ranked = counts.most_common(100)
        result[condition] = {
            "rows": total,
            "unique_outputs": len(counts),
            "unique_output_fraction": len(counts) / max(1, total),
            "effective_modes": math.exp(entropy),
            "top1_fraction": (ranked[0][1] / total) if ranked and total else 0.0,
            "top5_fraction": sum(value for _, value in ranked[:5]) / max(1, total),
            "top10_fraction": sum(value for _, value in ranked[:10]) / max(1, total),
            "top100_fraction": sum(value for _, value in ranked[:100]) / max(1, total),
            "adjacent_repeat_row_fraction": sum(
                any(tokens[i].casefold() == tokens[i - 1].casefold()
                    for i in range(1, len(tokens)))
                for tokens in words
            ) / max(1, total),
            "empty_fraction": sum(not row.strip() for row in rows) / max(1, total),
            "most_common": ranked[:10],
        }
    return result
