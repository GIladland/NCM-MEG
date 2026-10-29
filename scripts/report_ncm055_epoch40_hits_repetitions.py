#!/usr/bin/env python3
"""Render every NCM-055 epoch40 content hit and repetition diagnostic."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from brainncm.strict_content_words import strict_content_overlap_metrics


def adjacent_pairs(text: str) -> list[str]:
    words = text.lower().split()
    return [left for left, right in zip(words, words[1:]) if left == right]


def escaped(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch40", type=Path, required=True)
    parser.add_argument("--epoch37", type=Path, required=True)
    parser.add_argument("--epoch38", type=Path, required=True)
    parser.add_argument("--epoch39", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panels = {
        epoch: json.loads(path.read_text())
        for epoch, path in {
            37: args.epoch37,
            38: args.epoch38,
            39: args.epoch39,
            40: args.epoch40,
        }.items()
    }
    for epoch, panel in panels.items():
        if panel.get("epoch") != epoch or len(panel.get("targets", [])) != 400:
            raise ValueError(f"invalid epoch {epoch} panel")
    identities = list(zip(panels[40]["groups"], panels[40]["targets"]))
    if any(list(zip(panel["groups"], panel["targets"])) != identities for panel in panels.values()):
        raise ValueError("panel row identity/order changed")

    scores = {
        epoch: strict_content_overlap_metrics(panel["outputs"]["matched"], panel["targets"])["per_sample"]
        for epoch, panel in panels.items()
    }
    panel = panels[40]
    outputs = panel["outputs"]["matched"]
    hit_indices = [index for index, row in enumerate(scores[40]) if row["f1"] > 0]
    repeated_indices = [index for index, output in enumerate(outputs) if adjacent_pairs(output)]
    exact_groups: dict[str, list[int]] = defaultdict(list)
    for index, output in enumerate(outputs):
        exact_groups[output].append(index)
    exact_groups = {output: rows for output, rows in exact_groups.items() if len(rows) > 1}

    lines = [
        "# NCM-055 epoch 40: all content hits and repetitions",
        "",
        "This is a presentation-only extraction from the immutable archived full400 artifact. "
        "The generation pass had NCM dropout active, so it is descriptive and not valid deterministic-greedy evidence.",
        "",
        "## Trajectory and persistence",
        "",
        "| Epoch | Matched strict F1 | Nonzero hits | Primary margin |",
        "|---:|---:|---:|---:|",
    ]
    for epoch in range(37, 41):
        hits = sum(row["f1"] > 0 for row in scores[epoch])
        lines.append(
            f"| {epoch} | {panels[epoch]['strict_f1']['matched']:.8f} | "
            f"{hits}/400 ({hits / 4:.2f}%) | {panels[epoch]['margin']:.8f} |"
        )
    persistence = Counter(sum(scores[epoch][index]["f1"] > 0 for epoch in range(37, 40)) for index in hit_indices)
    lines.extend([
        "",
        "Among the 22 epoch-40 hit rows, prior-hit persistence across epochs 37–39 is: "
        + ", ".join(f"{count} prior epochs: {persistence[count]} rows" for count in range(4))
        + ".",
        "",
        "## All 22 epoch-40 nonzero content rows",
        "",
        "| Row | Group | Reference | Generation | Overlap | Strict F1 | Hit at e37/e38/e39 |",
        "|---:|---|---|---|---|---:|---|",
    ])
    for index in hit_indices:
        row = scores[40][index]
        overlap = ", ".join(f"{word}×{count}" for word, count in sorted(row["overlap_counts"].items()))
        history = "/".join("yes" if scores[epoch][index]["f1"] > 0 else "no" for epoch in range(37, 40))
        lines.append(
            f"| {index} | {escaped(panel['groups'][index])} | {escaped(panel['targets'][index])} | "
            f"{escaped(outputs[index])} | {escaped(overlap)} | {row['f1']:.6f} | {history} |"
        )

    pair_counts = Counter(pair for index in repeated_indices for pair in adjacent_pairs(outputs[index]))
    lines.extend([
        "",
        "## Every row with adjacent word repetition",
        "",
        f"There are **{len(repeated_indices)}/400 ({len(repeated_indices) / 4:.2f}%)** such rows, "
        f"containing {sum(pair_counts.values())} adjacent repeated pairs. Rows are sorted by panel index.",
        "",
        "| Row | Reference | Generation | Repeated adjacent words | Pair count |",
        "|---:|---|---|---|---:|",
    ])
    for index in repeated_indices:
        pairs = adjacent_pairs(outputs[index])
        counts = Counter(pairs)
        rendered = ", ".join(f"{word}×{count}" for word, count in sorted(counts.items()))
        lines.append(
            f"| {index} | {escaped(panel['targets'][index])} | {escaped(outputs[index])} | "
            f"{escaped(rendered)} | {len(pairs)} |"
        )

    lines.extend([
        "",
        "## Adjacent-repeat vocabulary",
        "",
        "| Repeated word | Adjacent-pair occurrences |",
        "|---|---:|",
    ])
    for word, count in sorted(pair_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {escaped(word)} | {count} |")

    lines.extend([
        "",
        "## Exact duplicate full generations",
        "",
        f"There are {len(exact_groups)} output strings used by more than one row.",
        "",
        "| Generation | Rows | Count |",
        "|---|---|---:|",
    ])
    for output, rows in sorted(exact_groups.items(), key=lambda item: (-len(item[1]), item[1][0], item[0])):
        lines.append(f"| {escaped(output)} | {', '.join(map(str, rows))} | {len(rows)} |")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "hits": len(hit_indices),
        "repetition_rows": len(repeated_indices),
        "adjacent_repeat_pairs": sum(pair_counts.values()),
        "exact_duplicate_strings": len(exact_groups),
        "persistence": dict(sorted(persistence.items())),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
