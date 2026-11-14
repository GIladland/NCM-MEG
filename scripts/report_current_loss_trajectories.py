#!/usr/bin/env python3
"""Summarize and plot already-recorded seed82 loss trajectories."""

import argparse
import json
import math
from pathlib import Path


def slope(points):
    if len(points) < 2:
        return None
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    xbar = sum(xs) / len(xs)
    ybar = sum(ys) / len(ys)
    denom = sum((x - xbar) ** 2 for x in xs)
    return sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / denom if denom else None


def percent_change(first, last):
    return 100.0 * (last - first) / first


def fmt(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def summarize_full(record):
    train = record["training"]
    valid = record["validation"]
    code_key = "token_CE" if "token_CE" in train[-1]["means"] else "code_CE"
    matched = [(row["epoch"], row["validation"]["matched"]) for row in valid]
    shuffled = [(row["epoch"], row["validation"]["shuffled"]) for row in valid]
    gaps = [(row["epoch"], row["validation"]["shuffled"] - row["validation"]["matched"]) for row in valid]
    train_code = [(row["epoch"], row["means"][code_key]) for row in train]
    train_total = [(row["epoch"], row["means"]["total"]) for row in train]
    minimum = min(matched, key=lambda pair: pair[1])
    latest = valid[-1]
    latest_train = train[-1]
    window = min(5, len(valid))
    return {
        "latest_epoch": latest["epoch"], "latest_update": latest["update"],
        "target_epochs": record["target_epochs"], "target_updates": record["target_updates"],
        "validation_first": matched[0][1], "validation_latest": matched[-1][1],
        "validation_minimum": minimum[1], "validation_minimum_epoch": minimum[0],
        "validation_recent_slope_per_epoch": slope(matched[-window:]),
        "validation_shuffled_latest": shuffled[-1][1],
        "validation_gap_latest": gaps[-1][1],
        "validation_gap_first": gaps[0][1],
        "validation_gap_recent_slope_per_epoch": slope(gaps[-window:]),
        "training_code_first": train_code[0][1], "training_code_latest": train_code[-1][1],
        "training_code_change_percent": percent_change(train_code[0][1], train_code[-1][1]),
        "training_code_recent_slope_per_epoch": slope(train_code[-min(5, len(train_code)):]),
        "training_total_first": train_total[0][1], "training_total_latest": train_total[-1][1],
        "training_total_change_percent": percent_change(train_total[0][1], train_total[-1][1]),
        "training_total_recent_slope_per_epoch": slope(train_total[-min(5, len(train_total)):]),
        "training_probe_latest": latest["training32_probe"],
        "latest_components": latest_train["means"],
    }


def render_plots(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"O768": "#7357c8", "O3072": "#e27832", "DIRECT": "#248c79", "T5O768": "#3f72c6"}
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
    ncm = ["O768", "O3072", "DIRECT"]
    for family in ncm:
        rows = data["full_corpus"][family]["validation"]
        epochs = [row["epoch"] for row in rows]
        axes[0, 0].plot(epochs, [row["validation"]["matched"] for row in rows], color=colors[family], label=family)
        axes[0, 0].plot(epochs, [row["validation"]["shuffled"] for row in rows], color=colors[family], ls="--", alpha=.55)
    axes[0, 0].set_title("NCM validation278 CE: matched solid, shuffled dashed")
    axes[0, 0].set_ylabel("all-200-code position-weighted CE")
    rows = data["full_corpus"]["T5O768"]["validation"]
    epochs = [row["epoch"] for row in rows]
    axes[0, 1].plot(epochs, [row["validation"]["matched"] for row in rows], color=colors["T5O768"], label="matched")
    axes[0, 1].plot(epochs, [row["validation"]["shuffled"] for row in rows], color="#d96136", ls="--", label="shuffled")
    axes[0, 1].set_title("T5 validation278 token CE")
    axes[0, 1].set_ylabel("non-padding token CE")
    for family, record in data["full_corpus"].items():
        rows = record["training"]
        key = "token_CE" if family == "T5O768" else "code_CE"
        axes[1, 0].plot([r["epoch"] for r in rows], [r["means"][key] for r in rows], color=colors[family], label=family)
        first = rows[0]["means"]["total"]
        axes[1, 1].plot([r["epoch"] for r in rows], [r["means"]["total"] / first for r in rows], color=colors[family], label=family)
    axes[1, 0].set_title("Complete-epoch training code/token CE")
    axes[1, 0].set_ylabel("raw code/token CE")
    axes[1, 1].set_title("Complete training objective, normalized to epoch1")
    axes[1, 1].set_ylabel("fraction of epoch1 total")
    for family, record in data["full_corpus"].items():
        rows = record["validation"]
        axes[2, 0].plot([r["epoch"] for r in rows], [r["validation"]["shuffled"] - r["validation"]["matched"] for r in rows], color=colors[family], label=family)
        axes[2, 1].plot([r["epoch"] for r in rows], [r["training32_probe"] for r in rows], color=colors[family], label=family)
    axes[2, 0].axhline(0, color="black", lw=.8)
    axes[2, 0].set_title("Validation MEG identity gap: shuffled CE − matched CE")
    axes[2, 0].set_ylabel("positive means matched MEG lowers loss")
    axes[2, 1].set_title("Fixed training32 eval-probe CE")
    axes[2, 1].set_ylabel("NCM/T5 scales differ")
    for ax in axes.flat:
        ax.set_xlabel("completed epoch")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("PrincipledNCM seed82 loss trajectories; target 60 epochs\nNCM code CE and T5 token CE are not numerically comparable")
    fig.savefig(out / "full_loss_trajectories.png", dpi=180)
    fig.savefig(out / "full_loss_trajectories.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (family, record) in zip(axes.flat, data["full_corpus"].items()):
        rows = record["training"]
        epochs = [r["epoch"] for r in rows]
        components = [
            ("weighted_code_CE", "code/token", "#3f72c6"),
            ("weighted_cosine", "3× cosine", "#d96136"),
            ("weighted_contrastive", "2× contrastive", "#29946c"),
            ("weighted_strict_presence", ".2× strict", "#8a6ab5"),
        ]
        for key, label, color in components:
            if key in rows[-1]["means"]:
                ax.plot(epochs, [r["means"].get(key, 0.0) for r in rows], label=label, color=color)
        ax.plot(epochs, [r["means"]["total"] for r in rows], label="total", color="black", lw=1.5)
        ax.set_title(family)
        ax.set_xlabel("completed epoch")
        ax.set_ylabel("weighted training loss")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Complete-epoch training objective decomposition")
    fig.savefig(out / "training_objective_components.png", dpi=180)
    fig.savefig(out / "training_objective_components.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {family: summarize_full(record) for family, record in data["full_corpus"].items()}
    lines = [
        "# Current seed82 loss trajectories", "",
        f"Observed {data['observed_at_utc']}. Existing telemetry only; no inference, model selection, or protected-panel access.", "",
        "## Full-corpus runs", "",
        "| Family | Latest / target | Train code/token CE first→latest | Total objective first→latest | Validation matched first→minimum(epoch)→latest | Latest shuffled | Latest shuffle−matched | Recent matched slope/epoch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, s in summaries.items():
        lines.append(
            f"| {family} | {s['latest_epoch']}/{s['target_epochs']} | {s['training_code_first']:.6f}→{s['training_code_latest']:.6f} ({s['training_code_change_percent']:+.1f}%) | "
            f"{s['training_total_first']:.6f}→{s['training_total_latest']:.6f} ({s['training_total_change_percent']:+.1f}%) | "
            f"{s['validation_first']:.6f}→{s['validation_minimum']:.6f}(e{s['validation_minimum_epoch']})→{s['validation_latest']:.6f} | "
            f"{s['validation_shuffled_latest']:.6f} | {s['validation_gap_latest']:+.6f} | {fmt(s['validation_recent_slope_per_epoch'], 7)} |"
        )
    lines += ["", "Recent slope is ordinary least squares over the last five completed validation epochs. Negative means the matched validation loss is still falling.", "",
              "## Latest complete-epoch training decomposition", "",
              "| Family | Code/token | 3× cosine | 2× contrastive | .2× strict | Total | ADA share of total |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for family, s in summaries.items():
        c = s["latest_components"]
        ada = c.get("weighted_cosine", 0.0) + c.get("weighted_contrastive", 0.0)
        lines.append(f"| {family} | {c.get('weighted_code_CE', math.nan):.6f} | {c.get('weighted_cosine', 0):.6f} | {c.get('weighted_contrastive', 0):.6f} | {c.get('weighted_strict_presence', 0):.6f} | {c['total']:.6f} | {ada/c['total']:.1%} |")
    lines += ["", "The ADA share is a scalar-objective share, not a gradient-norm or causal contribution estimate.", "",
              "## New ablations", "",
              "These are fitted smoke/capacity stages unless a full60 row exists. Their loss trajectories do not establish held-MEG performance.", "",
              "| Family | Furthest started stage | Progress | Code CE first→latest | Total first→latest | Status |",
              "|---|---|---:|---:|---:|---|"]
    for family, stages in data["ablations"].items():
        started = [stage for stage in stages if stage["started"]]
        stage = started[-1]
        training = stage["training"]
        if training:
            first, last = training[0]["means"], training[-1]["means"]
            code = f"{first['code_CE']:.6f}→{last['code_CE']:.6f}"
            total = f"{first['total']:.6f}→{last['total']:.6f}"
            progress = f"{stage['training_records_total']} updates/epochs logged"
        else:
            code = total = progress = "—"
        status = stage["result_status"] or ("running" if stage["started"] else "not started")
        lines.append(f"| {family} | {stage['stage']} ({stage['experiment']}) | {progress} | {code} | {total} | {status} |")
    lines += ["", "Seed83 is deferred. All full60 targets remain 60 epochs for seed82; missing seed83 does not convert development comparisons into replicated evidence."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n")
    (args.output / "summary.json").write_text(json.dumps({"observed_at_utc": data["observed_at_utc"], "families": summaries, "new_inference": False, "confirmation_opened": False}, indent=2) + "\n")
    if args.plot:
        render_plots(data, args.output)
    print(json.dumps({"report": str(args.output / "report.md"), "families": summaries}))


if __name__ == "__main__":
    main()
