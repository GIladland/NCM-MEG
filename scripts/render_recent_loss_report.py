#!/usr/bin/env python3
"""Summarize frozen read-only loss snapshots and render a scientific figure."""
import collections
import json
from pathlib import Path
import statistics


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path("campaign-status/recent_losses_20261110")
    snapshot = json.loads((out / "snapshot.json").read_text())
    extra = json.loads((out / "direct80_snapshot.json").read_text())
    runs = {**snapshot["runs"], **extra["runs"]}
    vocab = json.loads((out / "latest_vocabulary.json").read_text())
    families = {"Ordered768": [237], "Ordered3072": [241],
                "Pooled768": [233], "Direct NCM": [204, 205, 226],
                "Strict-word NCM": [192]}
    summary = {"observed_at_utc": snapshot["observed_at_utc"],
               "scope": snapshot["scope"], "families": {}}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    lines = ["# Recent NCM loss review", "",
             "Existing seed-82 historical400 development artifacts and W&B training samples only. No new inference or fitting. All400 are development-exposed; this is not the new validation278 campaign.", ""]
    lexical_lines = ["| Model (epoch / update) | Content matched / shuffled / uplift | All-word matched / shuffled / uplift |",
                     "| --- | --- | --- |"]
    loss_lines = ["| Model | First validation CE | Epoch16 CE | Latest epoch / update / CE | Minimum recorded CE (epoch) |",
                  "| --- | ---: | ---: | --- | --- |"]
    details = []
    for name, ids in families.items():
        epochs = {p["epoch"]: p for eid in ids for p in runs[str(eid)]["epochs"]}
        rows = [epochs[k] for k in sorted(epochs)
                if epochs[k]["validation_teacher_forced_loss"] is not None]
        if not rows:
            continue
        first, latest = rows[0], rows[-1]
        best = min(rows, key=lambda r: r["validation_teacher_forced_loss"])
        e16 = epochs.get(16)
        samples = [{k: v for k, v in sample.items() if isinstance(v, (int, float))}
                   for sample in runs[str(ids[0])].get("wandb_training", {}).get("training_minibatch_samples", [])
                   if isinstance(sample.get("train/total"), (int, float))]
        grouped = collections.defaultdict(list)
        for sample in samples:
            if "train/code" in sample and "train/epoch" in sample:
                grouped[int(sample["train/epoch"])].append(sample)
        sample_means = {str(e): {k: statistics.mean(s[k] for s in ss if k in s)
                       for k in sorted({k for s in ss for k in s if k.startswith("train/")})}
                       for e, ss in sorted(grouped.items())}
        def loss(r): return r["validation_teacher_forced_loss"]
        info = {"first": first, "latest": latest, "minimum_loss": best,
                "epoch16_loss": loss(e16) if e16 else None,
                "training_sample_count": len(samples),
                "training_sample_means_by_epoch": sample_means,
                "training_sample_semantics": "Unweighted means of logged minibatches, NOT full-epoch means; train mode and condition dropout differ from matched eval validation."}
        summary["families"][name] = info
        e16text = f"{loss(e16):.6f}" if e16 else "unavailable"
        loss_lines.append(f"| {name} | {loss(first):.6f} | {e16text} | {latest['epoch']} / {latest['update']} / {loss(latest):.6f} | {loss(best):.6f} ({best['epoch']}) |")
        f1 = latest["strict_f1"]; secondary = latest["secondary_metrics"]
        matched_all = secondary["matched"]["all_word_macro_f1"]
        shuffled_all = secondary["shuffled"]["all_word_macro_f1"]
        lexical_lines.append(f"| {name} ({latest['epoch']} / {latest['update']}) | {f1['matched']:.6f} / {f1['shuffled']:.6f} / {f1['matched']-f1['shuffled']:+.6f} | {matched_all:.6f} / {shuffled_all:.6f} / {matched_all-shuffled_all:+.6f} |")
        x = [r["epoch"] for r in rows]; y = [loss(r) for r in rows]
        curve, = axes[0, 0].plot(x, y, label=name)
        color = curve.get_color()
        late = [r for r in rows if r["epoch"] >= 20]
        axes[0, 1].plot([r["epoch"] for r in late], [loss(r) for r in late], color=color)
        if grouped:
            axes[1, 0].plot(sorted(grouped), [sample_means[str(e)]["train/code"] for e in sorted(grouped)], color=color)
        axes[1, 1].plot(x, [r["strict_f1"]["matched"] - r["strict_f1"]["shuffled"] for r in rows], color=color)
        details.extend(["", f"## {name} latest saved complete epoch", "",
                        f"Epoch {latest['epoch']}, update {latest['update']}. All400 rows, same checkpoint and rows for each control.", "",
                        "| Condition | Strict-content F1 | All-word F1 |",
                        "| --- | ---: | ---: |"])
        for condition, score in latest["strict_f1"].items():
            allword = latest["secondary_metrics"][condition]["all_word_macro_f1"]
            details.append(f"| {condition} | {score:.8f} | {allword:.8f} |")
        strict = latest["strict_f1"]
        sec = latest["secondary_metrics"]
        details.extend(["", f"Matched-minus-shuffled: content {strict['matched']-strict['shuffled']:+.8f}; all-word {sec['matched']['all_word_macro_f1']-sec['shuffled']['all_word_macro_f1']:+.8f}.", ""])
        c = latest["normalized_sentence_concentration_matched"]
        raw = latest["collapse_diagnostics"]["matched"]
        details.append("Most repeated normalized sentences: " + "; ".join(f"{text!r}: {count}/400" for text,count in c["most_common"][:3]) + ".")
        details.extend(["", f"Normalized top1/top5/top10: {c['top1']:.2%}/{c['top5']:.2%}/{c['top10']:.2%}; shared-output rows {c['shared_output_rows_fraction']:.2%}; unique {c['unique_outputs']}. Raw top1/top5/top10: {raw['top1_fraction']:.2%}/{raw['top5_fraction']:.2%}/{raw['top10_fraction']:.2%}; unique {raw['unique_outputs']}; effective modes {raw['effective_modes']:.2f}; adjacent-repeat rows {raw['adjacent_repeat_row_fraction']:.2%}; empties {raw['empty_fraction']:.2%}."])
        vocabulary = vocab[str(ids[-1])]
        assert vocabulary['sha256'] == latest['sha256'], 'Vocabulary/checkpoint panel mismatch'
        details.extend(["", "| Condition | Generated word types | Generated content types | Correct content tokens | Correct content types | Rows with content hit |",
                        "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for condition, counts in vocabulary['conditions'].items():
            details.append(f"| {condition} | " + " | ".join(str(counts[k]) for k in ['distinct_generated_words','distinct_generated_content_words','correct_content_tokens','distinct_correct_content_types','content_hit_rows']) + " |")
        if sample_means:
            epoch = max(grouped)
            details.extend(["", f"Latest logged training epoch {epoch}: " + ", ".join(f"{k}={v:.6f}" for k,v in sample_means[str(epoch)].items() if k != "train/epoch") + f" ({len(grouped[epoch])} sampled minibatches; not a full-epoch mean)."])
    titles = ["Matched validation code CE: all epochs", "Matched validation code CE: epoch20 onward",
              "Training code CE: means of logged minibatches", "Generated strict-content F1: matched minus shuffled"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title); ax.set_xlabel("Completed / logged epoch"); ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Nats per code position")
    axes[0, 1].set_ylabel("Nats per code position")
    axes[1, 0].set_ylabel("Nats per code position (train mode)")
    axes[1, 1].set_ylabel("F1 difference"); axes[1, 1].axhline(0, color="black", lw=.6)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Recent NCM losses and lexical uplift · seed82 · exposed development400")
    fig.savefig(out / "loss_curves.png", dpi=160)
    fig.savefig(out / "loss_curves.svg")
    plt.close(fig)
    summary["diagnostic_accounting"] = extra["diagnostic_accounting"]
    summary["available_per_level_diagnostics"] = list(snapshot["loss_diagnostics"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines.extend(lexical_lines)
    lines.extend(["", "## Loss trajectories", ""])
    lines.extend(loss_lines)
    lines.extend(["", "Validation code CE is matched teacher-forced cross-entropy over all200 code positions, with the shipped level-position weighting. It is not free-generation accuracy. Most later curves plateau near1.33; the minimum-loss epoch is descriptive and does not choose the model. Training samples have dropout and condition dropout and cannot establish a comparable eval-mode generalization gap.", "",
                  "Historic per-level training curves and validation shuffled CE were not logged. The registered NCM260 frozen diagnostic is separate; retained later checkpoints cannot recreate missing original varsity peaks. T5 is still a fitted capacity experiment, so there is no held400 T5 loss curve yet. Absolute T5 and NCM CE are not comparable.", "",
                  "![Loss curves](loss_curves.png)"])
    lines.extend(details)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({name: {"latest_epoch": v['latest']['epoch'],
        "latest_update": v['latest']['update'], "latest_CE": v['latest']['validation_teacher_forced_loss'],
        "minimum_epoch": v['minimum_loss']['epoch'],
        "minimum_CE": v['minimum_loss']['validation_teacher_forced_loss'],
        "training_samples": v['training_sample_count']} for name,v in summary['families'].items()}, indent=2))


if __name__ == "__main__":
    main()
