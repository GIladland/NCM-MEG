"""Secondary generation metrics; the strict content scorer remains primary."""

from collections import Counter
import re


def edit_counts(reference, generated):
    # Entries: distance, substitutions, deletions, insertions. Ties prefer S, D, I.
    previous = [(j, 0, 0, j) for j in range(len(generated) + 1)]
    for i, target in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, output in enumerate(generated, 1):
            if target == output:
                current.append(previous[j - 1])
                continue
            s, d, ins = previous[j - 1], previous[j], current[j - 1]
            choices = [(s[0] + 1, s[1] + 1, s[2], s[3]),
                       (d[0] + 1, d[1], d[2] + 1, d[3]),
                       (ins[0] + 1, ins[1], ins[2], ins[3] + 1)]
            current.append(min(choices, key=lambda value: value[0]))
        previous = current
    return previous[-1]


def secondary_metrics(outputs, references):
    result = {}
    for condition, generations in outputs.items():
        total = {"reference_words": 0, "substitutions": 0, "deletions": 0, "insertions": 0}
        f1s = []
        for generated, reference in zip(generations, references):
            ref = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", reference.lower())
            gen = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", generated.lower())
            overlap = sum((Counter(ref) & Counter(gen)).values())
            f1s.append(2 * overlap / max(1, len(ref) + len(gen)))
            _, substitutions, deletions, insertions = edit_counts(ref, gen)
            total["reference_words"] += len(ref)
            total["substitutions"] += substitutions
            total["deletions"] += deletions
            total["insertions"] += insertions
        total["wer"] = (total["substitutions"] + total["deletions"] + total["insertions"]) / max(1, total["reference_words"])
        total["all_word_macro_f1"] = sum(f1s) / max(1, len(f1s))
        result[condition] = total
    return result
