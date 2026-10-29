"""Frozen recording and split policy for the full 56xy56zr campaign."""

import hashlib
import re
from collections import defaultdict


CHECKPOINT_SHA256 = "1709db9d807dfb522da5a8b40e4a0f61229ee3cc85431a80a6cc6b4f29fbf74e"
PREPROCESSING = "bads+headpos+sss+notch+bp+ds"
EXCLUDED_GROUPS = ["0:11:Sherlock1:2", "0:12:Sherlock1:2"]


def run_keys(book):
    sessions = {
        1: range(1, 11), 2: [i for i in range(1, 13) if i != 2],
        3: [i for i in range(1, 13) if i != 2],
        4: [i for i in range(1, 13) if i not in (2, 9)],
        5: range(1, 16), 6: [i for i in range(1, 14) if i not in (3, 10)],
        7: range(1, 15), 8: range(1, 11),
    }[book]
    return [("0", str(s), f"Sherlock{book}", "1") for s in sessions]


def allowed_keys():
    return [k for b in range(1, 9) for k in run_keys(b)]


def assert_allowed(key):
    if tuple(map(str, key)) not in allowed_keys():
        raise ValueError(f"recording outside training-corpus allowlist: {key}")


def development_groups(seed=82):
    """Reserve one complete original training recording per book, before inference."""
    result = []
    for book in range(1, 9):
        keys = [":".join(k) for k in run_keys(book)]
        result.append(min(keys, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()))
    return result


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def resolve_window(onset, offset, recording_samples):
    """Mirror the legacy dataset's boundary clamp and one-sample zero-duration fallback."""
    start, end = max(0, onset), min(offset, recording_samples)
    if end <= start:
        end = min(recording_samples, start + 1)
    if not 0 <= start < end <= recording_samples:
        raise ValueError("window lies outside the recording")
    return start, end


def text_key(text):
    return " ".join(words(text))


def grams(text):
    tokens = words(text)
    if len(tokens) < 8:
        return set()
    return {tuple(tokens[i:i + 5]) for i in range(len(tokens) - 4)}


def assign_splits(rows):
    """Purge exact/strong text overlap from train; preserve every source row."""
    dev = set(development_groups())
    references = [r["sentence"] for r in rows if r["group"] in dev]
    exact = {text_key(t) for t in references}
    reference_grams = [grams(t) for t in references]
    inverted = defaultdict(set)
    for i, gs in enumerate(reference_grams):
        for gram in gs:
            inverted[gram].add(i)
    result = []
    for row in rows:
        if row["group"] in dev:
            result.append("validation")
            continue
        if text_key(row["sentence"]) in exact:
            result.append("excluded_exact_text_overlap")
            continue
        gs = grams(row["sentence"])
        candidates = set().union(*(inverted[g] for g in gs)) if gs else set()
        overlaps = any(len(gs & reference_grams[i]) / len(gs | reference_grams[i]) >= .8 for i in candidates)
        result.append("excluded_near_text_overlap" if overlaps else "train")
    return result
