from brainncm.strict_content_words import (
    STRICT_CONTENT_VERSION,
    strict_content_overlap_metrics,
    strict_content_set,
    strict_content_tokens,
)


def test_core_lexical_v1_examples() -> None:
    assert STRICT_CONTENT_VERSION == "core_lexical_v1"
    assert strict_content_tokens("The detective found the hidden letter") == [
        "detective",
        "found",
        "hidden",
        "letter",
    ]
    assert strict_content_tokens("I'll do it yet, and you've done it") == ["done"]
    assert strict_content_set("letter letter found") == {"letter", "found"}


def test_overlap_is_multiset_aware() -> None:
    result = strict_content_overlap_metrics(
        ["I'll surely find the letter yet"],
        ["The detective found the hidden letter"],
    )
    assert result["f1"] == 1.0 / 3.0
    assert result["per_sample"][0]["overlap_counts"] == {"letter": 1}
