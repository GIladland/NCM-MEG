from brainncm.t5_collapse import normalize_sentence, sentence_concentration


def test_normalization_hides_only_case_and_whitespace():
    assert normalize_sentence("  A  Cat\n") == "a cat"
    assert normalize_sentence("a cat.") != normalize_sentence("a cat")


def test_multi_input_fraction_counts_all_rows_in_repeated_modes():
    result = sentence_concentration(["x", "x", "y", "z", "z"])
    assert result["multi_input_output_rows"] == 4
    assert result["multi_input_output_fraction"] == 0.8
    assert result["unique_outputs"] == 3
    assert result["most_repeated"][0] == ("x", 2)
