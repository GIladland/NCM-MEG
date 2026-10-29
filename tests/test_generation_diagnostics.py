import unittest
from brainncm.generation_diagnostics import edit_counts, secondary_metrics


class GenerationDiagnosticsTests(unittest.TestCase):
    def test_error_types_and_empty_output(self):
        self.assertEqual(edit_counts(["a", "b"], ["a", "c"]), (1, 1, 0, 0))
        self.assertEqual(edit_counts(["a", "b"], ["a"]), (1, 0, 1, 0))
        self.assertEqual(edit_counts(["a"], ["a", "b"]), (1, 0, 0, 1))
        self.assertEqual(edit_counts(["a", "b"], []), (2, 0, 2, 0))

    def test_repetition_and_case(self):
        m = secondary_metrics({"matched": ["Cat cat cat", ""]}, ["Cat", "Two words"])["matched"]
        self.assertEqual(m["insertions"], 2)
        self.assertEqual(m["deletions"], 2)
        self.assertEqual(m["wer"], 4 / 3)
        self.assertEqual(m["all_word_macro_f1"], .25)


if __name__ == "__main__":
    unittest.main()
