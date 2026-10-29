import unittest

from brainncm.legacy56_policy import allowed_keys, assert_allowed, assign_splits, development_groups, resolve_window


class Legacy56BoundaryTests(unittest.TestCase):
    def test_original_zero_duration_and_boundary_behavior(self):
        self.assertEqual(resolve_window(20, 20, 100), (20, 21))
        self.assertEqual(resolve_window(-1, 105, 100), (0, 100))
        with self.assertRaises(ValueError):
            resolve_window(100, 110, 100)

    def test_excluded_recordings_cannot_enter_exporter(self):
        keys = allowed_keys()
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual({k[2] for k in keys}, {f"Sherlock{i}" for i in range(1, 9)})
        for session in (11, 12):
            for run in (1, 2):
                with self.assertRaises(ValueError):
                    assert_allowed(("0", str(session), "Sherlock1", str(run)))
        with self.assertRaises(ValueError):
            assert_allowed(("0", "1", "Sherlock9", "1"))

    def test_group_split_and_text_purge(self):
        dev = development_groups()[0]
        train = next(":".join(k) for k in allowed_keys() if ":".join(k) not in development_groups())
        text = "The detective quietly opened the wooden door and examined the dusty room"
        rows = [{"group": dev, "sentence": text},
                {"group": train, "sentence": text.upper() + "."},
                {"group": train, "sentence": "The detective quietly opened the wooden door and examined the dusty room today"},
                {"group": train, "sentence": "A different narrative sentence has no overlapping content whatsoever"}]
        self.assertEqual(assign_splits(rows), ["validation", "excluded_exact_text_overlap", "excluded_near_text_overlap", "train"])
        self.assertEqual(len(development_groups()), 8)


if __name__ == "__main__":
    unittest.main()
