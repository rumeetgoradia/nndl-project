"""Check that deployment reproduces the local subclass decision rule."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "needs ML dependencies"
)
class FusionExportTests(unittest.TestCase):
    def test_parent_rejection_and_confidence(self) -> None:
        import torch

        from nndl.leaderboard.fusion_export import routed_labels

        # The highest logit belongs to a dog, but the first three parents are birds.
        logits = torch.tensor([[20.0, 8.0, 0.0], [20.0, 0.0, 8.0], [20.0, 3.0, 3.0], [20.0, 0.0, 0.0]])
        predictions = routed_labels(
            logits,
            ["0", "0", "0", "3"],
            ["12", "7", "55"],
            {"7": "0", "12": "1", "55": "0"},
            {"superclass": "3", "subclass": "87"},
            0.993,
        )
        self.assertEqual(predictions, ["7", "55", "87", "87"])

    def test_high_logits_can_still_be_below_the_probability_cutoff(self) -> None:
        import torch

        from nndl.leaderboard.fusion_export import routed_labels

        logits = torch.tensor([[10.0, 8.0, 0.0, 0.0], [0.0, 0.0, 10.0, 8.0]])
        labels = routed_labels(
            logits,
            ["1", "0"],
            ["4", "5", "6", "7"],
            {"4": "1", "5": "1", "6": "0", "7": "0"},
            {"superclass": "3", "subclass": "87"},
            0.92,
        )
        self.assertEqual(labels, ["87", "87"])
