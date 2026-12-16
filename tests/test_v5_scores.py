"""Check score scaling and calibration ties in the v5 rejection rule."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "needs ML dependencies"
)
class V5ScoreTests(unittest.TestCase):
    def test_confidence_and_distance_share_a_familiar_rank_scale(self) -> None:
        import numpy as np

        from nndl.leaderboard.v5_scores import NoveltyScores

        calibration = NoveltyScores(np.array([0.001, 0.01, 0.1, 0.7]), np.array([-5.0, -2.0, 1.0, 4.0]))
        familiar = calibration.familiar_reference(np.array([True, True, True, False]))
        queries = NoveltyScores(np.array([0.01, 0.2]), np.array([-6.0, 0.0]))
        np.testing.assert_allclose(queries.mix(familiar, 0.5), [1 / 3, 5 / 6])

    def test_cutoff_keeps_parent_rejections_and_includes_tied_novel_scores(self) -> None:
        import numpy as np

        from nndl.leaderboard.v5_scores import matched_cutoff

        scores = np.array([0.1, 0.8, 0.8, 0.7, 0.2])
        novel = np.array([True, True, True, True, False])
        parent_rejected = np.array([True, False, False, False, False])
        cutoff = matched_cutoff(scores, novel, parent_rejected, target=2)
        self.assertEqual((parent_rejected | (scores > cutoff)).tolist(), [True, True, True, False, False])
