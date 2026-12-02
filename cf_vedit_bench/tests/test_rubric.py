import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rubric


class LevelTest(unittest.TestCase):
    def test_levels_are_zero_to_four_with_an_anchor_each(self):
        self.assertEqual(rubric.LEVELS, (0, 1, 2, 3, 4))
        self.assertEqual(set(rubric.LEVEL_ANCHORS), set(rubric.LEVELS))
        for text in rubric.LEVEL_ANCHORS.values():
            self.assertTrue(text.strip())

    def test_anchor_block_renders_every_level_once(self):
        lines = rubric.anchor_block().splitlines()
        self.assertEqual(len(lines), len(rubric.LEVELS))
        for level in rubric.LEVELS:
            self.assertIn(f"{level} = ", lines[level])

    def test_booleans_are_rejected_not_coerced(self):
        # True would silently read as level 1 ("essentially not met").
        with self.assertRaises(rubric.RubricError):
            rubric.validate_level(True, "edit_score")
        with self.assertRaises(rubric.RubricError):
            rubric.validate_level(False, "edit_score")

    def test_out_of_range_and_non_integers_are_rejected(self):
        for bad in (-1, 5, 2.5, "3", None):
            with self.assertRaises(rubric.RubricError):
                rubric.validate_level(bad, "edit_score")

    def test_normalize_maps_levels_onto_unit_interval(self):
        self.assertEqual(rubric.normalize(0), 0.0)
        self.assertEqual(rubric.normalize(2), 0.5)
        self.assertEqual(rubric.normalize(4), 1.0)


class AxisScoreTest(unittest.TestCase):
    def test_axis_score_is_the_mean_over_items(self):
        self.assertEqual(rubric.normalize_scores({"a": 4, "b": 0}), 0.5)
        self.assertEqual(rubric.normalize_scores({"a": 3, "b": 3, "c": 3}), 0.75)

    def test_copy_source_anchor_shape(self):
        # Preserve everything, achieve nothing: the lower-bound anchor.
        self.assertEqual(rubric.normalize_scores({"p1": 4, "p2": 4}), 1.0)
        self.assertEqual(rubric.normalize_scores({"e1": 0}), 0.0)

    def test_empty_axis_is_an_error_not_zero(self):
        # "no items to judge" must not be scored as "judged worst".
        with self.assertRaises(rubric.RubricError):
            rubric.normalize_scores({})


class ConsensusTest(unittest.TestCase):
    def test_consensus_is_the_median_and_stays_an_observed_level(self):
        self.assertEqual(rubric.ordinal_consensus([4, 3, 4]), 4)
        self.assertEqual(rubric.ordinal_consensus([0, 2, 4]), 2)
        self.assertIn(rubric.ordinal_consensus([1, 3, 3]), rubric.LEVELS)

    def test_even_rater_counts_are_refused(self):
        with self.assertRaises(rubric.RubricError):
            rubric.ordinal_consensus([3, 4])

    def test_wide_disagreement_is_flagged_not_raised(self):
        self.assertTrue(rubric.needs_adjudication([0, 3, 4]))
        self.assertFalse(rubric.needs_adjudication([3, 4, 4]))
        # Flagging must not block: consensus still returns.
        self.assertEqual(rubric.ordinal_consensus([0, 3, 4]), 3)


class AgreementTest(unittest.TestCase):
    def test_pairwise_agreement_credits_near_misses(self):
        self.assertEqual(rubric.pairwise_agreement([(4, 4), (2, 2)]), 1.0)
        self.assertEqual(rubric.pairwise_agreement([(4, 3)]), 0.75)
        self.assertEqual(rubric.pairwise_agreement([(4, 0)]), 0.0)

    def test_gate_threshold_is_not_the_binary_one(self):
        self.assertGreater(rubric.ORDINAL_AGREEMENT_THRESHOLD, 0.8)

    def test_exact_within_one_and_mae_are_reported_separately(self):
        pairs = [(4, 4), (4, 3), (4, 0)]
        self.assertAlmostEqual(rubric.exact_agreement(pairs), 1 / 3)
        self.assertAlmostEqual(rubric.within_one(pairs), 2 / 3)
        self.assertAlmostEqual(rubric.mean_absolute_error(pairs), 5 / 3)

    def test_quadratic_kappa_rewards_closeness(self):
        near = rubric.quadratic_weighted_kappa([(4, 3), (0, 1), (2, 2), (1, 0), (3, 4)])
        far = rubric.quadratic_weighted_kappa([(4, 0), (0, 4), (2, 2), (1, 4), (3, 0)])
        self.assertGreater(near, far)

    def test_degenerate_kappa_reports_perfect_not_zero_division(self):
        self.assertEqual(rubric.quadratic_weighted_kappa([(4, 4), (4, 4)]), 1.0)

    def test_icc_separates_a_consistent_panel_from_a_noisy_one(self):
        consistent = rubric.icc_2k([[4, 4, 3], [1, 0, 1], [3, 3, 3], [0, 1, 0]])
        noisy = rubric.icc_2k([[4, 0, 2], [1, 4, 0], [3, 0, 4], [0, 4, 2]])
        self.assertGreater(consistent, 0.8)
        self.assertGreater(consistent, noisy)

    def test_icc_stays_within_zero_and_one_when_raters_swamp_targets(self):
        noisy = rubric.icc_2k([[4, 0, 2], [1, 4, 0], [3, 0, 4], [0, 4, 2]])
        self.assertGreaterEqual(noisy, 0.0)
        self.assertLessEqual(noisy, 1.0)

    def test_icc_needs_two_targets_and_two_raters(self):
        with self.assertRaises(rubric.RubricError):
            rubric.icc_2k([[4, 4, 4]])
        with self.assertRaises(rubric.RubricError):
            rubric.icc_2k([[4], [3]])
        with self.assertRaises(rubric.RubricError):
            rubric.icc_2k([[4, 3], [3]])


if __name__ == "__main__":
    unittest.main()
