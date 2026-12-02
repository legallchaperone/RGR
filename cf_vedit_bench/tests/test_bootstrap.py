import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bootstrap


def _spread(count, low=0.0, high=1.0):
    step = (high - low) / max(count - 1, 1)
    return {f"g{index:02d}": low + index * step for index in range(count)}


class MeanCiTest(unittest.TestCase):
    def test_point_is_the_macro_mean_and_ci_brackets_it(self):
        result = bootstrap.bootstrap_mean_ci(_spread(20), resamples=500)
        self.assertAlmostEqual(result["point"], 0.5)
        self.assertLess(result["ci_low"], result["point"])
        self.assertGreater(result["ci_high"], result["point"])
        self.assertEqual(result["n_units"], 20)

    def test_same_seed_reproduces_the_interval_exactly(self):
        values = _spread(15)
        first = bootstrap.bootstrap_mean_ci(values, resamples=400, seed=7)
        second = bootstrap.bootstrap_mean_ci(values, resamples=400, seed=7)
        self.assertEqual(first["ci_low"], second["ci_low"])
        self.assertEqual(first["ci_high"], second["ci_high"])

    def test_dict_order_does_not_change_the_draw(self):
        values = _spread(12)
        reversed_order = dict(reversed(list(values.items())))
        forward = bootstrap.bootstrap_mean_ci(values, resamples=300, seed=3)
        backward = bootstrap.bootstrap_mean_ci(reversed_order, resamples=300, seed=3)
        self.assertEqual(forward["ci_low"], backward["ci_low"])

    def test_fewer_units_widen_the_interval(self):
        wide = bootstrap.bootstrap_mean_ci(_spread(8), resamples=800)
        narrow = bootstrap.bootstrap_mean_ci(_spread(64), resamples=800)
        self.assertGreater(
            wide["ci_high"] - wide["ci_low"],
            narrow["ci_high"] - narrow["ci_low"],
        )

    def test_single_unit_is_flagged_degenerate_not_certain(self):
        result = bootstrap.bootstrap_mean_ci({"g0": 0.4}, resamples=100)
        self.assertTrue(result["degenerate"])
        self.assertEqual(result["point"], 0.4)

    def test_empty_input_is_refused(self):
        with self.assertRaises(bootstrap.BootstrapError):
            bootstrap.bootstrap_mean_ci({})


class PairedDeltaTest(unittest.TestCase):
    def test_consistent_per_unit_win_excludes_zero(self):
        left = {f"g{i}": 0.6 for i in range(20)}
        right = {f"g{i}": 0.4 for i in range(20)}
        result = bootstrap.paired_delta_ci(left, right, resamples=600)
        self.assertAlmostEqual(result["point"], 0.2)
        self.assertGreater(result["ci_low"], 0.0)
        self.assertEqual(result["fraction_at_or_below_zero"], 0.0)

    def test_pairing_is_stronger_than_comparing_marginal_intervals(self):
        left = {f"g{i}": i / 19 + 0.05 for i in range(20)}
        right = {f"g{i}": i / 19 for i in range(20)}
        left_ci = bootstrap.bootstrap_mean_ci(left, resamples=600)
        right_ci = bootstrap.bootstrap_mean_ci(right, resamples=600)
        self.assertLess(left_ci["ci_low"], right_ci["ci_high"])  # marginals overlap
        delta = bootstrap.paired_delta_ci(left, right, resamples=600)
        self.assertGreater(delta["ci_low"], 0.0)  # paired test still separates

    def test_mismatched_units_are_refused(self):
        with self.assertRaises(bootstrap.BootstrapError):
            bootstrap.paired_delta_ci({"a": 1.0, "b": 0.5}, {"a": 0.5})


class WeightedTrackTest(unittest.TestCase):
    def setUp(self):
        self.tracks = {
            "sim": {f"s{i}": 0.8 for i in range(30)},
            "real": {f"r{i}": 0.4 for i in range(27)},
        }
        self.weights = {"sim": 0.5, "real": 0.5}

    def test_equal_weights_ignore_differing_task_counts(self):
        result = bootstrap.weighted_track_ci(self.tracks, self.weights, resamples=400)
        self.assertAlmostEqual(result["point"], 0.6)
        self.assertEqual(result["n_units_by_track"], {"real": 27, "sim": 30})

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(bootstrap.BootstrapError):
            bootstrap.weighted_track_ci(self.tracks, {"sim": 0.5, "real": 0.9}, resamples=10)

    def test_every_track_needs_a_weight(self):
        with self.assertRaises(bootstrap.BootstrapError):
            bootstrap.weighted_track_ci(self.tracks, {"sim": 1.0}, resamples=10)

    def test_result_records_its_weights_for_provenance(self):
        result = bootstrap.weighted_track_ci(self.tracks, self.weights, resamples=100)
        self.assertEqual(result["weights"], {"sim": 0.5, "real": 0.5})
        self.assertEqual(result["seed"], bootstrap.DEFAULT_SEED)


if __name__ == "__main__":
    unittest.main()
