import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import composite


def _real_rows(n=8, edit=1.0, consequence=1.0, preservation=1.0):
    return [
        {
            "scene_group": f"r{index}",
            "edit_success": edit,
            "consequence_axis": consequence,
            "preservation_axis": preservation,
        }
        for index in range(n)
    ]


def _sim_rows(n=8, target=1.0, consequence=1.0, preservation=1.0):
    return [
        {
            "scene_group": f"s{index}",
            "gain_target_clamped": target,
            "gain_consequence_clamped": consequence,
            "preservation": preservation,
        }
        for index in range(n)
    ]


def _summaries(real, sim):
    real_summary = {
        "edit_success": real[0], "consequence_axis": real[1], "preservation_axis": real[2],
        "judge": "vlm", "evaluation_mode": "automatic_diagnostic", "benchmark_eligible": False,
    }
    sim_summary = {
        "axes": {"target": sim[0], "consequence": sim[1], "preservation": sim[2]},
        "representation_space": "dinov2",
    }
    return real_summary, sim_summary


class TrackScoreTest(unittest.TestCase):
    def test_weights_are_the_published_ones(self):
        self.assertEqual(composite.AXIS_WEIGHTS, {"edit": 0.2, "consequence": 0.5, "preservation": 0.3})
        self.assertEqual(composite.TRACK_WEIGHTS, {"sim": 0.5, "real": 0.5})

    def test_consequence_carries_the_most_weight(self):
        self.assertGreater(
            composite.AXIS_WEIGHTS["consequence"],
            composite.AXIS_WEIGHTS["edit"] + composite.AXIS_WEIGHTS["preservation"] - 0.01,
        )

    def test_doing_nothing_scores_the_null_baseline(self):
        # Preserve everything, achieve nothing: 0.30, on both tracks.
        self.assertAlmostEqual(composite.track_score(0.0, 0.0, 1.0), composite.NULL_BASELINE)

    def test_unmeasured_axis_yields_no_score(self):
        self.assertIsNone(composite.track_score(1.0, None, 1.0))


class CompositeTest(unittest.TestCase):
    def build(self, real=(1.0, 1.0, 1.0), sim=(1.0, 1.0, 1.0), **kwargs):
        real_summary, sim_summary = _summaries(real, sim)
        return composite.build_composite(
            real_summary, _real_rows(8, *real), sim_summary, _sim_rows(8, *sim),
            resamples=200, seed=1, **kwargs,
        )

    def test_perfect_on_both_tracks_scores_one(self):
        self.assertAlmostEqual(self.build()["s_overall"], 1.0)

    def test_tracks_are_weighted_equally_despite_differing_task_counts(self):
        real_summary, sim_summary = _summaries((0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        result = composite.build_composite(
            real_summary, _real_rows(30, 0.0, 0.0, 1.0),
            sim_summary, _sim_rows(5, 1.0, 1.0, 1.0),
            resamples=200, seed=1,
        )
        # 30 real groups vs 5 sim groups, but the split stays 50/50.
        self.assertAlmostEqual(result["s_overall"], 0.5 * 1.0 + 0.5 * composite.NULL_BASELINE)

    def test_null_baseline_lands_at_thirty_percent_on_both_tracks(self):
        result = self.build(real=(0.0, 0.0, 1.0), sim=(0.0, 0.0, 1.0))
        self.assertAlmostEqual(result["tracks"]["real"]["score"], composite.NULL_BASELINE)
        self.assertAlmostEqual(result["tracks"]["sim"]["score"], composite.NULL_BASELINE)
        self.assertAlmostEqual(result["s_overall"], composite.NULL_BASELINE)

    def test_every_axis_is_reported_beside_the_composite(self):
        result = self.build()
        for track in ("real", "sim"):
            self.assertEqual(
                set(result["tracks"][track]["axes"]),
                {"edit", "consequence", "preservation"},
            )

    def test_ceiling_asymmetry_is_declared_not_hidden(self):
        interpretation = self.build()["interpretation"]
        self.assertFalse(interpretation["ceiling_comparable"])
        self.assertEqual(interpretation["null_baseline"], composite.NULL_BASELINE)

    def test_overall_carries_a_bootstrap_interval(self):
        result = self.build(real=(0.5, 0.5, 0.9), sim=(0.6, 0.4, 0.8))
        interval = result["s_overall_ci"]
        self.assertEqual(interval["weights"], {"sim": 0.5, "real": 0.5})
        self.assertLessEqual(interval["ci_low"], result["s_overall"] + 1e-9)
        self.assertGreaterEqual(interval["ci_high"], result["s_overall"] - 1e-9)
        self.assertEqual(interval["n_units_by_track"], {"real": 8, "sim": 8})

    def test_missing_track_axis_refuses_to_produce_an_overall(self):
        real_summary, sim_summary = _summaries((1.0, 1.0, 1.0), (1.0, None, 1.0))
        with self.assertRaises(composite.CompositeError):
            composite.build_composite(
                real_summary, _real_rows(), sim_summary, _sim_rows(), resamples=50
            )


if __name__ == "__main__":
    unittest.main()
