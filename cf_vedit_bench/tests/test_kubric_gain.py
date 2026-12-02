import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy
except ImportError:  # pragma: no cover - environment without numpy
    numpy = None

from kubric_bench import gain as gain_mod


def _clip(value, frames=5, height=8, width=8):
    return numpy.full((frames, height, width, 3), value, dtype=numpy.uint8)


def _mask(frames=5, height=8, width=8, region=None):
    mask = numpy.zeros((frames, height, width), dtype=bool)
    if region is None:
        mask[:, 2:5, 2:5] = True
    else:
        mask[region] = True
    return mask


@unittest.skipIf(numpy is None, "numpy not installed in this interpreter")
class GainIdentityTest(unittest.TestCase):
    def setUp(self):
        self.space = gain_mod.RgbSpace()
        self.space.prepare()
        self.factual = _clip(0)
        self.counterfactual = _clip(200)
        self.mask = _mask()

    def gain(self, output, mask=None):
        return gain_mod.masked_gain(
            self.space,
            self.factual,
            self.counterfactual,
            output,
            self.mask if mask is None else mask,
            epsilon=1e-9,
        )

    def test_doing_nothing_scores_zero(self):
        self.assertAlmostEqual(self.gain(self.factual)["gain"], 0.0, places=6)

    def test_perfect_edit_scores_one(self):
        self.assertAlmostEqual(self.gain(self.counterfactual)["gain"], 1.0, places=6)

    def test_partial_edit_lands_between(self):
        value = self.gain(_clip(100))["gain"]
        self.assertGreater(value, 0.4)
        self.assertLess(value, 0.6)

    def test_moving_away_from_the_counterfactual_goes_negative(self):
        result = gain_mod.masked_gain(
            self.space, _clip(100), _clip(120), _clip(0), self.mask, epsilon=1e-9
        )
        self.assertLess(result["gain"], 0.0)

    def test_gain_can_never_exceed_one(self):
        for value in (0, 50, 100, 200, 255):
            self.assertLessEqual(self.gain(_clip(value))["gain"], 1.0 + 1e-9)

    def test_only_the_masked_region_counts(self):
        # Change everything OUTSIDE the mask: the gain must not move.
        output = self.factual.copy()
        output[:, 6:, 6:, :] = 255
        self.assertAlmostEqual(self.gain(output)["gain"], 0.0, places=6)

    def test_empty_mask_reports_none_not_zero(self):
        empty = numpy.zeros_like(self.mask)
        result = self.gain(self.factual, mask=empty)
        self.assertIsNone(result["gain"])
        self.assertEqual(result["reason"], "empty_mask")

    def test_aggregation_is_mass_weighted_across_frames(self):
        mask = numpy.zeros((5, 8, 8), dtype=bool)
        mask[0] = True
        mask[1:, 0, 0] = True
        output = self.factual.copy()
        output[0] = self.counterfactual[0]  # solve the frame holding the mass
        result = gain_mod.masked_gain(
            self.space, self.factual, self.counterfactual, output, mask, epsilon=1e-9
        )
        self.assertGreater(result["gain"], 0.9)

    def test_effective_sample_size_tracks_the_region(self):
        small = gain_mod.masked_gain(
            self.space, self.factual, self.counterfactual, self.factual,
            _mask(region=(slice(None), slice(2, 3), slice(2, 3))), epsilon=1e-9,
        )
        large = self.gain(self.factual)
        self.assertLess(small["n_effective"], large["n_effective"])


@unittest.skipIf(numpy is None, "numpy not installed in this interpreter")
class MaskDecodeTest(unittest.TestCase):
    def test_void_levels_split_target_from_consequence(self):
        frames = numpy.array([[[0, 63, 127, 255]]], dtype=numpy.uint8)
        target = gain_mod.mask_from_levels(frames, gain_mod.MASK_TARGET_LEVELS)
        consequence = gain_mod.mask_from_levels(frames, gain_mod.MASK_CONSEQUENCE_LEVELS)
        self.assertEqual(target.tolist(), [[[True, True, False, False]]])
        self.assertEqual(consequence.tolist(), [[[False, False, True, False]]])

    def test_levels_tolerate_codec_wobble(self):
        frames = numpy.array([[[126, 129]]], dtype=numpy.uint8)
        consequence = gain_mod.mask_from_levels(frames, gain_mod.MASK_CONSEQUENCE_LEVELS)
        self.assertEqual(consequence.tolist(), [[[True, True]]])

    def test_dilate_grows_the_region_without_wrapping(self):
        mask = numpy.zeros((1, 5, 5), dtype=bool)
        mask[0, 2, 2] = True
        grown = gain_mod.dilate(mask, 1)
        self.assertEqual(int(grown.sum()), 5)  # centre plus 4 neighbours
        self.assertFalse(grown[0, 0, 0])


@unittest.skipIf(numpy is None, "numpy not installed in this interpreter")
class PreservationTest(unittest.TestCase):
    def test_untouched_outside_scores_one(self):
        space = gain_mod.RgbSpace()
        space.prepare()
        factual = _clip(0)
        protected = _mask()
        result = gain_mod.preservation(space, factual, factual, protected)
        self.assertAlmostEqual(result["preservation"], 1.0, places=6)

    def test_damage_outside_the_protected_region_is_penalised(self):
        space = gain_mod.RgbSpace()
        space.prepare()
        factual = _clip(0)
        output = factual.copy()
        output[:, 6:, 6:, :] = 255
        result = gain_mod.preservation(space, factual, output, _mask())
        self.assertLess(result["preservation"], 1.0)


if __name__ == "__main__":
    unittest.main()
