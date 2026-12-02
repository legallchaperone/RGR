"""Tests for the differentiable soft-quadmask composition (numpy backend)."""
import sys
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from e2w_generation.soft_quadmask import (  # noqa: E402
    soft_quadmask, soft_quadmask_trainer, to_void_vae_input)


def _load_unit_gray(mo, ma):
    """Discrete VAE-direct gray: keep=1, affected=128/255, remove=0 (remove overrides)."""
    gray = np.ones_like(mo, dtype=np.float64)
    gray[ma > 0.5] = 128.0 / 255.0
    gray[mo > 0.5] = 0.0
    return gray


class SoftQuadmaskTest(unittest.TestCase):
    def test_hard_corners_match_void_levels(self):
        one, zero = np.array(1.0), np.array(0.0)
        self.assertAlmostEqual(float(soft_quadmask(one, zero)), 0.0)          # primary
        self.assertAlmostEqual(float(soft_quadmask(one, one)), 63 / 255)      # overlap
        self.assertAlmostEqual(float(soft_quadmask(zero, one)), 127 / 255)    # affected
        self.assertAlmostEqual(float(soft_quadmask(zero, zero)), 1.0)         # background

    def test_products_partition_unity_so_output_in_range(self):
        rng = np.random.default_rng(0)
        md = rng.random((4, 8, 8)); mi = rng.random((4, 8, 8))
        g = soft_quadmask(md, mi)
        self.assertTrue((g >= 0).all() and (g <= 1).all())
        self.assertEqual(g.shape, md.shape)

    def test_soft_value_is_convex_between_levels(self):
        g = float(soft_quadmask(np.array(0.5), np.array(0.0)))
        self.assertGreater(g, 0.0)
        self.assertLess(g, 1.0)

    def test_void_inversion_is_one_minus(self):
        g = soft_quadmask(np.array([0.2, 0.9]), np.array([0.1, 0.4]))
        np.testing.assert_allclose(to_void_vae_input(g), 1.0 - g)


class SoftQuadmaskTrainerTest(unittest.TestCase):
    """The VAE-direct (post-inversion) convention."""

    def test_hard_corners_match_load_unit_gray(self):
        cases = {
            "primary":  (1.0, 0.0, 0.0),          # remove
            "overlap":  (1.0, 1.0, 0.0),          # remove wins
            "affected": (0.0, 1.0, 128 / 255),    # affected only
            "keep":     (0.0, 0.0, 1.0),          # background
        }
        for name, (mo, ma, exp) in cases.items():
            got = float(soft_quadmask_trainer(np.array(mo), np.array(ma)))
            self.assertAlmostEqual(got, exp, msg=f"{name}: got {got}, want {exp}")

    def test_matches_discrete_load_unit_gray_on_random_hard_masks(self):
        rng = np.random.default_rng(1)
        mo = (rng.random((3, 8, 8)) > 0.5).astype(np.float64)
        ma = (rng.random((3, 8, 8)) > 0.5).astype(np.float64)
        np.testing.assert_allclose(soft_quadmask_trainer(mo, ma), _load_unit_gray(mo, ma))

    def test_is_NOT_the_pipeline_inverted_composition(self):
        mo, ma = np.array(1.0), np.array(0.0)                 # remove corner
        buggy = float(to_void_vae_input(soft_quadmask(mo, ma)))
        self.assertAlmostEqual(buggy, 1.0)
        self.assertAlmostEqual(float(soft_quadmask_trainer(mo, ma)), 0.0)

    def test_range_and_shape(self):
        rng = np.random.default_rng(2)
        mo = rng.random((2, 5, 5)); ma = rng.random((2, 5, 5))
        g = soft_quadmask_trainer(mo, ma)
        self.assertTrue((g >= 0).all() and (g <= 1).all())
        self.assertEqual(g.shape, mo.shape)


class SoftQuadmaskTorchTest(unittest.TestCase):
    def test_differentiable_if_torch_present(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        md = torch.rand(2, 4, 4, requires_grad=True)
        mi = torch.rand(2, 4, 4, requires_grad=True)
        g = soft_quadmask(md, mi)
        g.sum().backward()
        self.assertIsNotNone(md.grad)
        self.assertIsNotNone(mi.grad)


if __name__ == "__main__":
    unittest.main()
