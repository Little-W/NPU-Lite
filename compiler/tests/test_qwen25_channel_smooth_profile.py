from __future__ import annotations

import unittest

import numpy as np

from compiler.tvm_backend import qwen25_channel_smooth_profile as smooth


class Qwen25ChannelSmoothProfileTests(unittest.TestCase):
    def test_channel_ranges_merge_equivalent_consumers(self) -> None:
        calibration = {
            "tensors": [
                {
                    "name": "q.input",
                    "channel_statistics": {"absolute_maximum": [1.0, 4.0, 2.0]},
                },
                {
                    "name": "k.input",
                    "channel_statistics": {"absolute_maximum": [3.0, 2.0, 5.0]},
                },
            ]
        }
        np.testing.assert_allclose(
            smooth._channel_amax(calibration, ["q.input", "k.input"]),
            [3.0, 4.0, 5.0],
        )

    def test_channel_factors_are_geometric_normalized_and_clamped(self) -> None:
        factors, metrics = smooth.channel_smooth_factors(
            np.asarray([1.0, 4.0, 16.0, 64.0]),
            np.asarray([1.0, 1.0, 4.0, 4.0]),
            alpha=0.5,
            maximum_factor=2.0,
        )
        self.assertEqual(factors.shape, (4,))
        self.assertLessEqual(float(np.max(factors)), 2.0)
        self.assertGreaterEqual(float(np.min(factors)), 0.5)
        self.assertGreater(metrics["activation_max_over_median_before"], 1.0)
        self.assertGreater(metrics["factor_max"], 1.0)

    def test_invalid_channel_geometry_is_rejected(self) -> None:
        with self.assertRaises(smooth.ChannelSmoothError):
            smooth.channel_smooth_factors(
                np.ones(5), np.ones(3),
                alpha=0.5, maximum_factor=8.0,
            )


if __name__ == "__main__":
    unittest.main()
