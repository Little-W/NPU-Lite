"""Independent held-out rows and codebook identity protect scale-only fitting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compiler.tvm_backend import qwen25_lm_head_group_reconstruction as fit
from compiler.tvm_backend.qwen25_matrix_abi_contract import token_dynamic_w4a8_matrix


class GroupReconstructionTests(unittest.TestCase):
    def test_joint_fit_improves_heldout_and_rejects_regressing_column(self):
        rng = np.random.default_rng(19)
        train = rng.normal(size=(64, 3, 4))
        heldout = rng.normal(size=(24, 3, 4))
        truth = np.asarray([[0.8, 1.2, 0.9, 1.3], [1.3, 0.8, 1.1, 0.9], [1.1, 1.1, 1.2, 0.8]])
        target = np.einsum("rgc,gc->rc", train, truth)
        heldout_target = np.einsum("rgc,gc->rc", heldout, truth)
        heldout_target[:, -1] = heldout[:, :, -1].sum(axis=1)
        ratio, metrics = fit.fit_group_ratios(train, target, heldout, heldout_target,
                                              ridge=1e-6, maximum_ratio=2.0)
        np.testing.assert_allclose(ratio[:, :3], truth[:, :3], rtol=1e-5)
        np.testing.assert_array_equal(ratio[:, -1], np.ones(3))
        self.assertEqual(metrics["accepted_columns"], 3)
        self.assertLess(metrics["heldout_squared_error_after"], metrics["heldout_squared_error_before"])

    def test_activation_features_use_existing_matrix_abi(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(3, 256)).astype(np.float32)
        x[0] = 0
        codes, scales = fit.token_a8(x)
        _, trace = token_dynamic_w4a8_matrix(x, np.full((256, 2), 8, dtype=np.uint8),
            np.full((2, 2), 8, dtype=np.uint8), np.full((2, 2), 0.25, dtype=np.float32), group_size=128)
        np.testing.assert_array_equal(codes, trace.activation_codes)
        np.testing.assert_array_equal(scales, trace.activation_scales.astype(np.float32))

    def test_profile_cannot_be_applied_to_another_codebook_or_scale(self):
        codes = np.full((256, 3), 8, dtype=np.uint8)
        scales = np.full((2, 3), 0.25, dtype=np.float32)
        metadata = dict(format=fit.FORMAT, group_size=128, heldout_rows=4,
            codes_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
            base_scales_sha256=hashlib.sha256(scales.tobytes()).hexdigest(),
            metrics=dict(heldout_squared_error_before=2.0, heldout_squared_error_after=1.0))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "profile.npz"
            np.savez(p, metadata_json=np.asarray(json.dumps(metadata)), scales=scales*1.1)
            np.testing.assert_allclose(fit.load_group_scales(p, codes, scales), scales*1.1)
            for changed_codes, changed_scales in [(codes+1, scales), (codes, scales*2)]:
                with self.assertRaisesRegex(ValueError, "codebook/held-out"):
                    fit.load_group_scales(p, changed_codes, changed_scales)
            metadata["metrics"]["heldout_squared_error_after"] = 3.0
            np.savez(p, metadata_json=np.asarray(json.dumps(metadata)), scales=scales)
            with self.assertRaises(ValueError):
                fit.load_group_scales(p, codes, scales)


if __name__ == "__main__":
    unittest.main()
