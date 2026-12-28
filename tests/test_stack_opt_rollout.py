"""Tests for fail-closed diffusion kernel hints, dormant reclaim, and JEPA seam."""

from __future__ import annotations

import unittest

from atlas_diffusers.stack_opt import (
    lookup_diffusion_kernel_hint,
    probe_dormant_reclaim_bit_exact,
    validate_jepa_prediction_telemetry,
)


class TestDiffusersStackOpt(unittest.TestCase):
    def test_fail_closed_hints(self) -> None:
        self.assertIsNone(lookup_diffusion_kernel_hint("sm89", "kb_l2_conv2d_silu", enabled=False))
        for arch in ("sm70", "sm75", "sm80", "sm86", "cpu"):
            self.assertIsNone(lookup_diffusion_kernel_hint(arch, "kb_l2_conv2d_silu", enabled=True))
        h = lookup_diffusion_kernel_hint("sm120", "kb_l1_bmm_strided", enabled=True)
        self.assertIsNotNone(h)
        assert h is not None
        self.assertLessEqual(h["max_abs_err"], 0.06)

    def test_dormant_reclaim_bit_exact_and_toggle_off(self) -> None:
        off = probe_dormant_reclaim_bit_exact(enabled=False, size_mib=2)
        self.assertFalse(off["attempted"])
        self.assertTrue(off["ok"] and off["guards_bit_exact"])
        on = probe_dormant_reclaim_bit_exact(enabled=True, size_mib=2)
        self.assertTrue(on["attempted"] and on["ok"] and on["guards_bit_exact"])
        self.assertGreater(on["advised_bytes"], 0)

    def test_jepa_prediction_telemetry_no_raw_tensors(self) -> None:
        pred = {
            "schema": "atlas.jepa.prediction.v1",
            "model_sha256": "a" * 64,
            "context_shape": [28, 192],
            "prediction_shape": [36, 192],
            "dtype": "float32",
            "context_sha256": "b" * 64,
            "prediction_sha256": "c" * 64,
        }
        self.assertIsNone(validate_jepa_prediction_telemetry(pred, private_eval_enabled=False))
        self.assertEqual(validate_jepa_prediction_telemetry(pred, private_eval_enabled=True), pred)
        with self.assertRaises(ValueError):
            validate_jepa_prediction_telemetry(dict(pred, raw_tensor=[1.0]))


if __name__ == "__main__":
    unittest.main()
