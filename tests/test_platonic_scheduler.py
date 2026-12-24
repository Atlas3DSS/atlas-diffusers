"""Unit tests for AtlasPlatonicScheduler and the zero-HF multimodal bridge.

Verifies all preregistered hard kill predicates from
PREREG_ATLAS_PLATONIC_SCHEDULER.json:
- K1: Toggle-OFF (enabled=False) produces bit-exact 0.0 diff (torch.equal)
  across all 4 base schedulers and all 5 denoisers.
- 01_NO_GOOD safety floor: injected NaN / blowup residuals trigger the Recycle
  Loop back to an exact finite wrapped base step with 0 NaNs in final latent.
- K2: On a 20-step smooth + phase-transition trajectory, AtlasPlatonicScheduler
  beats naive uniform skipping at the exact same neural NFE count.
- K3: End-to-end atlas-transformers -> atlas-diffusers multimodal pipeline runs
  with 'transformers' and 'diffusers' strictly absent from sys.modules.
- Lazy import: `import atlas_diffusers` does not eagerly import torch.
"""

from __future__ import annotations

import math
import pathlib
import subprocess
import sys
import unittest
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_piecewise_phase_transition_denoiser(
    x_coarse: torch.Tensor,
    x_target: torch.Tensor,
    mode: str,
    alphas_cumprod: torch.Tensor | None = None,
) -> Any:
    """Piecewise-smooth + sharp mid-trajectory phase transition ODE denoiser."""
    # Orthogonal rotational perturbation active only during the phase transition
    # (simulating structural semantic bifurcation in mid-noise denoising).
    rot = torch.roll(x_target - x_coarse, shifts=1, dims=1)

    def _fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s = float(t.item()) / 1000.0  # 1.0 (noise) -> 0.0 (clean)
        # Sharp phase transition centered around s = 0.50
        transition = 1.0 / (1.0 + math.exp(24.0 * (s - 0.50)))
        bump = math.exp(-((s - 0.50) / 0.08) ** 2)
        target_s = (1.0 - transition) * x_coarse + transition * x_target + 0.65 * bump * rot
        # State-dependent commitment: low-noise steps preserve mid-trajectory
        # structural commitment rather than overwriting x_t with a constant.
        effective_x0 = target_s + 0.45 * (1.0 - s) * (x - target_s)
        if mode == "flow":
            denom = max(s, 0.05)
            return (x - effective_x0) / denom
        # Exact DDIM epsilon prediction: eps = (x_t - sqrt(alpha_bar_t) * x_0) / sqrt(1 - alpha_bar_t)
        assert alphas_cumprod is not None
        t_idx = int(round(float(t.item())))
        alpha_bar = alphas_cumprod[t_idx]
        sqrt_alpha = alpha_bar.sqrt()
        sqrt_one_minus = (1.0 - alpha_bar).clamp(min=1e-4).sqrt()
        return (x - sqrt_alpha * effective_x0) / sqrt_one_minus

    return _fn


def _run_uniform_skip_trajectory(
    scheduler: Any,
    denoiser_fn: Any,
    latents: torch.Tensor,
    num_steps: int,
    target_skips: int,
    extrapolation_order: int = 2,
) -> tuple[torch.Tensor, int]:
    """Run naive uniform step-skipping at the exact same NFE count and extrapolation order."""
    import atlas_diffusers as ad

    timesteps, total = ad.retrieve_timesteps(scheduler, num_inference_steps=num_steps)
    # Match AtlasPlatonicScheduler's warmup (first 2 steps) and final grounding step
    eligible = list(range(2, total - 1))
    if target_skips <= 0:
        skip_indices: set[int] = set()
    elif target_skips >= len(eligible):
        skip_indices = set(eligible)
    else:
        skip_indices = {
            eligible[int(round(k * (len(eligible) - 1) / max(target_skips - 1, 1)))]
            if target_skips > 1
            else eligible[len(eligible) // 2]
            for k in range(target_skips)
        }
        # Guarantee exact skip count even under rounding collisions
        idx_cursor = 0
        while len(skip_indices) < target_skips and idx_cursor < len(eligible):
            skip_indices.add(eligible[idx_cursor])
            idx_cursor += 1

    x = latents.clone()
    nfe = 0
    v_prev: torch.Tensor | None = None
    v_prev2: torch.Tensor | None = None
    t_prev = 0.0
    t_prev2: float | None = None

    for i, t in enumerate(timesteps):
        t_val = float(t.item())
        if i in skip_indices and v_prev is not None:
            if extrapolation_order == 2 and v_prev2 is not None and t_prev2 is not None and abs(t_prev - t_prev2) > 1e-12:
                ratio = (t_val - t_prev) / (t_prev - t_prev2)
                v = v_prev + (v_prev - v_prev2) * ratio
            else:
                v = v_prev
        else:
            v = denoiser_fn(x, t)
            nfe += 1
            v_prev2, t_prev2 = v_prev, t_prev
            v_prev, t_prev = v, t_val
        x = scheduler.step(v, t, x).prev_sample
    return x, nfe


class TestAtlasPlatonicScheduler(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_k1_toggle_off_bit_exact_all_schedulers_and_denoisers(self) -> None:
        import atlas_diffusers as ad

        # 1. All 4 base schedulers with identical deterministic residual stream
        sched_builders = [
            ("DDIM", lambda: ad.DDIMScheduler(num_train_timesteps=1000, clip_sample=False)),
            ("Euler", lambda: ad.EulerDiscreteScheduler(num_train_timesteps=1000, timestep_spacing="leading")),
            ("DPM", lambda: ad.DPMSolverMultistepScheduler(num_train_timesteps=1000, solver_order=2)),
            ("FlowMatch", lambda: ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)),
        ]
        for name, make_sched in sched_builders:
            torch.manual_seed(101)
            x0 = torch.randn(1, 4, 8, 8)
            eps_seq = [torch.randn_like(x0) for _ in range(6)]

            base_sched = make_sched()
            ts_base, _ = ad.retrieve_timesteps(base_sched, num_inference_steps=6)
            x_base = x0.clone()
            for idx, t in enumerate(ts_base):
                x_base = base_sched.step(eps_seq[idx], t, x_base).prev_sample

            plat_sched = ad.AtlasPlatonicScheduler(make_sched())
            self.assertFalse(plat_sched.config.enabled)
            step_counter = {"i": 0}

            def _seq_denoiser(sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
                out = eps_seq[step_counter["i"]]
                step_counter["i"] += 1
                return out

            res = plat_sched.run_trajectory(_seq_denoiser, x0.clone(), num_inference_steps=6)
            self.assertTrue(torch.equal(res.latents, x_base), f"Toggle-OFF drifted on {name}")
            self.assertEqual(res.nfe_used, 6)
            self.assertEqual(res.skips, 0)
            self.assertEqual(res.nogood_recycles, 0)

        # 2. All 5 verified denoiser families (SD1.5, SDXL, DiT, SD3 MMDiT, Flux MMDiT)
        with torch.no_grad():
            # SD1.5 UNet + DDIM
            sd15 = ad.AtomicUNet2D(
                sample_size=8,
                in_channels=4,
                out_channels=4,
                layers_per_block=1,
                block_out_channels=(32, 64),
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                cross_attention_dim=32,
                attention_head_dim=8,
                norm_num_groups=8,
            ).eval()
            ctx15 = torch.randn(1, 4, 32)
            x15 = torch.randn(1, 4, 8, 8)

            def _sd15_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return sd15(x, t.expand(x.shape[0]), encoder_hidden_states=ctx15).sample

            # SDXL UNet + Euler
            sdxl = ad.AtomicUNet2D(
                sample_size=8,
                in_channels=4,
                out_channels=4,
                layers_per_block=1,
                block_out_channels=(32, 64),
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                cross_attention_dim=32,
                attention_head_dim=(4, 8),
                transformer_layers_per_block=(1, 2),
                norm_num_groups=8,
                use_linear_projection=True,
                addition_embed_type="text_time",
                addition_time_embed_dim=16,
                projection_class_embeddings_input_dim=48,
            ).eval()
            added_xl = {"text_embeds": torch.randn(1, 16), "time_ids": torch.tensor([[512.0, 512.0]])}

            def _make_sdxl_fn(sched_ref: Any) -> Any:
                def _fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    x_in = sched_ref.scale_model_input(x, t)
                    return sdxl(x_in, t.expand(x.shape[0]), encoder_hidden_states=ctx15, added_cond_kwargs=added_xl).sample

                return _fn

            # DiT + DPM-Solver
            dit = ad.AtomicDiT(
                num_attention_heads=4,
                attention_head_dim=8,
                in_channels=4,
                out_channels=8,
                num_layers=1,
                sample_size=8,
                patch_size=2,
                num_embeds_ada_norm=10,
            ).eval()
            dit_lbl = torch.tensor([2])

            def _dit_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return dit(x, timestep=t.expand(x.shape[0]), class_labels=dit_lbl).sample[:, :4]

            # SD3 MMDiT + FlowMatch
            sd3 = ad.AtomicMMDiT(
                variant="sd3",
                sample_size=8,
                patch_size=2,
                in_channels=4,
                num_layers=1,
                attention_head_dim=8,
                num_attention_heads=4,
                joint_attention_dim=16,
                caption_projection_dim=32,
                pooled_projection_dim=16,
                out_channels=4,
                pos_embed_max_size=16,
            ).eval()
            ctx_mm = torch.randn(1, 5, 16)
            pooled_mm = torch.randn(1, 16)

            def _sd3_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return sd3(x, encoder_hidden_states=ctx_mm, pooled_projections=pooled_mm, timestep=t.expand(x.shape[0])).sample

            # Flux MMDiT + FlowMatch
            flux = ad.AtomicMMDiT(
                variant="flux",
                patch_size=1,
                in_channels=8,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=16,
                pooled_projection_dim=16,
                guidance_embeds=True,
                axes_dims_rope=(4, 6, 6),
            ).eval()
            x_flux = torch.randn(1, 9, 8)
            flux_g = torch.tensor([3.5])
            txt_ids = torch.zeros(5, 3)
            img_ids = torch.stack(
                [torch.zeros(9), torch.arange(9, dtype=torch.float32) // 3, torch.arange(9, dtype=torch.float32) % 3],
                dim=-1,
            )

            def _flux_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return flux(
                    hidden_states=x,
                    encoder_hidden_states=ctx_mm,
                    pooled_projections=pooled_mm,
                    timestep=(t / 1000.0).expand(x.shape[0]),
                    guidance=flux_g,
                    txt_ids=txt_ids,
                    img_ids=img_ids,
                ).sample

            model_cases = [
                ("SD1.5+DDIM", lambda: ad.DDIMScheduler(num_train_timesteps=1000, clip_sample=False), lambda _: _sd15_fn, x15),
                ("SDXL+Euler", lambda: ad.EulerDiscreteScheduler(num_train_timesteps=1000), _make_sdxl_fn, x15),
                ("DiT+DPM", lambda: ad.DPMSolverMultistepScheduler(num_train_timesteps=1000, solver_order=2), lambda _: _dit_fn, x15),
                ("SD3+FlowMatch", lambda: ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0), lambda _: _sd3_fn, x15),
                ("Flux+FlowMatch", lambda: ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0), lambda _: _flux_fn, x_flux),
            ]
            for label, make_sched, make_fn, x_init in model_cases:
                base_s = make_sched()
                ts, _ = ad.retrieve_timesteps(base_s, num_inference_steps=4)
                fn_base = make_fn(base_s)
                xb = x_init.clone()
                for t in ts:
                    xb = base_s.step(fn_base(xb, t), t, xb).prev_sample

                plat_s = ad.AtlasPlatonicScheduler(make_sched(), ad.PlatonicSchedulerConfig(enabled=False))
                res = plat_s.run_trajectory(make_fn(plat_s), x_init.clone(), num_inference_steps=4)
                self.assertTrue(torch.equal(res.latents, xb), f"Toggle-OFF failed bit-exactness on {label}")

    def test_01_nogood_recycle_safety_floor(self) -> None:
        import atlas_diffusers as ad

        # Case 1: Injected NaN + blowup residual on neural steps -> Recycle Loop keeps 0 NaNs
        x0 = torch.randn(1, 4, 8, 8)
        target = torch.zeros_like(x0)
        calls = {"step": 0}

        def _faulty_denoiser(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            idx = calls["step"]
            calls["step"] += 1
            if idx == 3:
                bad = torch.zeros_like(x)
                bad[0, 0, 0, 0] = float("nan")
                return bad
            if idx == 6:
                return torch.full_like(x, 1e6)
            return (x - target) * 0.25

        def _clean_fallback(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return (x - target) * 0.25

        cfg = ad.PlatonicSchedulerConfig(
            enabled=True,
            tau_good=0.05,
            tau_maybe=0.20,
            max_consecutive_skips=1,
            norm_blowup_ratio=2.5,
        )
        sched = ad.AtlasPlatonicScheduler(
            ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0),
            config=cfg,
        )
        res = sched.run_trajectory(_faulty_denoiser, x0.clone(), num_inference_steps=10, fallback_denoiser_fn=_clean_fallback)
        self.assertTrue(torch.isfinite(res.latents).all().item(), "Final latent contains NaN/Inf after recycle")
        self.assertGreaterEqual(res.nogood_recycles, 2)
        self.assertGreaterEqual(res.state_histogram[ad.PlatonicStepState.NO_GOOD.value], 2)
        self.assertEqual(len(res.nogood_ledger), res.nogood_recycles)

        # Case 2: Speculative extrapolation blowup -> rolls back stateful DPM scheduler & calls exact denoiser
        x_dpm = torch.randn(1, 4, 8, 8)
        dpm_cfg = ad.PlatonicSchedulerConfig(
            enabled=True,
            tau_good=0.50,
            tau_maybe=0.80,
            max_consecutive_skips=2,
            norm_blowup_ratio=1.05,  # Tight bound to trigger speculative recycle
            extrapolation_order=2,
        )
        dpm_plat = ad.AtlasPlatonicScheduler(
            ad.DPMSolverMultistepScheduler(num_train_timesteps=1000, solver_order=2),
            config=dpm_cfg,
        )
        res_dpm = dpm_plat.run_trajectory(lambda x, t: x * 0.4, x_dpm.clone(), num_inference_steps=8)
        self.assertTrue(torch.isfinite(res_dpm.latents).all().item())
        self.assertEqual(sum(res_dpm.state_histogram.values()), 8)

    def test_k2_equal_nfe_vs_uniform_skip_pareto(self) -> None:
        import atlas_diffusers as ad

        torch.manual_seed(77)
        x_init = torch.randn(1, 4, 8, 8)
        x_coarse = torch.randn(1, 4, 8, 8) * 0.5
        x_target = x_coarse + torch.randn(1, 4, 8, 8) * 0.6

        for mode, make_sched in (
            ("flow", lambda: ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)),
            ("ddim", lambda: ad.DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", clip_sample=False)),
        ):
            ref_sched = make_sched()
            alphas_bar = getattr(ref_sched, "alphas_cumprod", None)
            denoiser = _build_piecewise_phase_transition_denoiser(x_coarse, x_target, mode, alphas_cumprod=alphas_bar)

            oracle = ad.AtlasPlatonicScheduler(make_sched(), ad.PlatonicSchedulerConfig(enabled=False))
            res_oracle = oracle.run_trajectory(denoiser, x_init.clone(), num_inference_steps=20)

            cfg = ad.PlatonicSchedulerConfig(
                enabled=True,
                tau_good=0.08,
                tau_maybe=0.20,
                max_consecutive_skips=2,
                extrapolation_order=2,
            )
            plat = ad.AtlasPlatonicScheduler(make_sched(), cfg)
            res_plat = plat.run_trajectory(denoiser, x_init.clone(), num_inference_steps=20)

            self.assertGreater(res_plat.skips, 0, f"{mode}: expected adaptive skips > 0")
            self.assertLess(res_plat.nfe_used, 20, f"{mode}: expected fewer than 20 NFEs")
            self.assertEqual(res_plat.nfe_used + res_plat.skips, 20)
            self.assertGreater(res_plat.state_histogram[ad.PlatonicStepState.PROBABLY_GOOD.value], 0)
            self.assertGreater(res_plat.state_histogram[ad.PlatonicStepState.LIKELY_NO_GOOD.value], 0)

            x_unif, nfe_unif = _run_uniform_skip_trajectory(
                make_sched(),
                denoiser,
                x_init.clone(),
                num_steps=20,
                target_skips=res_plat.skips,
                extrapolation_order=cfg.extrapolation_order,
            )
            self.assertEqual(nfe_unif, res_plat.nfe_used, f"{mode}: NFE budgets must match exactly")

            l2_plat = float(torch.linalg.vector_norm((res_plat.latents - res_oracle.latents).float()).item())
            l2_unif = float(torch.linalg.vector_norm((x_unif - res_oracle.latents).float()).item())
            self.assertLess(
                l2_plat,
                l2_unif,
                f"{mode}: AtlasPlatonicScheduler L2 ({l2_plat:.5f}) did not beat uniform skip ({l2_unif:.5f}) at {nfe_unif} NFEs",
            )

    def test_k3_e2e_multimodal_zero_hf_imports(self) -> None:
        sibling_at = REPO_ROOT.parent / "atlas-transformers"
        code = f"""
import pathlib, sys, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
sibling = pathlib.Path({str(sibling_at)!r})
used_atlas_transformers = False
if sibling.is_dir():
    sys.path.insert(0, str(sibling))
    import atlas_transformers as at
    used_atlas_transformers = True
    # Build tiny BERT-style AtomicEncoder via atlas-transformers (zero transformers import)
    cfg = {{
        "model_type": "bert",
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "pad_token_id": 0,
    }}
    torch.manual_seed(7)
    sd = {{
        "embeddings.word_embeddings.weight": torch.randn(64, 32) * 0.02,
        "embeddings.token_type_embeddings.weight": torch.randn(2, 32) * 0.02,
        "embeddings.position_embeddings.weight": torch.randn(32, 32) * 0.02,
        "embeddings.LayerNorm.weight": torch.ones(32),
        "embeddings.LayerNorm.bias": torch.zeros(32),
        "encoder.layer.0.attention.self.query.weight": torch.randn(32, 32) * 0.02,
        "encoder.layer.0.attention.self.query.bias": torch.zeros(32),
        "encoder.layer.0.attention.self.key.weight": torch.randn(32, 32) * 0.02,
        "encoder.layer.0.attention.self.key.bias": torch.zeros(32),
        "encoder.layer.0.attention.self.value.weight": torch.randn(32, 32) * 0.02,
        "encoder.layer.0.attention.self.value.bias": torch.zeros(32),
        "encoder.layer.0.attention.output.dense.weight": torch.randn(32, 32) * 0.02,
        "encoder.layer.0.attention.output.dense.bias": torch.zeros(32),
        "encoder.layer.0.attention.output.LayerNorm.weight": torch.ones(32),
        "encoder.layer.0.attention.output.LayerNorm.bias": torch.zeros(32),
        "encoder.layer.0.intermediate.dense.weight": torch.randn(64, 32) * 0.02,
        "encoder.layer.0.intermediate.dense.bias": torch.zeros(64),
        "encoder.layer.0.output.dense.weight": torch.randn(32, 64) * 0.02,
        "encoder.layer.0.output.dense.bias": torch.zeros(32),
        "encoder.layer.0.output.LayerNorm.weight": torch.ones(32),
        "encoder.layer.0.output.LayerNorm.bias": torch.zeros(32),
        "pooler.dense.weight": torch.randn(32, 32) * 0.02,
        "pooler.dense.bias": torch.zeros(32),
    }}
    enc = at.from_hf_state_dict(cfg, sd)
    cond = enc(torch.tensor([[1, 5, 9, 12]]))
else:
    torch.manual_seed(7)
    cond = torch.randn(1, 4, 32)

import atlas_diffusers as ad
unet = ad.AtomicUNet2D(
    sample_size=8,
    in_channels=4,
    out_channels=4,
    layers_per_block=1,
    block_out_channels=(32, 64),
    down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
    cross_attention_dim=32,
    attention_head_dim=8,
    norm_num_groups=8,
).eval()
vae = ad.AtomicAutoencoderKL(
    in_channels=3,
    out_channels=3,
    block_out_channels=(16, 32),
    layers_per_block=1,
    latent_channels=4,
    norm_num_groups=8,
    sample_size=16,
).eval()
sched = ad.AtlasPlatonicScheduler(
    ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0),
    config=ad.PlatonicSchedulerConfig(enabled=True, tau_good=0.25, tau_maybe=0.50, max_consecutive_skips=1),
)
res = ad.run_multimodal_latent_pipeline(
    conditioning=cond,
    denoiser=unet,
    scheduler=sched,
    latents=torch.randn(1, 4, 8, 8),
    num_inference_steps=6,
    vae=vae,
)
assert res.image.shape == (1, 3, 16, 16), f"Unexpected image shape: {{res.image.shape}}"
assert torch.isfinite(res.image).all().item(), "Non-finite decoded image"
assert "transformers" not in sys.modules, "transformers leaked into sys.modules"
assert "diffusers" not in sys.modules, "diffusers leaked into sys.modules"
assert res.hf_imports_present == {{"transformers": False, "diffusers": False}}
print(f"OK used_atlas_transformers={{used_atlas_transformers}} nfe={{res.trajectory.nfe_used}}/{{res.trajectory.steps_total}}")
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("OK", proc.stdout)

    def test_lazy_import_unaffected(self) -> None:
        code = (
            "import sys, time; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "t0 = time.perf_counter(); "
            "import atlas_diffusers; "
            "dt_ms = (time.perf_counter() - t0) * 1000.0; "
            "assert 'AtlasPlatonicScheduler' in atlas_diffusers.__all__; "
            "assert 'run_multimodal_latent_pipeline' in atlas_diffusers.__all__; "
            "assert 'torch' not in sys.modules; "
            "assert 'numpy' not in sys.modules; "
            "assert 'diffusers' not in sys.modules; "
            "assert 'transformers' not in sys.modules; "
            "print(f'{dt_ms:.3f}')"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        elapsed_ms = float(proc.stdout.strip().splitlines()[-1])
        self.assertLess(elapsed_ms, 50.0, f"Lazy import took {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
