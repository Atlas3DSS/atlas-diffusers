"""Differential parity, Toggle-OFF=0.0 seam, safetensors, and fast-import tests.

Compares atlas-diffusers directly against pinned upstream Hugging Face
``diffusers`` on identical random-init float32 weights and inputs, requiring
``max_abs_diff <= 1e-5`` for every verified model and scheduler family.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


class TestFastImportAndZeroPickle(unittest.TestCase):
    def test_cold_package_import_no_torch_or_diffusers(self) -> None:
        code = (
            "import sys, time; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "t0 = time.perf_counter(); "
            "import atlas_diffusers; "
            "dt_ms = (time.perf_counter() - t0) * 1000.0; "
            "reg = atlas_diffusers.load_registry(); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'diffusers' not in sys.modules, 'diffusers eagerly imported'; "
            "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
            "assert reg['certifies_zero_unknowns'] is False; "
            "print(f'{dt_ms:.3f}')"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        elapsed_ms = float(proc.stdout.strip().splitlines()[-1])
        self.assertLess(elapsed_ms, 50.0, f"Cold package-only import took {elapsed_ms:.2f} ms (>= 50 ms)")

    def test_zero_pickle_rejects_legacy_extensions(self) -> None:
        from atlas_diffusers import safe_safetensors_loader

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("weights.bin", "weights.pt", "weights.ckpt", "weights.pkl"):
                p = pathlib.Path(tmp) / name
                p.write_bytes(b"not-a-safetensor")
                with self.assertRaises(ValueError):
                    safe_safetensors_loader(p)


class TestSchedulersParity(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_ddim_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        for pred_type in ("epsilon", "v_prediction"):
            hf = diffusers.DDIMScheduler(
                num_train_timesteps=1000,
                beta_schedule="scaled_linear",
                beta_start=0.00085,
                beta_end=0.012,
                clip_sample=False,
                prediction_type=pred_type,
            )
            at = ad.from_hf_model(hf)
            hf.set_timesteps(5)
            ts, n = ad.retrieve_timesteps(at, num_inference_steps=5)
            self.assertEqual(n, 5)
            self.assertEqual(_max_abs_diff(ts, hf.timesteps), 0.0)

            x_hf = torch.randn(2, 4, 8, 8)
            x_at = x_hf.clone()
            for t in hf.timesteps:
                eps = torch.randn_like(x_hf)
                x_hf = hf.step(eps, t, x_hf, eta=0.0).prev_sample
                x_at = at.step(eps, t, x_at, **ad.prepare_extra_step_kwargs(at, eta=0.0)).prev_sample
            self.assertLessEqual(_max_abs_diff(x_at, x_hf), 1e-5)

    def test_euler_discrete_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.EulerDiscreteScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            beta_start=0.00085,
            beta_end=0.012,
            timestep_spacing="leading",
            steps_offset=1,
        )
        at = ad.from_hf_model(hf)
        hf.set_timesteps(5)
        at.set_timesteps(5)
        self.assertLessEqual(_max_abs_diff(at.timesteps, hf.timesteps), 1e-5)
        self.assertLessEqual(_max_abs_diff(at.sigmas, hf.sigmas), 1e-5)

        x_hf = torch.randn(2, 4, 8, 8)
        x_at = x_hf.clone()
        for t in hf.timesteps:
            s_hf = hf.scale_model_input(x_hf, t)
            s_at = at.scale_model_input(x_at, t)
            self.assertLessEqual(_max_abs_diff(s_at, s_hf), 1e-5)
            eps = torch.randn_like(x_hf)
            x_hf = hf.step(eps, t, x_hf).prev_sample
            x_at = at.step(eps, t, x_at).prev_sample
        self.assertLessEqual(_max_abs_diff(x_at, x_hf), 1e-5)

    def test_dpm_solver_multistep_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.DPMSolverMultistepScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            beta_start=0.00085,
            beta_end=0.012,
            solver_order=2,
            algorithm_type="dpmsolver++",
            solver_type="midpoint",
        )
        at = ad.from_hf_model(hf)
        hf.set_timesteps(6)
        at.set_timesteps(6)
        self.assertLessEqual(_max_abs_diff(at.timesteps, hf.timesteps), 1e-5)

        x_hf = torch.randn(2, 4, 8, 8)
        x_at = x_hf.clone()
        for t in hf.timesteps:
            eps = torch.randn_like(x_hf)
            x_hf = hf.step(eps, t, x_hf).prev_sample
            x_at = at.step(eps, t, x_at).prev_sample
        self.assertLessEqual(_max_abs_diff(x_at, x_hf), 1e-5)

    def test_flow_match_euler_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
        at = ad.from_hf_model(hf)
        hf.set_timesteps(5)
        at.set_timesteps(5)
        self.assertLessEqual(_max_abs_diff(at.timesteps, hf.timesteps), 1e-5)
        self.assertLessEqual(_max_abs_diff(at.sigmas, hf.sigmas), 1e-5)

        x_hf = torch.randn(2, 4, 8, 8)
        x_at = x_hf.clone()
        for t in hf.timesteps:
            vel = torch.randn_like(x_hf)
            x_hf = hf.step(vel, t, x_hf).prev_sample
            x_at = at.step(vel, t, x_at).prev_sample
        self.assertLessEqual(_max_abs_diff(x_at, x_hf), 1e-5)


class TestModelsParity(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)

    def test_autoencoder_kl_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            block_out_channels=(32, 64),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=8,
            sample_size=16,
        ).eval()
        at = ad.from_hf_model(hf)

        x = torch.randn(2, 3, 16, 16)
        with torch.no_grad():
            enc_hf = hf.encode(x)
            enc_at = at.encode(x)
            z_hf = ad.retrieve_latents(enc_hf, sample_mode="argmax")
            z_at = ad.retrieve_latents(enc_at, sample_mode="argmax")
            dec_hf = hf.decode(z_hf).sample
            dec_at = at.decode(z_at).sample

        self.assertLessEqual(_max_abs_diff(z_at, z_hf), 1e-5)
        self.assertLessEqual(_max_abs_diff(dec_at, dec_hf), 1e-5)

    def test_unet_sd15_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.UNet2DConditionModel(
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
            use_linear_projection=False,
        ).eval()
        at = ad.from_hf_model(hf)

        sample = torch.randn(2, 4, 8, 8)
        t = torch.tensor([10, 250])
        ctx = torch.randn(2, 6, 32)
        with torch.no_grad():
            y_hf = hf(sample, t, encoder_hidden_states=ctx).sample
            y_at = at(sample, t, encoder_hidden_states=ctx).sample
        self.assertLessEqual(_max_abs_diff(y_at, y_hf), 1e-5)

    def test_unet_sdxl_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.UNet2DConditionModel(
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
        at = ad.from_hf_model(hf)

        sample = torch.randn(2, 4, 8, 8)
        t = torch.tensor([120, 777])
        ctx = torch.randn(2, 6, 32)
        added = {
            "text_embeds": torch.randn(2, 16),
            "time_ids": torch.tensor([[512.0, 512.0], [1024.0, 1024.0]]),
        }
        with torch.no_grad():
            y_hf = hf(sample, t, encoder_hidden_states=ctx, added_cond_kwargs=added).sample
            y_at = at(sample, t, encoder_hidden_states=ctx, added_cond_kwargs=added).sample
        self.assertLessEqual(_max_abs_diff(y_at, y_hf), 1e-5)

    def test_dit_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.DiTTransformer2DModel(
            num_attention_heads=4,
            attention_head_dim=8,
            in_channels=4,
            out_channels=8,
            num_layers=2,
            dropout=0.0,
            norm_num_groups=8,
            sample_size=8,
            patch_size=2,
            num_embeds_ada_norm=10,
        ).eval()
        at = ad.from_hf_model(hf)

        x = torch.randn(2, 4, 8, 8)
        t = torch.tensor([3, 19])
        labels = torch.tensor([1, 7])
        with torch.no_grad():
            y_hf = hf(x, timestep=t, class_labels=labels).sample
            y_at = at(x, timestep=t, class_labels=labels).sample
        self.assertLessEqual(_max_abs_diff(y_at, y_hf), 1e-5)

    def test_sd3_mmdit_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.SD3Transformer2DModel(
            sample_size=8,
            patch_size=2,
            in_channels=4,
            num_layers=2,
            attention_head_dim=8,
            num_attention_heads=4,
            joint_attention_dim=16,
            caption_projection_dim=32,
            pooled_projection_dim=16,
            out_channels=4,
            pos_embed_max_size=16,
        ).eval()
        at = ad.from_hf_model(hf)

        x = torch.randn(2, 4, 8, 8)
        ctx = torch.randn(2, 5, 16)
        pooled = torch.randn(2, 16)
        t = torch.tensor([250.0, 750.0])
        with torch.no_grad():
            y_hf = hf(hidden_states=x, encoder_hidden_states=ctx, pooled_projections=pooled, timestep=t).sample
            y_at = at(hidden_states=x, encoder_hidden_states=ctx, pooled_projections=pooled, timestep=t).sample
        self.assertLessEqual(_max_abs_diff(y_at, y_hf), 1e-5)

    def test_flux_mmdit_parity(self) -> None:
        import diffusers
        import atlas_diffusers as ad

        hf = diffusers.FluxTransformer2DModel(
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
        at = ad.from_hf_model(hf)

        x = torch.randn(2, 9, 8)
        ctx = torch.randn(2, 5, 16)
        pooled = torch.randn(2, 16)
        t = torch.tensor([0.25, 0.75])
        g = torch.tensor([3.5, 3.5])
        txt_ids = torch.zeros(5, 3)
        img_ids = torch.stack(
            [
                torch.zeros(9),
                torch.arange(9, dtype=torch.float32) // 3,
                torch.arange(9, dtype=torch.float32) % 3,
            ],
            dim=-1,
        )
        with torch.no_grad():
            y_hf = hf(
                hidden_states=x,
                encoder_hidden_states=ctx,
                pooled_projections=pooled,
                timestep=t,
                guidance=g,
                txt_ids=txt_ids,
                img_ids=img_ids,
            ).sample
            y_at = at(
                hidden_states=x,
                encoder_hidden_states=ctx,
                pooled_projections=pooled,
                timestep=t,
                guidance=g,
                txt_ids=txt_ids,
                img_ids=img_ids,
            ).sample
        self.assertLessEqual(_max_abs_diff(y_at, y_hf), 1e-5)


class TestAtlasSeamAndSafetensorsRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(99)

    def test_toggle_off_bit_exact_and_toggle_on_deterministic(self) -> None:
        import atlas_diffusers as ad

        seam = ad.AtlasSeam(enabled=False)
        events: list[str] = []

        def _scale_residual(tensor: torch.Tensor, **ctx: object) -> torch.Tensor:
            events.append(str(ctx.get("block", ctx.get("scheduler", ctx.get("direction", "hook")))))
            return tensor + 0.05

        def _kv_hook(kv: tuple[torch.Tensor, torch.Tensor], **ctx: object) -> tuple[torch.Tensor, torch.Tensor]:
            events.append(f"kv:{ctx.get('layer_id', '')}")
            k, v = kv
            return k, v + 0.01

        seam.register("post_timestep_embed", _scale_residual)
        seam.register("attn_kv_cache", _kv_hook)
        seam.register("post_block", _scale_residual)
        seam.register("scheduler_step_residual", _scale_residual)
        seam.register("vae_latent", _scale_residual)

        base_unet = ad.AtomicUNet2D(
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
        hooked_unet = ad.AtomicUNet2D(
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
            seam=seam,
        ).eval()
        hooked_unet.load_state_dict(base_unet.state_dict())

        x = torch.randn(1, 4, 8, 8)
        t = torch.tensor([50])
        ctx = torch.randn(1, 4, 32)
        with torch.no_grad():
            y_base = base_unet(x, t, ctx).sample
            y_off = hooked_unet(x, t, ctx).sample
            # Toggle-OFF must be bit-exact 0.0 and fire zero hooks.
            self.assertEqual(_max_abs_diff(y_off, y_base), 0.0)
            self.assertEqual(len(events), 0)

            with seam.activate(True):
                y_on_1 = hooked_unet(x, t, ctx).sample
                events_1 = list(events)
                events.clear()
                y_on_2 = hooked_unet(x, t, ctx).sample
                events_2 = list(events)

            # Toggle-ON must be deterministic and visibly modify output.
            self.assertGreater(_max_abs_diff(y_on_1, y_base), 1e-4)
            self.assertEqual(_max_abs_diff(y_on_1, y_on_2), 0.0)
            self.assertEqual(events_1, events_2)
            self.assertGreater(len(events_1), 0)

            # Returning to Toggle-OFF restores exact 0.0 identity.
            y_off_again = hooked_unet(x, t, ctx).sample
            self.assertEqual(_max_abs_diff(y_off_again, y_base), 0.0)

        # Scheduler seam check
        sched_base = ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
        sched_hook = ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0, seam=seam)
        sched_base.set_timesteps(4)
        sched_hook.set_timesteps(4)
        v = torch.randn_like(x)
        out_base = sched_base.step(v, sched_base.timesteps[0], x).prev_sample
        out_off = sched_hook.step(v, sched_hook.timesteps[0], x).prev_sample
        self.assertEqual(_max_abs_diff(out_off, out_base), 0.0)
        sched_hook.set_timesteps(4)
        with seam.activate(True):
            out_on = sched_hook.step(v, sched_hook.timesteps[0], x).prev_sample
        self.assertAlmostEqual(_max_abs_diff(out_on, out_base), 0.05, places=5)

    def test_safetensors_disk_roundtrip_and_serving_adapters(self) -> None:
        import diffusers
        from safetensors.torch import save_file
        import atlas_diffusers as ad

        hf_unet = diffusers.UNet2DConditionModel(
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

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            cfg = dict(hf_unet.config)
            cfg["_class_name"] = "UNet2DConditionModel"
            (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            save_file(hf_unet.state_dict(), str(tmp_path / "diffusion_pytorch_model.safetensors"))

            loaded = ad.from_pretrained(tmp_path)
            sample = torch.randn(1, 4, 8, 8)
            t = torch.tensor([100])
            ctx = torch.randn(1, 4, 32)
            with torch.no_grad():
                y_hf = hf_unet(sample, t, encoder_hidden_states=ctx).sample
                y_disk = loaded(sample, t, encoder_hidden_states=ctx).sample
            self.assertLessEqual(_max_abs_diff(y_disk, y_hf), 1e-5)

        # Verify lazy serving adapters work with zero external server imports
        sched = ad.DDIMScheduler(num_train_timesteps=1000, clip_sample=False)
        sched.set_timesteps(2)
        vllm_hook = ad.build_vllm_omni_hook(loaded, sched)
        sglang_hook = ad.build_sglang_diffusion_hook(loaded, sched)
        res_v = vllm_hook({"latents": sample, "timestep": sched.timesteps[0], "model_kwargs": {"encoder_hidden_states": ctx}})
        res_s = sglang_hook({"latents": sample, "timestep": sched.timesteps[0], "model_kwargs": {"encoder_hidden_states": ctx}})
        self.assertEqual(res_v["prev_sample"].shape, sample.shape)
        self.assertEqual(res_s["latents"].shape, sample.shape)
        self.assertFalse(res_v["seam_enabled"])

        vae = ad.AtomicAutoencoderKL(block_out_channels=(16, 32), layers_per_block=1, latent_channels=4, norm_num_groups=8).eval()
        oai = ad.build_openai_image_endpoint_adapter(loaded, vae, sched)
        res_o = oai({"latents": sample, "timesteps": sched.timesteps, "model_kwargs": {"encoder_hidden_states": ctx}})
        self.assertEqual(res_o["object"], "image.tensor")
        self.assertEqual(res_o["shape"], [1, 3, 16, 16])

    def test_legacy_hf_vae_attention_key_remap_roundtrip(self) -> None:
        from safetensors.torch import save_file
        import atlas_diffusers as ad

        vae = ad.AtomicAutoencoderKL(
            block_out_channels=(16, 32),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=8,
            sample_size=16,
        ).eval()
        legacy_sd = {}
        remapped_count = 0
        for k, v in vae.state_dict().items():
            lk = (
                k.replace(".to_q.", ".query.")
                .replace(".to_k.", ".key.")
                .replace(".to_v.", ".value.")
                .replace(".to_out.0.", ".proj_attn.")
            )
            if lk != k:
                remapped_count += 1
            legacy_sd[lk] = v
        self.assertGreater(remapped_count, 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            cfg = dict(vae.config)
            cfg["_class_name"] = "AutoencoderKL"
            (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            save_file(legacy_sd, str(tmp_path / "diffusion_pytorch_model.safetensors"))

            loaded = ad.from_pretrained(tmp_path)
            x = torch.randn(1, 3, 16, 16)
            with torch.no_grad():
                z_orig = vae.encode(x).latent_dist.mode()
                z_load = loaded.encode(x).latent_dist.mode()
                y_orig = vae.decode(z_orig).sample
                y_load = loaded.decode(z_load).sample
            self.assertEqual(_max_abs_diff(z_load, z_orig), 0.0)
            self.assertEqual(_max_abs_diff(y_load, y_orig), 0.0)


if __name__ == "__main__":
    unittest.main()
