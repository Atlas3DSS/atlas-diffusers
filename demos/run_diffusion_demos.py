"""Live real pretrained VAE and 5-step multi-family denoising demo suite.

Runs three reproducible, read-only local-cache verifications comparing upstream
Hugging Face ``diffusers`` against ``atlas-diffusers`` in CPU float32:

1. Demo 1: Real pretrained SD1.5 VAE (``stabilityai/sd-vae-ft-mse``) encode ->
   latent -> decode on a deterministic 256x256 geometric test pattern + live
   ``AtlasSeam`` ``vae_latent`` Toggle-OFF/ON round-trip.
2. Demo 2: Real pretrained SDXL VAE (``stabilityai/sdxl-vae``) encode ->
   latent -> decode on the same deterministic 256x256 geometric test pattern +
   live ``AtlasSeam`` ``vae_latent`` Toggle-OFF/ON round-trip.
3. Demo 3: Full 5-step denoising loop matrix across all 5 denoiser families
   (SD1.5 UNet, SDXL UNet, DiT, SD3 MMDiT, Flux MMDiT) and all 4 schedulers
   (DDIM, EulerDiscrete, DPMSolverMultistep, FlowMatchEulerDiscrete) plus one
   shared ``AtlasSeam`` attached across every loop.

Local Hugging Face checkpoints are resolved dynamically via ``HF_HUB_CACHE``,
``HF_HOME``, or ``~/.cache/huggingface/hub`` in strictly read-only safetensors
mode. No absolute user home paths are written into the output JSON receipt.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import diffusers
import atlas_diffusers as ad

DEFAULT_OUTPUT_PATH = REPO_ROOT / "evidence" / "live_diffusion_demos.json"

REAL_VAE_SPECS: tuple[dict[str, str], ...] = (
    {
        "demo_id": "demo_1_real_sd15_vae",
        "label": "SD1.5 VAE (stabilityai/sd-vae-ft-mse)",
        "repo_id": "stabilityai/sd-vae-ft-mse",
        "revision": "31f26fdeee1355a5c34592e401dd41e45d25a493",
        "weights_file": "diffusion_pytorch_model.safetensors",
    },
    {
        "demo_id": "demo_2_real_sdxl_vae",
        "label": "SDXL VAE (stabilityai/sdxl-vae)",
        "repo_id": "stabilityai/sdxl-vae",
        "revision": "6f5909a7e596173e25d4e97b07fd19cdf9611c76",
        "weights_file": "diffusion_pytorch_model.safetensors",
    },
)


def resolve_hf_hub_cache() -> pathlib.Path:
    """Resolve the local Hugging Face hub cache directory dynamically."""
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return pathlib.Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return pathlib.Path(os.path.expanduser("~/.cache/huggingface/hub"))


def resolve_snapshot_dir(repo_id: str, revision: str) -> pathlib.Path:
    """Locate a read-only local HF hub snapshot directory without downloading."""
    hub_cache = resolve_hf_hub_cache()
    repo_dir = hub_cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if not repo_dir.is_dir():
        raise FileNotFoundError(
            f"Local HF cache snapshot not found for {repo_id}@{revision}. "
            "Set HF_HUB_CACHE or populate the local Hugging Face cache first."
        )
    return repo_dir


def collect_hardware_info() -> dict[str, Any]:
    """Read exact CPU model, logical core count, OS, and host RAM."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo_path = pathlib.Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
                    break

    ram_kib = 0
    meminfo_path = pathlib.Path("/proc/meminfo")
    if meminfo_path.is_file():
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_kib = int(parts[1])
                    break

    return {
        "cpu_model": cpu_model,
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count() or 1,
        "os": f"{platform.system()} {platform.release()}",
        "host_ram_gib": round(ram_kib / (1024.0 * 1024.0), 2) if ram_kib else None,
        "host_ram_kib": ram_kib or None,
    }


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def make_deterministic_test_pattern(size: int = 256) -> tuple[Image.Image, torch.Tensor, str]:
    """Generate a deterministic RGB geometric test pattern via PIL (no external dataset)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    r = np.clip((0.15 + 0.70 * xx) * 255.0, 0, 255)
    g = np.clip((0.15 + 0.70 * yy) * 255.0, 0, 255)
    b = np.clip((0.50 + 0.35 * np.sin(2.0 * math.pi * (xx + yy))) * 255.0, 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    draw = ImageDraw.Draw(img)
    # Deterministic checkerboard strip along top edge
    tile = 16
    for col in range(0, size, tile):
        for row in range(0, 32, tile):
            fill = (240, 240, 240) if ((col // tile + row // tile) % 2 == 0) else (24, 24, 32)
            draw.rectangle([col, row, col + tile - 1, row + tile - 1], fill=fill)
    # Concentric circles + high-contrast geometric shapes
    draw.ellipse([48, 56, 208, 216], outline=(255, 220, 40), width=5)
    draw.ellipse([80, 88, 176, 184], fill=(40, 90, 210), outline=(255, 255, 255), width=3)
    draw.polygon([(128, 72), (176, 168), (80, 168)], fill=(225, 65, 55), outline=(20, 20, 20))
    draw.rectangle([20, 224, 236, 244], fill=(30, 180, 110), outline=(255, 255, 255), width=2)

    img_arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    pattern_sha256 = hashlib.sha256(img.tobytes()).hexdigest()
    return img, tensor.contiguous(), pattern_sha256


def _tensor_to_u8(tensor: torch.Tensor) -> np.ndarray:
    x = ((tensor.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round().clamp(0.0, 255.0)
    return x.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)


def _psnr_db(a_01: np.ndarray, b_01: np.ndarray) -> tuple[float, float | str]:
    mse = float(np.mean((a_01.astype(np.float64) - b_01.astype(np.float64)) ** 2))
    if mse == 0.0:
        return 0.0, "inf"
    return mse, round(10.0 * math.log10(1.0 / mse), 4)


def run_real_vae_demo(spec: dict[str, str], input_tensor: torch.Tensor, pattern_sha256: str) -> dict[str, Any]:
    """Run encode -> latent -> decode parity + AtlasSeam hook proof on a real pretrained VAE."""
    snap_dir = resolve_snapshot_dir(spec["repo_id"], spec["revision"])
    weights_path = snap_dir / spec["weights_file"]
    if not weights_path.is_file():
        raise FileNotFoundError(f"Expected safetensors checkpoint missing: {spec['weights_file']}")

    t0 = time.perf_counter()
    hf_vae = diffusers.AutoencoderKL.from_pretrained(
        str(snap_dir),
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    hf_load_ms = (time.perf_counter() - t0) * 1000.0

    seam = ad.AtlasSeam(enabled=False)
    hook_calls: list[str] = []

    def _vae_latent_hook(z: torch.Tensor, **ctx: Any) -> torch.Tensor:
        hook_calls.append(str(ctx.get("direction", "vae_latent")))
        return z * 0.95 + 0.05

    seam.register("vae_latent", _vae_latent_hook)

    t1 = time.perf_counter()
    atlas_vae = ad.from_pretrained(snap_dir, device="cpu", seam=seam).eval()
    atlas_load_ms = (time.perf_counter() - t1) * 1000.0

    with torch.no_grad():
        t_hf = time.perf_counter()
        z_hf = hf_vae.encode(input_tensor).latent_dist.mode()
        dec_hf = hf_vae.decode(z_hf).sample
        hf_forward_ms = (time.perf_counter() - t_hf) * 1000.0

        # Toggle-OFF forward (default)
        t_at = time.perf_counter()
        z_at_off = atlas_vae.encode(input_tensor).latent_dist.mode()
        dec_at_off = atlas_vae.decode(z_at_off).sample
        atlas_forward_ms = (time.perf_counter() - t_at) * 1000.0
        toggle_off_hooks_fired = len(hook_calls)

        # Toggle-ON deterministic hook round-trip
        with seam.activate(True):
            z_at_on_1 = atlas_vae.encode(input_tensor).latent_dist.mode()
            dec_at_on_1 = atlas_vae.decode(z_at_on_1).sample
            on_events_1 = list(hook_calls)
            hook_calls.clear()

            z_at_on_2 = atlas_vae.encode(input_tensor).latent_dist.mode()
            dec_at_on_2 = atlas_vae.decode(z_at_on_2).sample
            on_events_2 = list(hook_calls)
            hook_calls.clear()

        # Restored Toggle-OFF identity
        z_at_restored = atlas_vae.encode(input_tensor).latent_dist.mode()
        dec_at_restored = atlas_vae.decode(z_at_restored).sample
        restored_hooks_fired = len(hook_calls)

    encode_diff = _max_abs_diff(z_at_off, z_hf)
    decode_diff = _max_abs_diff(dec_at_off, dec_hf)

    inp_01 = ((input_tensor.clamp(-1.0, 1.0) + 1.0) * 0.5).squeeze(0).permute(1, 2, 0).numpy()
    hf_01 = ((dec_hf.clamp(-1.0, 1.0) + 1.0) * 0.5).squeeze(0).permute(1, 2, 0).numpy()
    at_01 = ((dec_at_off.clamp(-1.0, 1.0) + 1.0) * 0.5).squeeze(0).permute(1, 2, 0).numpy()

    hf_vs_at_mse, pixel_psnr_vs_hf = _psnr_db(hf_01, at_01)
    _, recon_psnr_hf = _psnr_db(inp_01, hf_01)
    _, recon_psnr_at = _psnr_db(inp_01, at_01)

    u8_hf = _tensor_to_u8(dec_hf)
    u8_at = _tensor_to_u8(dec_at_off)
    pixel_max_u8_diff = int(np.max(np.abs(u8_hf.astype(np.int16) - u8_at.astype(np.int16))))

    params = sum(p.numel() for p in atlas_vae.parameters())
    state_dict_keys = len(atlas_vae.state_dict())

    return {
        "demo_id": spec["demo_id"],
        "label": spec["label"],
        "init_mode": "real_pretrained_safetensors",
        "checkpoint": {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "weights_file": spec["weights_file"],
            "weights_bytes": weights_path.stat().st_size,
            "weights_sha256": _sha256_file(weights_path),
            "loader": "safetensors_only_zero_pickle",
        },
        "input_spec": {
            "type": "deterministic_synthetic_256x256_geometric_test_pattern",
            "shape": list(input_tensor.shape),
            "dtype": "float32",
            "rgb_u8_sha256": pattern_sha256,
        },
        "model_stats": {
            "hf_class": "AutoencoderKL",
            "atlas_class": "AtomicAutoencoderKL",
            "params": params,
            "state_dict_keys": state_dict_keys,
            "latent_shape": list(z_at_off.shape),
        },
        "parity": {
            "encode_max_abs_diff": encode_diff,
            "decode_max_abs_diff": decode_diff,
            "hf_vs_atlas_pixel_mse": hf_vs_at_mse,
            "pixel_psnr_db_vs_hf": pixel_psnr_vs_hf,
            "pixel_max_abs_diff_u8": pixel_max_u8_diff,
            "input_reconstruction_psnr_db_hf": recon_psnr_hf,
            "input_reconstruction_psnr_db_atlas": recon_psnr_at,
            "pass_1e5": bool(encode_diff <= 1e-5 and decode_diff <= 1e-5),
        },
        "latency_ms": {
            "hf_load_ms": round(hf_load_ms, 2),
            "atlas_load_ms": round(atlas_load_ms, 2),
            "hf_encode_decode_ms": round(hf_forward_ms, 2),
            "atlas_encode_decode_ms": round(atlas_forward_ms, 2),
        },
        "atlas_seam_vae_latent": {
            "hook_point": "vae_latent",
            "toggle_off_encode_max_abs_diff": encode_diff,
            "toggle_off_decode_max_abs_diff": decode_diff,
            "toggle_off_hooks_fired": toggle_off_hooks_fired,
            "toggle_on_latent_effect_max_abs_diff": _max_abs_diff(z_at_on_1, z_at_off),
            "toggle_on_decode_effect_max_abs_diff": _max_abs_diff(dec_at_on_1, dec_at_off),
            "toggle_on_repeat_max_abs_diff": max(
                _max_abs_diff(z_at_on_1, z_at_on_2),
                _max_abs_diff(dec_at_on_1, dec_at_on_2),
            ),
            "toggle_on_hooks_fired": len(on_events_1),
            "toggle_on_events": on_events_1,
            "toggle_on_events_deterministic": on_events_1 == on_events_2,
            "toggle_off_restored_max_abs_diff": max(
                _max_abs_diff(z_at_restored, z_at_off),
                _max_abs_diff(dec_at_restored, dec_at_off),
            ),
            "toggle_off_restored_hooks_fired": restored_hooks_fired,
        },
    }


def _run_5step_trajectory(
    model: Any,
    scheduler: Any,
    x_init: torch.Tensor,
    num_steps: int,
    step_fn: Any,
    *,
    is_atlas: bool,
) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    if is_atlas:
        timesteps, _ = ad.retrieve_timesteps(scheduler, num_inference_steps=num_steps)
    else:
        scheduler.set_timesteps(num_steps)
        timesteps = scheduler.timesteps

    x = x_init.clone()
    traj: list[torch.Tensor] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in timesteps:
            x = step_fn(model, scheduler, x, t)
            traj.append(x.clone())
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return x, traj, wall_ms


def run_denoising_loop_matrix() -> dict[str, Any]:
    """Run full 5-step denoising loops across all 5 denoiser families + 4 schedulers + 1 shared AtlasSeam."""
    shared_seam = ad.AtlasSeam(enabled=False)
    fired_events: list[str] = []

    def _post_block_hook(tensor: torch.Tensor, **ctx: Any) -> torch.Tensor:
        fired_events.append(f"post_block:{ctx.get('block', 'blk')}")
        return tensor + 0.01

    def _step_residual_hook(tensor: torch.Tensor, **ctx: Any) -> torch.Tensor:
        fired_events.append(f"scheduler_step_residual:{ctx.get('scheduler', 'sched')}")
        return tensor + 0.02

    shared_seam.register("post_block", _post_block_hook)
    shared_seam.register("scheduler_step_residual", _step_residual_hook)

    results: dict[str, Any] = {}
    num_steps = 5

    # 1. SD1.5 UNet + DDIMScheduler
    torch.manual_seed(2026)
    hf_sd15 = diffusers.UNet2DConditionModel(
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
    hf_ddim = diffusers.DDIMScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        clip_sample=False,
    )
    sd15_ctx = torch.randn(1, 6, 32)
    sd15_x0 = torch.randn(1, 4, 8, 8)

    def _sd15_step(m: Any, s: Any, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pred = m(x, t.expand(x.shape[0]), encoder_hidden_states=sd15_ctx).sample
        return s.step(pred, t, x, eta=0.0).prev_sample

    # 2. SDXL UNet + EulerDiscreteScheduler
    torch.manual_seed(2027)
    hf_sdxl = diffusers.UNet2DConditionModel(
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
    hf_euler = diffusers.EulerDiscreteScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        timestep_spacing="leading",
        steps_offset=1,
    )
    sdxl_ctx = torch.randn(1, 6, 32)
    sdxl_added = {
        "text_embeds": torch.randn(1, 16),
        "time_ids": torch.tensor([[512.0, 512.0]]),
    }
    sdxl_x0 = torch.randn(1, 4, 8, 8)

    def _sdxl_step(m: Any, s: Any, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x_in = s.scale_model_input(x, t)
        pred = m(x_in, t.expand(x.shape[0]), encoder_hidden_states=sdxl_ctx, added_cond_kwargs=sdxl_added).sample
        return s.step(pred, t, x).prev_sample

    # 3. DiT + DPMSolverMultistepScheduler
    torch.manual_seed(2028)
    hf_dit = diffusers.DiTTransformer2DModel(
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
    hf_dpm = diffusers.DPMSolverMultistepScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        solver_order=2,
        algorithm_type="dpmsolver++",
        solver_type="midpoint",
    )
    dit_labels = torch.tensor([3])
    dit_x0 = torch.randn(1, 4, 8, 8)

    def _dit_step(m: Any, s: Any, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = m(x, timestep=t.expand(x.shape[0]), class_labels=dit_labels).sample
        eps = out[:, : x.shape[1]]
        return s.step(eps, t, x).prev_sample

    # 4. SD3 MMDiT + FlowMatchEulerDiscreteScheduler
    torch.manual_seed(2029)
    hf_sd3 = diffusers.SD3Transformer2DModel(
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
    hf_fm_sd3 = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    sd3_ctx = torch.randn(1, 5, 16)
    sd3_pooled = torch.randn(1, 16)
    sd3_x0 = torch.randn(1, 4, 8, 8)

    def _sd3_step(m: Any, s: Any, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pred = m(
            hidden_states=x,
            encoder_hidden_states=sd3_ctx,
            pooled_projections=sd3_pooled,
            timestep=t.expand(x.shape[0]),
        ).sample
        return s.step(pred, t, x).prev_sample

    # 5. Flux MMDiT + FlowMatchEulerDiscreteScheduler
    torch.manual_seed(2030)
    hf_flux = diffusers.FluxTransformer2DModel(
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
    hf_fm_flux = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    flux_ctx = torch.randn(1, 5, 16)
    flux_pooled = torch.randn(1, 16)
    flux_guidance = torch.tensor([3.5])
    flux_txt_ids = torch.zeros(5, 3)
    flux_img_ids = torch.stack(
        [
            torch.zeros(9),
            torch.arange(9, dtype=torch.float32) // 3,
            torch.arange(9, dtype=torch.float32) % 3,
        ],
        dim=-1,
    )
    flux_x0 = torch.randn(1, 9, 8)

    def _flux_step(m: Any, s: Any, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pred = m(
            hidden_states=x,
            encoder_hidden_states=flux_ctx,
            pooled_projections=flux_pooled,
            timestep=(t / 1000.0).expand(x.shape[0]),
            guidance=flux_guidance,
            txt_ids=flux_txt_ids,
            img_ids=flux_img_ids,
        ).sample
        return s.step(pred, t, x).prev_sample

    cases = [
        ("sd15_unet_ddim", "SD1.5 UNet + DDIMScheduler", hf_sd15, hf_ddim, sd15_x0, _sd15_step),
        ("sdxl_unet_euler", "SDXL UNet + EulerDiscreteScheduler", hf_sdxl, hf_euler, sdxl_x0, _sdxl_step),
        ("dit_dpm_solver", "DiT + DPMSolverMultistepScheduler", hf_dit, hf_dpm, dit_x0, _dit_step),
        ("sd3_mmdit_flow_match", "SD3 MMDiT + FlowMatchEulerDiscreteScheduler", hf_sd3, hf_fm_sd3, sd3_x0, _sd3_step),
        ("flux_mmdit_flow_match", "Flux MMDiT + FlowMatchEulerDiscreteScheduler", hf_flux, hf_fm_flux, flux_x0, _flux_step),
    ]

    for key, label, hf_model, hf_sched, x_init, step_fn in cases:
        at_base_model = ad.from_hf_model(hf_model)
        at_base_sched = ad.from_hf_model(hf_sched)
        at_hook_model = ad.from_hf_model(hf_model, seam=shared_seam)
        at_hook_sched = ad.from_hf_model(hf_sched, seam=shared_seam)

        # Warmup 1 pass each for stable wall-clock timing
        _run_5step_trajectory(hf_model, hf_sched, x_init, num_steps, step_fn, is_atlas=False)
        _run_5step_trajectory(at_hook_model, at_hook_sched, x_init, num_steps, step_fn, is_atlas=True)

        # Timed 5-step trajectories (median of 3 runs)
        hf_times: list[float] = []
        at_times: list[float] = []
        for _ in range(3):
            x_hf, traj_hf, dt_hf = _run_5step_trajectory(hf_model, hf_sched, x_init, num_steps, step_fn, is_atlas=False)
            hf_times.append(dt_hf)
            fired_events.clear()
            x_at_off, traj_at, dt_at = _run_5step_trajectory(at_hook_model, at_hook_sched, x_init, num_steps, step_fn, is_atlas=True)
            at_times.append(dt_at)

        toggle_off_hooks_fired = len(fired_events)
        x_at_unhooked, _, _ = _run_5step_trajectory(at_base_model, at_base_sched, x_init, num_steps, step_fn, is_atlas=True)
        toggle_off_bit_exact_diff = _max_abs_diff(x_at_off, x_at_unhooked)

        # Toggle-ON deterministic check across both denoiser and scheduler hooks
        fired_events.clear()
        with shared_seam.activate(True):
            x_at_on_1, _, _ = _run_5step_trajectory(at_hook_model, at_hook_sched, x_init, num_steps, step_fn, is_atlas=True)
            events_1 = list(fired_events)
            fired_events.clear()
            x_at_on_2, _, _ = _run_5step_trajectory(at_hook_model, at_hook_sched, x_init, num_steps, step_fn, is_atlas=True)
            events_2 = list(fired_events)
            fired_events.clear()

        # Restored Toggle-OFF identity
        x_at_restored, _, _ = _run_5step_trajectory(at_hook_model, at_hook_sched, x_init, num_steps, step_fn, is_atlas=True)
        restored_hooks_fired = len(fired_events)

        step_diffs = [_max_abs_diff(a, b) for a, b in zip(traj_at, traj_hf)]
        final_diff = _max_abs_diff(x_at_off, x_hf)

        results[key] = {
            "label": label,
            "init_mode": "seeded_random_fp32_tiny_config",
            "hf_model_class": type(hf_model).__name__,
            "atlas_model_class": type(at_hook_model).__name__,
            "scheduler_class": type(at_hook_sched).__name__,
            "num_steps": num_steps,
            "latent_shape": list(x_init.shape),
            "final_x0_max_abs_diff": final_diff,
            "per_step_max_abs_diffs": step_diffs,
            "pass_1e4": bool(final_diff <= 1e-4),
            "hf_wall_ms_median": round(statistics.median(hf_times), 3),
            "atlas_wall_ms_median": round(statistics.median(at_times), 3),
            "unified_atlas_seam": {
                "toggle_off_vs_unhooked_max_abs_diff": toggle_off_bit_exact_diff,
                "toggle_off_hooks_fired": toggle_off_hooks_fired,
                "toggle_on_effect_max_abs_diff": _max_abs_diff(x_at_on_1, x_at_off),
                "toggle_on_repeat_max_abs_diff": _max_abs_diff(x_at_on_1, x_at_on_2),
                "toggle_on_hooks_fired": len(events_1),
                "toggle_on_events_deterministic": events_1 == events_2,
                "toggle_off_restored_max_abs_diff": _max_abs_diff(x_at_restored, x_at_off),
                "toggle_off_restored_hooks_fired": restored_hooks_fired,
            },
        }

    return {
        "demo_id": "demo_3_multistep_denoising_matrix",
        "description": "5-step chained denoising loop parity across all 5 denoiser families, all 4 schedulers, and 1 shared AtlasSeam instance",
        "num_steps": num_steps,
        "shared_seam_hook_points": ["post_block", "scheduler_step_residual"],
        "all_pass_1e4": all(v["pass_1e4"] for v in results.values()),
        "all_toggle_off_bit_exact": all(
            v["unified_atlas_seam"]["toggle_off_vs_unhooked_max_abs_diff"] == 0.0
            and v["unified_atlas_seam"]["toggle_off_restored_max_abs_diff"] == 0.0
            and v["unified_atlas_seam"]["toggle_off_hooks_fired"] == 0
            for v in results.values()
        ),
        "loops": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run atlas-diffusers real pretrained VAE and 5-step denoising demos.")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write JSON demo receipt.",
    )
    args = parser.parse_args()

    _, input_tensor, pattern_sha256 = make_deterministic_test_pattern(256)

    demo_1 = run_real_vae_demo(REAL_VAE_SPECS[0], input_tensor, pattern_sha256)
    demo_2 = run_real_vae_demo(REAL_VAE_SPECS[1], input_tensor, pattern_sha256)
    demo_3 = run_denoising_loop_matrix()

    payload = {
        "schema": "atlas_diffusers_live_demos/v1",
        "certifies_zero_unknowns": False,
        "measured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers_oracle": diffusers.__version__,
            "device": "cpu",
            "dtype": "float32",
        },
        "hardware": collect_hardware_info(),
        "summary": {
            "demo_1_real_sd15_vae_pass": demo_1["parity"]["pass_1e5"],
            "demo_2_real_sdxl_vae_pass": demo_2["parity"]["pass_1e5"],
            "demo_3_all_5_loops_pass_1e4": demo_3["all_pass_1e4"],
            "demo_3_all_toggle_off_bit_exact": demo_3["all_toggle_off_bit_exact"],
            "all_demos_pass": bool(
                demo_1["parity"]["pass_1e5"]
                and demo_2["parity"]["pass_1e5"]
                and demo_3["all_pass_1e4"]
                and demo_3["all_toggle_off_bit_exact"]
            ),
        },
        "demos": {
            "demo_1_real_sd15_vae": demo_1,
            "demo_2_real_sdxl_vae": demo_2,
            "demo_3_multistep_denoising_matrix": demo_3,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print(f"Wrote {args.output.name}: all_demos_pass={payload['summary']['all_demos_pass']}")
    for k in ("demo_1_real_sd15_vae", "demo_2_real_sdxl_vae"):
        d = payload["demos"][k]
        p = d["parity"]
        s = d["atlas_seam_vae_latent"]
        print(
            f"  {d['label']}: enc_diff={p['encode_max_abs_diff']:.2e} "
            f"dec_diff={p['decode_max_abs_diff']:.2e} psnr_vs_hf={p['pixel_psnr_db_vs_hf']} "
            f"recon_psnr={p['input_reconstruction_psnr_db_atlas']}dB "
            f"seam_off={s['toggle_off_decode_max_abs_diff']:.1f} seam_on={s['toggle_on_decode_effect_max_abs_diff']:.2e}"
        )
    for k, loop in payload["demos"]["demo_3_multistep_denoising_matrix"]["loops"].items():
        u = loop["unified_atlas_seam"]
        print(
            f"  {loop['label']}: x0_diff={loop['final_x0_max_abs_diff']:.2e} "
            f"hf={loop['hf_wall_ms_median']}ms atlas={loop['atlas_wall_ms_median']}ms "
            f"seam_off={u['toggle_off_vs_unhooked_max_abs_diff']:.1f} seam_on={u['toggle_on_effect_max_abs_diff']:.2e}"
        )
    return 0 if payload["summary"]["all_demos_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
