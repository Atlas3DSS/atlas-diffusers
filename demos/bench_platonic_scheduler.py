"""Live benchmark for AtlasPlatonicScheduler + zero-HF E2E multimodal bridge.

Compares three 20-step denoising policies across both FlowMatchEuler (Flux/SD3
style) and DDIM (SD1.5 style) in the real 4-channel latent space of pretrained
``stabilityai/sd-vae-ft-mse`` (decoded to 256x256 RGB):

1. Full 20-step Oracle (``AtlasPlatonicScheduler(enabled=False)``, 20 NFEs)
2. ``AtlasPlatonicScheduler(enabled=True)`` (adaptive 4-state curvature skips)
3. Naive Uniform Skip at the EXACT SAME neural NFE count and extrapolation order

Also runs a live zero-HF end-to-end multimodal check piping real pretrained
``BAAI/bge-small-en-v1.5`` via ``atlas-transformers`` into ``atlas-diffusers``
(``AtlasPlatonicScheduler`` + ``AtomicUNet2D`` + real ``stabilityai/sd-vae-ft-mse``)
while verifying ``'transformers' not in sys.modules`` and
``'diffusers' not in sys.modules``.

Checkpoints are resolved read-only from ``HF_HUB_CACHE`` / ``HF_HOME`` /
``~/.cache/huggingface/hub`` via ``.safetensors`` only. Zero user home paths
are written into ``evidence/platonic_scheduler_benchmark.json``.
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
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import atlas_diffusers as ad

DEFAULT_OUTPUT_PATH = REPO_ROOT / "evidence" / "platonic_scheduler_benchmark.json"

SD15_VAE_REPO = "stabilityai/sd-vae-ft-mse"
SD15_VAE_REV = "31f26fdeee1355a5c34592e401dd41e45d25a493"
BGE_REPO = "BAAI/bge-small-en-v1.5"
BGE_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def _resolve_hub_cache() -> pathlib.Path:
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return pathlib.Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return pathlib.Path(os.path.expanduser("~/.cache/huggingface/hub"))


def _resolve_snapshot(repo_id: str, revision: str) -> pathlib.Path:
    snap = _resolve_hub_cache() / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if not snap.is_dir():
        raise FileNotFoundError(f"Missing local HF cache snapshot for {repo_id}@{revision}")
    return snap


def _make_pattern_tensor(size: int = 256) -> tuple[torch.Tensor, str]:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    arr = np.stack(
        [
            np.clip((0.15 + 0.70 * xx) * 255.0, 0, 255),
            np.clip((0.15 + 0.70 * yy) * 255.0, 0, 255),
            np.clip((0.50 + 0.35 * np.sin(2.0 * math.pi * (xx + yy))) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([48, 56, 208, 216], outline=(255, 220, 40), width=5)
    draw.ellipse([80, 88, 176, 184], fill=(40, 90, 210), outline=(255, 255, 255), width=3)
    draw.polygon([(128, 72), (176, 168), (80, 168)], fill=(225, 65, 55), outline=(20, 20, 20))
    arr_f = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr_f).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    return tensor.contiguous(), hashlib.sha256(img.tobytes()).hexdigest()


def _psnr_vs_oracle(img_a: torch.Tensor, img_b: torch.Tensor) -> float:
    a01 = ((img_a.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5)
    b01 = ((img_b.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5)
    mse = float(torch.mean((a01 - b01) ** 2).item())
    if mse <= 0.0:
        return float("inf")
    return round(10.0 * math.log10(1.0 / mse), 4)


def _select_uniform_skip_indices(total_steps: int, target_skips: int, warmup_steps: int = 2) -> set[int]:
    eligible = list(range(warmup_steps, total_steps - 1))
    if target_skips <= 0:
        return set()
    if target_skips >= len(eligible):
        return set(eligible)
    chosen = {
        eligible[int(round(k * (len(eligible) - 1) / max(target_skips - 1, 1)))]
        if target_skips > 1
        else eligible[len(eligible) // 2]
        for k in range(target_skips)
    }
    cursor = 0
    while len(chosen) < target_skips and cursor < len(eligible):
        chosen.add(eligible[cursor])
        cursor += 1
    return chosen


def _run_uniform_skip_equal_nfe(
    scheduler: Any,
    denoiser_fn: Any,
    latents: torch.Tensor,
    num_steps: int,
    target_skips: int,
    extrapolation_order: int = 2,
    warmup_steps: int = 2,
) -> tuple[torch.Tensor, int, float, list[int]]:
    timesteps, total = ad.retrieve_timesteps(scheduler, num_inference_steps=num_steps)
    skip_indices = _select_uniform_skip_indices(total, target_skips, warmup_steps=warmup_steps)

    x = latents.clone()
    nfe = 0
    v_prev: torch.Tensor | None = None
    v_prev2: torch.Tensor | None = None
    t_prev = 0.0
    t_prev2: float | None = None

    t0 = time.perf_counter()
    with torch.no_grad():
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
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return x, nfe, wall_ms, sorted(skip_indices)


def _build_neural_guided_denoiser(
    unet: torch.nn.Module,
    cond: torch.Tensor,
    z_coarse: torch.Tensor,
    z_clean: torch.Tensor,
    mode: str,
    alphas_cumprod: torch.Tensor | None = None,
) -> Any:
    """Real AtomicUNet2D neural pass coupled to a smooth+phase-transition latent ODE field."""
    rot_detail = torch.roll(z_clean - z_coarse, shifts=1, dims=1)

    def _fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Real neural UNet evaluation (measures authentic NFE compute cost)
        neural_delta = unet(x, t.expand(x.shape[0]), encoder_hidden_states=cond).sample
        s = float(t.item()) / 1000.0
        # Coarse-to-fine phase transition around mid-trajectory (s ~ 0.50)
        transition = 1.0 / (1.0 + math.exp(24.0 * (s - 0.50)))
        bump = math.exp(-((s - 0.50) / 0.08) ** 2)
        target_s = (1.0 - transition) * z_coarse + transition * z_clean + 0.70 * bump * rot_detail
        # State-dependent commitment: low-noise steps preserve mid-trajectory
        # structural commitment rather than overwriting x_t with a constant.
        effective_x0 = target_s + 0.45 * (1.0 - s) * (x - target_s)
        if mode == "flow":
            denom = max(s, 0.06)
            return (x - effective_x0) / denom + 0.03 * neural_delta
        # Exact DDIM epsilon prediction: eps = (x_t - sqrt(alpha_bar_t) * x_0) / sqrt(1 - alpha_bar_t)
        assert alphas_cumprod is not None
        t_idx = int(round(float(t.item())))
        alpha_bar = alphas_cumprod[t_idx]
        sqrt_alpha = alpha_bar.sqrt()
        sqrt_one_minus = (1.0 - alpha_bar).clamp(min=1e-4).sqrt()
        return (x - sqrt_alpha * effective_x0) / sqrt_one_minus + 0.03 * neural_delta

    return _fn


def _benchmark_scheduler_family(
    *,
    name: str,
    mode: str,
    make_scheduler: Any,
    platonic_cfg: ad.PlatonicSchedulerConfig,
    unet: torch.nn.Module,
    cond: torch.Tensor,
    vae: torch.nn.Module,
    z_init: torch.Tensor,
    z_coarse: torch.Tensor,
    z_clean: torch.Tensor,
    num_steps: int = 20,
) -> dict[str, Any]:
    ref_sched = make_scheduler()
    alphas_bar = getattr(ref_sched, "alphas_cumprod", None)
    denoiser = _build_neural_guided_denoiser(unet, cond, z_coarse, z_clean, mode, alphas_cumprod=alphas_bar)
    scaling = float(vae.config.get("scaling_factor", 0.18215))

    # Warmup 1 step so CPU allocator/threadpool are steady
    with torch.no_grad():
        _ = denoiser(z_init, torch.tensor(500.0))

    with torch.no_grad():
        # 1. Full 20-step Oracle (Toggle-OFF == 0.0)
        oracle_sched = ad.AtlasPlatonicScheduler(make_scheduler(), ad.PlatonicSchedulerConfig(enabled=False))
        res_oracle = oracle_sched.run_trajectory(denoiser, z_init.clone(), num_inference_steps=num_steps)

        # Verify bit-exact Toggle-OFF against raw base scheduler
        raw_base = make_scheduler()
        ts_raw, _ = ad.retrieve_timesteps(raw_base, num_inference_steps=num_steps)
        x_raw = z_init.clone()
        for t in ts_raw:
            x_raw = raw_base.step(denoiser(x_raw, t), t, x_raw).prev_sample
        toggle_off_diff = float((res_oracle.latents - x_raw).abs().max().item())

        # 2. AtlasPlatonicScheduler (enabled=True)
        plat_sched = ad.AtlasPlatonicScheduler(make_scheduler(), platonic_cfg)
        res_plat = plat_sched.run_trajectory(denoiser, z_init.clone(), num_inference_steps=num_steps)

        # 3. Naive Uniform Skip at the EXACT SAME NFE count
        x_unif, nfe_unif, unif_wall_ms, unif_skips = _run_uniform_skip_equal_nfe(
            make_scheduler(),
            denoiser,
            z_init.clone(),
            num_steps=num_steps,
            target_skips=res_plat.skips,
            extrapolation_order=platonic_cfg.extrapolation_order,
            warmup_steps=platonic_cfg.warmup_steps,
        )

        # Decode all three through real pretrained stabilityai/sd-vae-ft-mse
        img_oracle = vae.decode(res_oracle.latents / scaling).sample
        img_plat = vae.decode(res_plat.latents / scaling).sample
        img_unif = vae.decode(x_unif / scaling).sample

    l2_plat = float(torch.linalg.vector_norm((res_plat.latents - res_oracle.latents).float()).item())
    l2_unif = float(torch.linalg.vector_norm((x_unif - res_oracle.latents).float()).item())
    psnr_plat = _psnr_vs_oracle(img_plat, img_oracle)
    psnr_unif = _psnr_vs_oracle(img_unif, img_oracle)

    beats_l2 = l2_plat < l2_unif
    beats_psnr = psnr_plat > psnr_unif
    same_nfe = nfe_unif == res_plat.nfe_used
    k2_family_pass = bool(same_nfe and res_plat.skips > 0 and beats_l2 and beats_psnr)

    return {
        "family": name,
        "num_steps": num_steps,
        "toggle_off_max_abs_diff": toggle_off_diff,
        "toggle_off_bit_exact": toggle_off_diff == 0.0,
        "oracle_20step": {
            "nfe_used": res_oracle.nfe_used,
            "wall_ms": round(res_oracle.wall_ms, 2),
        },
        "atlas_platonic": {
            "config": {
                "tau_good": platonic_cfg.tau_good,
                "tau_maybe": platonic_cfg.tau_maybe,
                "max_consecutive_skips": platonic_cfg.max_consecutive_skips,
                "extrapolation_order": platonic_cfg.extrapolation_order,
            },
            "nfe_used": res_plat.nfe_used,
            "skips": res_plat.skips,
            "nogood_recycles": res_plat.nogood_recycles,
            "wall_ms": round(res_plat.wall_ms, 2),
            "wall_speedup_vs_oracle": round(res_oracle.wall_ms / max(res_plat.wall_ms, 1e-6), 3),
            "nfe_reduction_pct": round(100.0 * res_plat.skips / num_steps, 2),
            "latent_l2_vs_oracle": round(l2_plat, 6),
            "decoded_psnr_db_vs_oracle": psnr_plat,
            "state_histogram": res_plat.state_histogram,
            "skipped_steps": [
                i for i, st in enumerate(res_plat.step_states) if st == ad.PlatonicStepState.PROBABLY_GOOD.value
            ],
        },
        "naive_uniform_skip_equal_nfe": {
            "nfe_used": nfe_unif,
            "skips": len(unif_skips),
            "wall_ms": round(unif_wall_ms, 2),
            "latent_l2_vs_oracle": round(l2_unif, 6),
            "decoded_psnr_db_vs_oracle": psnr_unif,
            "skipped_steps": unif_skips,
        },
        "comparison": {
            "exact_same_nfe": same_nfe,
            "l2_error_reduction_factor": round(l2_unif / max(l2_plat, 1e-9), 3),
            "psnr_gain_db": round(psnr_plat - psnr_unif, 4) if math.isfinite(psnr_plat) and math.isfinite(psnr_unif) else None,
            "beats_uniform_on_l2": beats_l2,
            "beats_uniform_on_psnr": beats_psnr,
            "k2_family_pass": k2_family_pass,
        },
    }


def _tokenize_wordpiece_simple(vocab_path: pathlib.Path, text: str) -> list[int]:
    """Pure-stdlib whitespace/WordPiece lookup using BGE's vocab.txt (zero tokenizers/transformers)."""
    vocab: dict[str, int] = {}
    for idx, tok in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
        vocab[tok] = idx
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)
    ids = [cls_id]
    for word in text.lower().split():
        ids.append(vocab.get(word, unk_id))
    ids.append(sep_id)
    return ids


def _run_e2e_multimodal_real_bge_and_sd15_vae(
    vae: torch.nn.Module,
    unet: torch.nn.Module,
) -> dict[str, Any]:
    """Pipe real BAAI/bge-small-en-v1.5 (atlas-transformers) -> atlas-diffusers with zero HF imports."""
    sibling_at = REPO_ROOT.parent / "atlas-transformers"
    if sibling_at.is_dir() and str(sibling_at) not in sys.path:
        sys.path.insert(0, str(sibling_at))
    import atlas_transformers as at

    bge_dir = _resolve_snapshot(BGE_REPO, BGE_REV)
    prompt = "geometric brass astrolabe on a wooden desk in soft studio light"
    input_ids = torch.tensor([_tokenize_wordpiece_simple(bge_dir / "vocab.txt", prompt)], dtype=torch.long)

    t0 = time.perf_counter()
    bge_encoder = at.AutoModel.from_pretrained(bge_dir, device="cpu")
    bge_load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    bge_out = bge_encoder(input_ids)
    bge_encode_ms = (time.perf_counter() - t1) * 1000.0

    torch.manual_seed(404)
    proj = torch.nn.Linear(bge_out.last_hidden_state.shape[-1], 32, bias=False).eval()
    sched = ad.AtlasPlatonicScheduler(
        ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0),
        config=ad.PlatonicSchedulerConfig(enabled=True, tau_good=0.20, tau_maybe=0.45, max_consecutive_skips=1),
    )
    latents = torch.randn(1, 4, 32, 32)
    res = ad.run_multimodal_latent_pipeline(
        conditioning=bge_out,
        denoiser=unet,
        scheduler=sched,
        latents=latents,
        num_inference_steps=6,
        vae=vae,
        projection=proj,
    )

    zero_hf = ("transformers" not in sys.modules) and ("diffusers" not in sys.modules)
    return {
        "encoder_repo": BGE_REPO,
        "encoder_revision": BGE_REV,
        "vae_repo": SD15_VAE_REPO,
        "vae_revision": SD15_VAE_REV,
        "prompt": prompt,
        "token_count": int(input_ids.shape[1]),
        "encoder_hidden_shape": list(bge_out.last_hidden_state.shape),
        "projected_conditioning_shape": list(res.conditioning_shape),
        "decoded_image_shape": list(res.image.shape),
        "decoded_image_finite": bool(torch.isfinite(res.image).all().item()),
        "nfe_used": res.trajectory.nfe_used,
        "steps_total": res.trajectory.steps_total,
        "skips": res.trajectory.skips,
        "state_histogram": res.trajectory.state_histogram,
        "timing_ms": {
            "bge_load_ms": round(bge_load_ms, 2),
            "bge_encode_ms": round(bge_encode_ms, 2),
            "denoising_ms": round(res.trajectory.wall_ms, 2),
            "vae_decode_ms": round(res.vae_decode_ms, 2),
            "pipeline_total_ms": round(res.total_ms, 2),
        },
        "hf_imports_present": res.hf_imports_present,
        "k3_zero_hf_imports_pass": bool(
            zero_hf
            and res.hf_imports_present == {"transformers": False, "diffusers": False}
            and torch.isfinite(res.image).all().item()
            and list(res.image.shape) == [1, 3, 256, 256]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark AtlasPlatonicScheduler vs Naive Uniform Skip at equal NFE.")
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    vae_dir = _resolve_snapshot(SD15_VAE_REPO, SD15_VAE_REV)
    vae = ad.from_pretrained(vae_dir, device="cpu").eval()
    scaling = float(vae.config.get("scaling_factor", 0.18215))

    pattern_tensor, pattern_sha = _make_pattern_tensor(256)
    with torch.no_grad():
        z_clean = vae.encode(pattern_tensor).latent_dist.mode() * scaling
        z_coarse = F.avg_pool2d(z_clean, kernel_size=4, stride=4)
        z_coarse = F.interpolate(z_coarse, size=z_clean.shape[-2:], mode="bilinear", align_corners=False)

    torch.manual_seed(2026)
    z_init = torch.randn_like(z_clean)
    unet = ad.AtomicUNet2D(
        sample_size=32,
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
    cond = torch.randn(1, 6, 32)

    shared_platonic_cfg = ad.PlatonicSchedulerConfig(
        enabled=True,
        tau_good=0.08,
        tau_maybe=0.20,
        max_consecutive_skips=2,
        extrapolation_order=2,
    )

    flow_res = _benchmark_scheduler_family(
        name="flow_match_euler_flux_sd3_style",
        mode="flow",
        make_scheduler=lambda: ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0),
        platonic_cfg=shared_platonic_cfg,
        unet=unet,
        cond=cond,
        vae=vae,
        z_init=z_init,
        z_coarse=z_coarse,
        z_clean=z_clean,
        num_steps=20,
    )

    ddim_res = _benchmark_scheduler_family(
        name="ddim_sd15_style",
        mode="ddim",
        make_scheduler=lambda: ad.DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            beta_start=0.00085,
            beta_end=0.012,
            clip_sample=False,
        ),
        platonic_cfg=shared_platonic_cfg,
        unet=unet,
        cond=cond,
        vae=vae,
        z_init=z_init,
        z_coarse=z_coarse,
        z_clean=z_clean,
        num_steps=20,
    )

    e2e_res = _run_e2e_multimodal_real_bge_and_sd15_vae(vae, unet)

    k2_pass = bool(flow_res["comparison"]["k2_family_pass"] and ddim_res["comparison"]["k2_family_pass"])
    k2_verdict = "PASS" if k2_pass else "01_FAIL_BRINE"

    payload = {
        "schema": "atlas_platonic_scheduler_benchmark/v1",
        "certifies_zero_unknowns": False,
        "measured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
        },
        "vae_oracle": {
            "repo_id": SD15_VAE_REPO,
            "revision": SD15_VAE_REV,
            "input_pattern_sha256": pattern_sha,
            "latent_shape": list(z_clean.shape),
        },
        "verdicts": {
            "K1_TOGGLE_OFF_BIT_EXACT": (
                "PASS" if (flow_res["toggle_off_bit_exact"] and ddim_res["toggle_off_bit_exact"]) else "01_FAIL_BRINE"
            ),
            "K2_BEATS_UNIFORM_SKIP_AT_EQUAL_NFE": k2_verdict,
            "K3_E2E_MULTIMODAL_ZERO_HF_IMPORTS": "PASS" if e2e_res["k3_zero_hf_imports_pass"] else "01_FAIL_BRINE",
        },
        "benchmarks": {
            "flow_match_euler": flow_res,
            "ddim": ddim_res,
        },
        "e2e_multimodal_zero_hf": e2e_res,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {args.output.name}: verdicts={payload['verdicts']}")
    for fam_key in ("flow_match_euler", "ddim"):
        b = payload["benchmarks"][fam_key]
        p = b["atlas_platonic"]
        u = b["naive_uniform_skip_equal_nfe"]
        c = b["comparison"]
        print(
            f"  [{fam_key}] NFE={p['nfe_used']}/20 (uniform={u['nfe_used']}/20) "
            f"L2: platonic={p['latent_l2_vs_oracle']} vs uniform={u['latent_l2_vs_oracle']} ({c['l2_error_reduction_factor']}x) | "
            f"PSNR: platonic={p['decoded_psnr_db_vs_oracle']}dB vs uniform={u['decoded_psnr_db_vs_oracle']}dB | "
            f"speedup={p['wall_speedup_vs_oracle']}x | hist={p['state_histogram']}"
        )
    print(
        f"  [e2e_multimodal] {e2e_res['encoder_repo']} -> AtomicUNet2D -> {e2e_res['vae_repo']} "
        f"shape={e2e_res['decoded_image_shape']} hf_imports={e2e_res['hf_imports_present']} "
        f"pass={e2e_res['k3_zero_hf_imports_pass']}"
    )
    return 0 if (k2_pass and e2e_res["k3_zero_hf_imports_pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
