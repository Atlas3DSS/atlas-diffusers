"""Zero-HF end-to-end multimodal bridge: atlas-transformers -> atlas-diffusers.

Connects conditioning hidden states produced by ``atlas-transformers``
(CLIP / SigLIP / BERT / Qwen3 encoders) through an optional linear/callable
projection into any ``atlas-diffusers`` denoiser (``AtomicUNet2D``,
``AtomicMMDiT`` for SD3/Flux, or ``AtomicDiT``) driven by
``AtlasPlatonicScheduler`` and decoded via ``AtomicAutoencoderKL`` — with
strictly zero imports of Hugging Face ``transformers`` or ``diffusers``.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch

from .models import AtomicDiT, AtomicMMDiT
from .platonic_scheduler import (
    AtlasPlatonicScheduler,
    PlatonicSchedulerConfig,
    PlatonicTrajectoryResult,
)


@dataclass
class MultimodalPipelineResult:
    """Output receipt for ``run_multimodal_latent_pipeline``."""

    image: torch.Tensor
    latents: torch.Tensor
    conditioning_shape: tuple[int, ...]
    trajectory: PlatonicTrajectoryResult
    vae_decode_ms: float
    total_ms: float
    hf_imports_present: dict[str, bool]


def extract_conditioning_tensors(
    conditioning: torch.Tensor | tuple[torch.Tensor, torch.Tensor | None] | Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract ``(hidden_states, pooled_states)`` from a raw tensor or atlas-transformers output."""
    if isinstance(conditioning, torch.Tensor):
        hidden = conditioning.unsqueeze(1) if conditioning.ndim == 2 else conditioning
        return hidden, None
    if isinstance(conditioning, tuple) and len(conditioning) == 2 and isinstance(conditioning[0], torch.Tensor):
        hidden, pooled = conditioning
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        return hidden, pooled
    if hasattr(conditioning, "last_hidden_state") and conditioning.last_hidden_state is not None:
        hidden = conditioning.last_hidden_state
        pooled = getattr(conditioning, "pooler_output", None)
        return hidden, pooled
    if hasattr(conditioning, "hidden_states") and conditioning.hidden_states is not None:
        hs = conditioning.hidden_states
        hidden = hs[-1] if isinstance(hs, (list, tuple)) else hs
        return hidden, None
    raise TypeError(
        f"Unsupported conditioning object of type {type(conditioning).__name__}; "
        "expected torch.Tensor, (hidden, pooled) tuple, or atlas-transformers ModelOutput."
    )


def _default_flux_ids(
    seq_len: int,
    img_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    txt_ids = torch.zeros(seq_len, 3, device=device, dtype=dtype)
    side = max(int(round(img_tokens**0.5)), 1)
    idx = torch.arange(img_tokens, device=device, dtype=dtype)
    img_ids = torch.stack([torch.zeros_like(idx), idx // side, idx % side], dim=-1)
    return txt_ids, img_ids


def _build_denoiser_callable(
    denoiser: torch.nn.Module,
    scheduler: AtlasPlatonicScheduler,
    *,
    encoder_hidden_states: torch.Tensor,
    pooled_states: torch.Tensor | None,
    guidance: torch.Tensor | None,
    txt_ids: torch.Tensor | None,
    img_ids: torch.Tensor | None,
    added_cond_kwargs: dict[str, torch.Tensor] | None,
    class_labels: torch.Tensor | None,
    scale_model_input: bool,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    def _call(sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        x_in = scheduler.scale_model_input(sample, timestep) if scale_model_input else sample
        t_batch = timestep.expand(x_in.shape[0]) if timestep.ndim == 0 else timestep

        if isinstance(denoiser, AtomicMMDiT):
            pooled = pooled_states if pooled_states is not None else encoder_hidden_states.mean(dim=1)
            if denoiser.variant == "flux":
                t_flux = t_batch.to(dtype=x_in.dtype) / 1000.0
                resolved_txt_ids, resolved_img_ids = (
                    (txt_ids, img_ids)
                    if txt_ids is not None and img_ids is not None
                    else _default_flux_ids(encoder_hidden_states.shape[1], x_in.shape[1], x_in.device, x_in.dtype)
                )
                g = guidance if guidance is not None else torch.full((x_in.shape[0],), 3.5, device=x_in.device, dtype=x_in.dtype)
                out = denoiser(
                    hidden_states=x_in,
                    encoder_hidden_states=encoder_hidden_states,
                    pooled_projections=pooled,
                    timestep=t_flux,
                    guidance=g,
                    txt_ids=resolved_txt_ids,
                    img_ids=resolved_img_ids,
                )
            else:
                out = denoiser(
                    hidden_states=x_in,
                    encoder_hidden_states=encoder_hidden_states,
                    pooled_projections=pooled,
                    timestep=t_batch,
                )
        elif isinstance(denoiser, AtomicDiT):
            labels = (
                class_labels
                if class_labels is not None
                else torch.zeros(x_in.shape[0], dtype=torch.long, device=x_in.device)
            )
            out = denoiser(hidden_states=x_in, timestep=t_batch, class_labels=labels)
            sample_out = out.sample if hasattr(out, "sample") else out[0]
            return sample_out[:, : x_in.shape[1]]
        else:
            out = denoiser(
                x_in,
                t_batch,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond_kwargs,
            )
        return out.sample if hasattr(out, "sample") else out[0]

    return _call


def run_multimodal_latent_pipeline(
    conditioning: torch.Tensor | Any,
    denoiser: torch.nn.Module,
    scheduler: Any,
    latents: torch.Tensor,
    num_inference_steps: int = 20,
    *,
    vae: torch.nn.Module | None = None,
    projection: Callable[[torch.Tensor], torch.Tensor] | None = None,
    pooled_projection: Callable[[torch.Tensor], torch.Tensor] | None = None,
    platonic_config: PlatonicSchedulerConfig | None = None,
    guidance: torch.Tensor | None = None,
    txt_ids: torch.Tensor | None = None,
    img_ids: torch.Tensor | None = None,
    added_cond_kwargs: dict[str, torch.Tensor] | None = None,
    class_labels: torch.Tensor | None = None,
    scale_model_input: bool = True,
    step_kwargs: dict[str, Any] | None = None,
    denoiser_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> MultimodalPipelineResult:
    """Run an E2E multimodal latent denoising + VAE decode pipeline with zero HF imports."""
    t_total = time.perf_counter()
    hidden, pooled = extract_conditioning_tensors(conditioning)

    with torch.no_grad():
        if projection is not None:
            hidden = projection(hidden)
        if pooled is None and pooled_projection is not None:
            pooled = pooled_projection(hidden.mean(dim=1))
        elif pooled is not None and pooled_projection is not None:
            pooled = pooled_projection(pooled)

        wrapped_sched = (
            scheduler
            if isinstance(scheduler, AtlasPlatonicScheduler)
            else AtlasPlatonicScheduler(scheduler, config=platonic_config)
        )

        active_denoiser_fn = (
            denoiser_fn
            if denoiser_fn is not None
            else _build_denoiser_callable(
                denoiser,
                wrapped_sched,
                encoder_hidden_states=hidden,
                pooled_states=pooled,
                guidance=guidance,
                txt_ids=txt_ids,
                img_ids=img_ids,
                added_cond_kwargs=added_cond_kwargs,
                class_labels=class_labels,
                scale_model_input=scale_model_input,
            )
        )

        trajectory = wrapped_sched.run_trajectory(
            active_denoiser_fn,
            latents,
            num_inference_steps=num_inference_steps,
            device=latents.device,
            step_kwargs=step_kwargs,
        )

        vae_decode_ms = 0.0
        if vae is not None:
            t_vae = time.perf_counter()
            vae_cfg = getattr(vae, "config", {})
            scaling_factor = float(vae_cfg.get("scaling_factor", 0.18215))
            shift_factor = vae_cfg.get("shift_factor", None)
            z_dec = trajectory.latents / scaling_factor
            if shift_factor is not None:
                z_dec = z_dec + float(shift_factor)
            decoded = vae.decode(z_dec)
            image = decoded.sample if hasattr(decoded, "sample") else decoded[0]
            vae_decode_ms = (time.perf_counter() - t_vae) * 1000.0
        else:
            image = trajectory.latents

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return MultimodalPipelineResult(
        image=image,
        latents=trajectory.latents,
        conditioning_shape=tuple(hidden.shape),
        trajectory=trajectory,
        vae_decode_ms=vae_decode_ms,
        total_ms=total_ms,
        hf_imports_present={
            "transformers": "transformers" in sys.modules,
            "diffusers": "diffusers" in sys.modules,
        },
    )
