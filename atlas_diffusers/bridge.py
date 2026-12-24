"""Zero-friction Hugging Face base bridge and lazy multimodal serving hooks.

- ``from_pretrained(model_dir)`` reads standard HF ``config.json`` or
  ``scheduler_config.json`` plus ``*.safetensors`` strictly via
  ``safe_safetensors_loader`` (zero pickle, zero ``torch.load``).
- ``from_hf_model(hf_obj)`` constructs the matching ``atlas-diffusers`` model
  or scheduler directly from an in-memory Hugging Face ``diffusers`` instance
  using ``config`` + ``state_dict()`` (strict=True key parity).
- Lazy multimodal serving hooks (``ServingAdapter``, ``build_vllm_omni_hook``,
  ``build_sglang_diffusion_hook``, ``build_openai_image_endpoint_adapter``)
  avoid eagerly importing optional serving frameworks.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any, Callable

import torch

from . import load_registry
from .models import AtomicAutoencoderKL, AtomicDiT, AtomicMMDiT, AtomicUNet2D
from .primitives import safe_safetensors_loader
from .schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
)
from .seam import DEFAULT_SEAM, AtlasSeam

_MODEL_BUILDERS: dict[str, Callable[..., torch.nn.Module]] = {
    "AutoencoderKL": AtomicAutoencoderKL,
    "UNet2DConditionModel": AtomicUNet2D,
    "DiTTransformer2DModel": AtomicDiT,
    "SD3Transformer2DModel": lambda **kw: AtomicMMDiT(variant="sd3", **kw),
    "FluxTransformer2DModel": lambda **kw: AtomicMMDiT(variant="flux", **kw),
}

_SCHEDULER_BUILDERS: dict[str, type[Any]] = {
    "DDIMScheduler": DDIMScheduler,
    "EulerDiscreteScheduler": EulerDiscreteScheduler,
    "DPMSolverMultistepScheduler": DPMSolverMultistepScheduler,
    "FlowMatchEulerDiscreteScheduler": FlowMatchEulerDiscreteScheduler,
}


def _extract_config_dict(obj_or_cfg: Any) -> dict[str, Any]:
    if isinstance(obj_or_cfg, dict):
        return dict(obj_or_cfg)
    if hasattr(obj_or_cfg, "config"):
        cfg = obj_or_cfg.config
        if isinstance(cfg, dict):
            return dict(cfg)
        return {k: cfg[k] for k in cfg.keys()}
    raise TypeError(f"Cannot extract config dictionary from {type(obj_or_cfg).__name__}.")


def _resolve_class_name(config: dict[str, Any], fallback_obj: Any | None = None) -> str:
    cls_name = config.get("_class_name")
    if isinstance(cls_name, str) and cls_name:
        return cls_name
    if fallback_obj is not None:
        return type(fallback_obj).__name__
    raise ValueError("Config is missing `_class_name`; cannot dispatch model or scheduler.")


def from_config(config: dict[str, Any], *, seam: AtlasSeam | None = None) -> Any:
    """Instantiate an atlas-diffusers model or scheduler from an HF config dict."""
    cls_name = _resolve_class_name(config)
    registry = load_registry()
    if cls_name in _SCHEDULER_BUILDERS:
        return _SCHEDULER_BUILDERS[cls_name](seam=seam, **config)
    if cls_name in _MODEL_BUILDERS:
        return _MODEL_BUILDERS[cls_name](seam=seam, **config)
    if cls_name in registry.get("models", {}) and registry["models"][cls_name].get("status") != "verified_phase1":
        raise NotImplementedError(
            f"Architecture {cls_name!r} is registered as planned/unverified in v0.1.0 and not yet enabled."
        )
    raise ValueError(f"Unsupported Hugging Face class {cls_name!r}.")


_LEGACY_ATTN_KEY_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (".query.", ".to_q."),
    (".key.", ".to_k."),
    (".value.", ".to_v."),
    (".proj_attn.", ".to_out.0."),
)


def _normalize_legacy_hf_state_dict(
    state_dict: dict[str, torch.Tensor],
    expected_keys: set[str],
) -> dict[str, torch.Tensor]:
    """Remap pre-0.17 HF diffusers attention keys (query/key/value/proj_attn) to canonical keys."""
    normalized: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key in expected_keys:
            normalized[key] = tensor
            continue
        remapped = key
        for old, new in _LEGACY_ATTN_KEY_REPLACEMENTS:
            if old in remapped:
                candidate = remapped.replace(old, new)
                if candidate in expected_keys:
                    remapped = candidate
                    break
        normalized[remapped] = tensor
    return normalized


def from_pretrained(
    model_dir: str | pathlib.Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
    seam: AtlasSeam | None = None,
    strict: bool = True,
) -> Any:
    """Load a Hugging Face model or scheduler directory strictly via safetensors."""
    root = pathlib.Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found: {root}")

    sched_cfg_path = root / "scheduler_config.json"
    model_cfg_path = root / "config.json"
    if sched_cfg_path.is_file() and not model_cfg_path.is_file():
        cfg = json.loads(sched_cfg_path.read_text(encoding="utf-8"))
        return from_config(cfg, seam=seam)

    if not model_cfg_path.is_file():
        raise FileNotFoundError(f"Neither config.json nor scheduler_config.json found in {root}")

    cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
    cls_name = _resolve_class_name(cfg)
    if cls_name in _SCHEDULER_BUILDERS:
        return from_config(cfg, seam=seam)

    model = from_config(cfg, seam=seam)
    state_dict = safe_safetensors_loader(root, device=device, dtype=dtype)
    state_dict = _normalize_legacy_hf_state_dict(state_dict, set(model.state_dict().keys()))
    if dtype is not None:
        model = model.to(device=device, dtype=dtype)
    else:
        model = model.to(device=device)
    model.load_state_dict(state_dict, strict=strict)
    model.eval()
    return model


def from_hf_model(
    hf_obj: Any,
    *,
    seam: AtlasSeam | None = None,
    strict: bool = True,
) -> Any:
    """Convert an in-memory Hugging Face diffusers model or scheduler directly."""
    cfg = _extract_config_dict(hf_obj)
    cfg.setdefault("_class_name", type(hf_obj).__name__)
    obj = from_config(cfg, seam=seam)
    if isinstance(obj, torch.nn.Module):
        sd = hf_obj.state_dict()
        sample_tensor = next(iter(sd.values()), None)
        if sample_tensor is not None:
            obj = obj.to(device=sample_tensor.device, dtype=sample_tensor.dtype)
        obj.load_state_dict(sd, strict=strict)
        obj.eval()
    return obj


@dataclass(frozen=True)
class ServingAdapter:
    """Lazy serving-engine multimodal adapter descriptor (zero eager server imports)."""

    backend: str
    model_family: str
    seam: AtlasSeam
    request_handler: Callable[[dict[str, Any]], dict[str, Any]]

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        return self.request_handler(request)


def build_vllm_omni_hook(
    denoiser: torch.nn.Module,
    scheduler: Any,
    *,
    seam: AtlasSeam | None = None,
) -> ServingAdapter:
    """Create a lazy vLLM-compatible multimodal denoising hook without importing vllm."""
    active_seam = seam if seam is not None else getattr(denoiser, "seam", DEFAULT_SEAM)

    def _handle(req: dict[str, Any]) -> dict[str, Any]:
        latents = req["latents"]
        timestep = req["timestep"]
        model_kwargs = req.get("model_kwargs", {})
        with torch.no_grad():
            pred = denoiser(latents, timestep, **model_kwargs)
            sample_pred = pred.sample if hasattr(pred, "sample") else pred[0]
            stepped = scheduler.step(sample_pred, timestep, latents)
        return {"prev_sample": stepped.prev_sample, "seam_enabled": active_seam.enabled}

    return ServingAdapter("vllm_omni", type(denoiser).__name__, active_seam, _handle)


def build_sglang_diffusion_hook(
    denoiser: torch.nn.Module,
    scheduler: Any,
    *,
    seam: AtlasSeam | None = None,
) -> ServingAdapter:
    """Create a lazy SGLang-compatible diffusion step hook without importing sglang."""
    active_seam = seam if seam is not None else getattr(denoiser, "seam", DEFAULT_SEAM)

    def _handle(req: dict[str, Any]) -> dict[str, Any]:
        latents = req["latents"]
        timestep = req["timestep"]
        model_kwargs = req.get("model_kwargs", {})
        with torch.no_grad():
            pred = denoiser(latents, timestep, **model_kwargs)
            sample_pred = pred.sample if hasattr(pred, "sample") else pred[0]
            stepped = scheduler.step(sample_pred, timestep, latents)
        return {"latents": stepped.prev_sample, "seam_enabled": active_seam.enabled}

    return ServingAdapter("sglang_diffusion", type(denoiser).__name__, active_seam, _handle)


def build_openai_image_endpoint_adapter(
    denoiser: torch.nn.Module,
    vae: torch.nn.Module,
    scheduler: Any,
    *,
    seam: AtlasSeam | None = None,
) -> ServingAdapter:
    """Create a lazy OpenAI `/v1/images/generations`-shaped payload adapter."""
    active_seam = seam if seam is not None else getattr(denoiser, "seam", DEFAULT_SEAM)

    def _handle(req: dict[str, Any]) -> dict[str, Any]:
        latents = req["latents"]
        timesteps = req["timesteps"]
        model_kwargs = req.get("model_kwargs", {})
        scaling = float(getattr(vae, "config", {}).get("scaling_factor", 0.18215))
        with torch.no_grad():
            x = latents
            for t in timesteps:
                out = denoiser(x, t, **model_kwargs)
                pred = out.sample if hasattr(out, "sample") else out[0]
                x = scheduler.step(pred, t, x).prev_sample
            decoded = vae.decode(x / scaling).sample
        return {
            "object": "image.tensor",
            "shape": list(decoded.shape),
            "tensor": decoded,
            "seam_enabled": active_seam.enabled,
        }

    return ServingAdapter("openai_images", type(denoiser).__name__, active_seam, _handle)
