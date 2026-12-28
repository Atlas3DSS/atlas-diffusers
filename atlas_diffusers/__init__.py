"""atlas-diffusers: minimal, zero-pickle, fast-import diffusion substrate.

Top-level import is pure Python stdlib and never eagerly imports ``torch``,
``numpy``, or ``diffusers``. Submodules and classes are resolved lazily via
PEP 562 ``__getattr__`` when first accessed.
"""

from __future__ import annotations

import importlib
import json
import pathlib
from typing import Any

from .seam import DEFAULT_SEAM, VALID_HOOK_POINTS, AtlasSeam

__version__ = "0.1.0"

_REGISTRY_PATH = pathlib.Path(__file__).resolve().parent / "specs" / "registry.json"
_REGISTRY_CACHE: dict[str, Any] | None = None


def load_registry() -> dict[str, Any]:
    """Load the declarative T0 architecture & scheduler registry (pure stdlib)."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        _REGISTRY_CACHE = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    return _REGISTRY_CACHE


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # T1 primitives
    "retrieve_timesteps": (".primitives", "retrieve_timesteps"),
    "prepare_extra_step_kwargs": (".primitives", "prepare_extra_step_kwargs"),
    "retrieve_latents": (".primitives", "retrieve_latents"),
    "sinusoidal_timestep_embedding": (".primitives", "sinusoidal_timestep_embedding"),
    "get_2d_sincos_pos_embed": (".primitives", "get_2d_sincos_pos_embed"),
    "group_norm_silu_resnet_block": (".primitives", "group_norm_silu_resnet_block"),
    "adaln_zero_modulate": (".primitives", "adaln_zero_modulate"),
    "adaln_continuous_modulate": (".primitives", "adaln_continuous_modulate"),
    "cross_and_joint_attention": (".primitives", "cross_and_joint_attention"),
    "axial_nd_rope": (".primitives", "axial_nd_rope"),
    "apply_rotary_emb": (".primitives", "apply_rotary_emb"),
    "safe_safetensors_loader": (".primitives", "safe_safetensors_loader"),
    # Schedulers
    "SchedulerOutput": (".schedulers", "SchedulerOutput"),
    "DDIMScheduler": (".schedulers", "DDIMScheduler"),
    "EulerDiscreteScheduler": (".schedulers", "EulerDiscreteScheduler"),
    "DPMSolverMultistepScheduler": (".schedulers", "DPMSolverMultistepScheduler"),
    "FlowMatchEulerDiscreteScheduler": (".schedulers", "FlowMatchEulerDiscreteScheduler"),
    "PlatonicStepState": (".platonic_scheduler", "PlatonicStepState"),
    "PlatonicSchedulerConfig": (".platonic_scheduler", "PlatonicSchedulerConfig"),
    "PlatonicTrajectoryResult": (".platonic_scheduler", "PlatonicTrajectoryResult"),
    "AtlasPlatonicScheduler": (".platonic_scheduler", "AtlasPlatonicScheduler"),
    # Models
    "ModelOutput": (".models", "ModelOutput"),
    "DiagonalGaussianDistribution": (".models", "DiagonalGaussianDistribution"),
    "AtomicAutoencoderKL": (".models", "AtomicAutoencoderKL"),
    "AtomicUNet2D": (".models", "AtomicUNet2D"),
    "AtomicDiT": (".models", "AtomicDiT"),
    "AtomicMMDiT": (".models", "AtomicMMDiT"),
    # Bridge & Serving adapters
    "from_pretrained": (".bridge", "from_pretrained"),
    "from_hf_model": (".bridge", "from_hf_model"),
    "ServingAdapter": (".bridge", "ServingAdapter"),
    "build_vllm_omni_hook": (".bridge", "build_vllm_omni_hook"),
    "build_sglang_diffusion_hook": (".bridge", "build_sglang_diffusion_hook"),
    "build_openai_image_endpoint_adapter": (".bridge", "build_openai_image_endpoint_adapter"),
    # Zero-HF E2E Multimodal bridge
    "MultimodalPipelineResult": (".multimodal_bridge", "MultimodalPipelineResult"),
    "extract_conditioning_tensors": (".multimodal_bridge", "extract_conditioning_tensors"),
    "run_multimodal_latent_pipeline": (".multimodal_bridge", "run_multimodal_latent_pipeline"),
    # Fail-closed v1.1 stack-opt, dormant reclaim & JEPA telemetry seam
    "DormantReclaimReceipt": (".stack_opt", "DormantReclaimReceipt"),
    "lookup_diffusion_kernel_hint": (".stack_opt", "lookup_diffusion_kernel_hint"),
    "reclaim_dormant_buffer_pages": (".stack_opt", "reclaim_dormant_buffer_pages"),
    "probe_dormant_reclaim_bit_exact": (".stack_opt", "probe_dormant_reclaim_bit_exact"),
    "validate_jepa_prediction_telemetry": (".stack_opt", "validate_jepa_prediction_telemetry"),
}

__all__ = [
    "__version__",
    "AtlasSeam",
    "DEFAULT_SEAM",
    "VALID_HOOK_POINTS",
    "load_registry",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
