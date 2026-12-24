"""T1 Canonical Diffusion Primitives.

Replaces hundreds of copy-pasted helper functions across upstream diffusion
pipelines (138 copies of ``retrieve_timesteps``, 112 copies of
``prepare_extra_step_kwargs``, 104 copies of ``retrieve_latents``) with one
canonical implementation per primitive, plus the shared math and zero-pickle
``safetensors`` loader used by all models and schedulers.
"""

from __future__ import annotations

import inspect
import json
import math
import pathlib
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .seam import AtlasSeam

_FORBIDDEN_WEIGHT_EXTS = frozenset({".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"})


def retrieve_timesteps(
    scheduler: Any,
    num_inference_steps: int | None = None,
    device: str | torch.device | None = None,
    timesteps: Sequence[int | float] | None = None,
    sigmas: Sequence[float] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, int]:
    """Canonical timestep retrieval replacing 138 copy-pasted pipeline copies."""
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed.")

    sig = inspect.signature(scheduler.set_timesteps)
    params = set(sig.parameters.keys())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered_kwargs = kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in params}

    if timesteps is not None:
        if "timesteps" not in params and not has_var_kw:
            raise ValueError(
                f"{type(scheduler).__name__}.set_timesteps does not accept custom `timesteps`."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **filtered_kwargs)
        out_timesteps = scheduler.timesteps
        return out_timesteps, len(out_timesteps)

    if sigmas is not None:
        if "sigmas" not in params and not has_var_kw:
            raise ValueError(
                f"{type(scheduler).__name__}.set_timesteps does not accept custom `sigmas`."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **filtered_kwargs)
        out_timesteps = scheduler.timesteps
        return out_timesteps, len(out_timesteps)

    scheduler.set_timesteps(num_inference_steps, device=device, **filtered_kwargs)
    out_timesteps = scheduler.timesteps
    return out_timesteps, len(out_timesteps)


def prepare_extra_step_kwargs(
    scheduler: Any,
    generator: torch.Generator | None = None,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Canonical step kwargs builder replacing 112 copy-pasted pipeline copies."""
    params = set(inspect.signature(scheduler.step).parameters.keys())
    extra: dict[str, Any] = {}
    if "eta" in params:
        extra["eta"] = eta
    if "generator" in params:
        extra["generator"] = generator
    return extra


def retrieve_latents(
    encoder_output: Any,
    generator: torch.Generator | None = None,
    sample_mode: str = "sample",
) -> torch.Tensor:
    """Canonical VAE latent retrieval replacing 104 copy-pasted pipeline copies."""
    if hasattr(encoder_output, "latent_dist"):
        if sample_mode == "sample":
            return encoder_output.latent_dist.sample(generator)
        if sample_mode == "argmax":
            return encoder_output.latent_dist.mode()
        raise ValueError(f"Unsupported sample_mode={sample_mode!r}; expected 'sample' or 'argmax'.")
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("Could not access latents on encoder_output (expected `.latent_dist` or `.latents`).")


def sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Sinusoidal timestep embeddings (Ho et al. 2020 / DDPM convention)."""
    if timesteps.ndim != 1:
        raise ValueError(f"timesteps must be 1-D, got shape {tuple(timesteps.shape)}")
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even")
    dtype = torch.float32 if pos.device.type == "mps" else torch.float64
    omega = torch.arange(embed_dim // 2, device=pos.device, dtype=dtype) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0**omega)
    out = torch.outer(pos.reshape(-1).to(dtype), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: int | tuple[int, int],
    interpolation_scale: float = 1.0,
    base_size: int = 16,
    device: torch.device | None = None,
) -> torch.Tensor:
    """2D sinusoidal patch positional embedding matching DiT / SD3 conventions."""
    if isinstance(grid_size, int):
        grid_size = (grid_size, grid_size)
    grid_h = (
        torch.arange(grid_size[0], device=device, dtype=torch.float32)
        / (grid_size[0] / base_size)
        / interpolation_scale
    )
    grid_w = (
        torch.arange(grid_size[1], device=device, dtype=torch.float32)
        / (grid_size[1] / base_size)
        / interpolation_scale
    )
    grid = torch.stack(torch.meshgrid(grid_w, grid_h, indexing="xy"), dim=0)
    grid = grid.reshape(2, 1, grid_size[1], grid_size[0])
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return torch.cat([emb_h, emb_w], dim=1)


def axial_nd_rope(
    ids: torch.Tensor,
    axes_dim: Sequence[int],
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute N-dimensional axial RoPE (cos, sin) tables (e.g. Flux 3-axis RoPE)."""
    n_axes = ids.shape[-1]
    if len(axes_dim) != n_axes:
        raise ValueError(f"Expected {len(axes_dim)} coordinate axes, got {n_axes}.")
    pos = ids.float()
    freqs_dtype = torch.float32 if ids.device.type in ("mps", "npu") else torch.float64
    cos_out: list[torch.Tensor] = []
    sin_out: list[torch.Tensor] = []
    for i in range(n_axes):
        dim = axes_dim[i]
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim))
        angles = torch.outer(pos[:, i].to(freqs_dtype), freqs)
        if angles.device.type == "npu":
            angles = angles.float()
        cos_out.append(angles.cos().repeat_interleave(2, dim=1, output_size=dim).float())
        sin_out.append(angles.sin().repeat_interleave(2, dim=1, output_size=dim).float())
    return torch.cat(cos_out, dim=-1).to(ids.device), torch.cat(sin_out, dim=-1).to(ids.device)


def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    sequence_dim: int = 1,
) -> torch.Tensor:
    """Apply interleaved real rotary embeddings to query/key tensor."""
    cos, sin = freqs_cis
    if sequence_dim == 1:
        cos = cos[None, :, None, :].to(x.device)
        sin = sin[None, :, None, :].to(x.device)
    elif sequence_dim == 2:
        cos = cos[None, None, :, :].to(x.device)
        sin = sin[None, None, :, :].to(x.device)
    else:
        raise ValueError(f"sequence_dim must be 1 or 2, got {sequence_dim}")
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


def adaln_zero_modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    norm: nn.Module | None = None,
) -> torch.Tensor:
    """Apply adaLN-Zero shift/scale modulation: ``norm(x) * (1 + scale) + shift``."""
    h = norm(x) if norm is not None else x
    return h * (1.0 + scale[:, None, :]) + shift[:, None, :]


def adaln_continuous_modulate(
    x: torch.Tensor,
    emb: torch.Tensor,
    linear: nn.Module,
    norm: nn.Module,
) -> torch.Tensor:
    """Apply AdaLayerNormContinuous: linear(silu(emb)) -> (scale, shift)."""
    proj = linear(F.silu(emb).to(x.dtype))
    scale, shift = proj.chunk(2, dim=1)
    return norm(x) * (1.0 + scale)[:, None, :] + shift[:, None, :]


def group_norm_silu_resnet_block(
    hidden_states: torch.Tensor,
    norm1: nn.Module,
    conv1: nn.Module,
    norm2: nn.Module,
    conv2: nn.Module,
    temb: torch.Tensor | None = None,
    time_emb_proj: nn.Module | None = None,
    conv_shortcut: nn.Module | None = None,
    output_scale_factor: float = 1.0,
) -> torch.Tensor:
    """Canonical GroupNorm -> SiLU -> Conv2d residual block primitive."""
    residual = hidden_states
    h = conv1(F.silu(norm1(hidden_states)))
    if temb is not None and time_emb_proj is not None:
        h = h + time_emb_proj(F.silu(temb))[:, :, None, None]
    h = conv2(F.silu(norm2(h)))
    if conv_shortcut is not None:
        residual = conv_shortcut(residual)
    out = residual + h
    if output_scale_factor != 1.0:
        out = out / output_scale_factor
    return out


class ResnetBlock2D(nn.Module):
    """Hugging Face state-dict-compatible 2D residual block built on the canonical primitive."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        temb_channels: int | None = 512,
        groups: int = 32,
        eps: float = 1e-5,
        output_scale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        out_ch = in_channels if out_channels is None else out_channels
        self.output_scale_factor = output_scale_factor
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_ch, kernel_size=3, stride=1, padding=1)
        self.time_emb_proj = nn.Linear(temb_channels, out_ch) if temb_channels is not None else None
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_ch, eps=eps, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_ch, kernel_size=1, stride=1, padding=0)
            if in_channels != out_ch
            else None
        )

    def forward(self, input_tensor: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        return group_norm_silu_resnet_block(
            hidden_states=input_tensor,
            norm1=self.norm1,
            conv1=self.conv1,
            norm2=self.norm2,
            conv2=self.conv2,
            temb=temb,
            time_emb_proj=self.time_emb_proj,
            conv_shortcut=self.conv_shortcut,
            output_scale_factor=self.output_scale_factor,
        )


def cross_and_joint_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    heads: int,
    *,
    encoder_query: torch.Tensor | None = None,
    encoder_key: torch.Tensor | None = None,
    encoder_value: torch.Tensor | None = None,
    norm_q: nn.Module | None = None,
    norm_k: nn.Module | None = None,
    norm_added_q: nn.Module | None = None,
    norm_added_k: nn.Module | None = None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    joint_concat_order: str = "hidden_first",
    attention_mask: torch.Tensor | None = None,
    seam: AtlasSeam | None = None,
    layer_id: str = "",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Unified SDPA attention primitive for self, cross, SD3 joint, and Flux joint+RoPE attention.

    Inputs ``query``, ``key``, ``value`` have shape ``(B, S, H*D)``.
    If ``encoder_*`` projections are given, performs joint multimodal attention
    and returns ``(hidden_out, context_out)`` in ``(B, S, H*D)`` layout.
    """
    bsz = query.shape[0]
    head_dim = query.shape[-1] // heads

    q = query.view(bsz, -1, heads, head_dim)
    k = key.view(bsz, -1, heads, head_dim)
    v = value.view(bsz, -1, heads, head_dim)

    if norm_q is not None:
        q = norm_q(q)
    if norm_k is not None:
        k = norm_k(k)

    is_joint = encoder_query is not None and encoder_key is not None and encoder_value is not None
    hidden_len = q.shape[1]
    ctx_len = 0

    if is_joint:
        eq = encoder_query.view(bsz, -1, heads, head_dim)
        ek = encoder_key.view(bsz, -1, heads, head_dim)
        ev = encoder_value.view(bsz, -1, heads, head_dim)
        ctx_len = eq.shape[1]
        if norm_added_q is not None:
            eq = norm_added_q(eq)
        if norm_added_k is not None:
            ek = norm_added_k(ek)
        if joint_concat_order == "context_first":
            q = torch.cat([eq, q], dim=1)
            k = torch.cat([ek, k], dim=1)
            v = torch.cat([ev, v], dim=1)
        elif joint_concat_order == "hidden_first":
            q = torch.cat([q, eq], dim=1)
            k = torch.cat([k, ek], dim=1)
            v = torch.cat([v, ev], dim=1)
        else:
            raise ValueError(f"Unknown joint_concat_order={joint_concat_order!r}")

    if rotary_emb is not None:
        q = apply_rotary_emb(q, rotary_emb, sequence_dim=1)
        k = apply_rotary_emb(k, rotary_emb, sequence_dim=1)

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    if seam is not None and seam.enabled:
        k, v = seam.apply("attn_kv_cache", (k, v), layer_id=layer_id, query=q)

    attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
    attn_out = attn_out.transpose(1, 2).reshape(bsz, -1, heads * head_dim).to(query.dtype)

    if not is_joint:
        return attn_out
    if joint_concat_order == "context_first":
        return attn_out[:, ctx_len:], attn_out[:, :ctx_len]
    return attn_out[:, :hidden_len], attn_out[:, hidden_len:]


def safe_safetensors_loader(
    path_or_dir: str | pathlib.Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-pickle safetensors loader via ``safetensors.safe_open``.

    Supports either a single ``.safetensors`` file or a model directory
    containing ``diffusion_pytorch_model.safetensors``, ``model.safetensors``,
    a ``*.safetensors.index.json`` shard manifest, or sorted ``*.safetensors``
    files. Explicitly refuses legacy pickle-backed checkpoints.
    """
    from safetensors import safe_open

    target = pathlib.Path(path_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Weight path does not exist: {target}")

    shard_files: list[pathlib.Path] = []
    if target.is_file():
        if target.suffix.lower() in _FORBIDDEN_WEIGHT_EXTS or target.suffix.lower() != ".safetensors":
            raise ValueError(
                f"Refusing non-safetensors weight file {target.name!r}; atlas-diffusers is strictly zero-pickle."
            )
        shard_files = [target]
    else:
        index_files = sorted(target.glob("*.safetensors.index.json"))
        if index_files:
            index_data = json.loads(index_files[0].read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {})
            unique_shards = sorted(set(weight_map.values()))
            shard_files = [target / name for name in unique_shards]
        else:
            preferred = [
                target / "diffusion_pytorch_model.safetensors",
                target / "model.safetensors",
            ]
            found_pref = [p for p in preferred if p.is_file()]
            if found_pref:
                shard_files = [found_pref[0]]
            else:
                shard_files = sorted(target.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(
            f"No .safetensors files found in {target}. Legacy pickle weights (.bin/.pt/.ckpt) are not supported."
        )

    state_dict: dict[str, torch.Tensor] = {}
    for sf in shard_files:
        if sf.suffix.lower() != ".safetensors":
            raise ValueError(f"Refusing non-safetensors shard {sf.name!r}.")
        with safe_open(str(sf), framework="pt", device=device) as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                state_dict[key] = tensor
    return state_dict
