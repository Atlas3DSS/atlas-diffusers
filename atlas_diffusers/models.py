"""Unified minimal diffusion model architectures built on T1 primitives.

Covers:
- ``AtomicAutoencoderKL`` (2D VAE encoder/decoder; Kingma & Welling 2013, Rombach et al. 2022)
- ``AtomicUNet2D`` (SD1.5 & SDXL UNet2DConditionModel; Rombach et al. 2022, Podell et al. 2023)
- ``AtomicDiT`` (DiTTransformer2DModel; Peebles & Xie 2022)
- ``AtomicMMDiT`` (SD3 & Flux MMDiT from one unified substrate; Esser et al. 2024, Black Forest Labs 2024)

All modules preserve Hugging Face ``state_dict`` key compatibility so
``safetensors`` checkpoints load directly with zero conversion and wire into
the default-OFF ``AtlasSeam`` (``Toggle-OFF == 0.0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import (
    ResnetBlock2D,
    adaln_continuous_modulate,
    adaln_zero_modulate,
    axial_nd_rope,
    cross_and_joint_attention,
    get_2d_sincos_pos_embed,
    sinusoidal_timestep_embedding,
)
from .seam import DEFAULT_SEAM, AtlasSeam


@dataclass
class ModelOutput:
    """Minimal model output container supporting `.sample` / `.latent_dist`."""

    sample: torch.Tensor | None = None
    latent_dist: DiagonalGaussianDistribution | None = None

    def __getitem__(self, idx: int) -> Any:
        if idx == 0:
            return self.sample if self.sample is not None else self.latent_dist
        raise IndexError(idx)


class DiagonalGaussianDistribution:
    """Diagonal Gaussian posterior matching diffusers AutoencoderKL."""

    def __init__(self, parameters: torch.Tensor) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return self.mean + self.std * noise

    def mode(self) -> torch.Tensor:
        return self.mean


# ---------------------------------------------------------------------------
# Shared lightweight building blocks (HF state_dict key compatible)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(orig_dtype) * self.weight


class _TimestepMLP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, act_fn: str = "silu") -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, out_channels)
        self.linear_2 = nn.Linear(out_channels, out_channels)
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = F.silu(x) if self.act_fn == "silu" else F.gelu(x)
        return self.linear_2(x)


class _LabelEmbedding(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + int(dropout_prob > 0), hidden_size)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embedding_table(labels)


class _CombinedTimestepLabelEmbeddings(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int, class_dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.timestep_embedder = _TimestepMLP(256, embedding_dim)
        self.class_embedder = _LabelEmbedding(num_classes, embedding_dim, class_dropout_prob)

    def forward(
        self,
        timestep: torch.Tensor,
        class_labels: torch.Tensor,
        hidden_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        t_proj = sinusoidal_timestep_embedding(timestep, 256, flip_sin_to_cos=True, downscale_freq_shift=1.0)
        if hidden_dtype is not None:
            t_proj = t_proj.to(dtype=hidden_dtype)
        return self.timestep_embedder(t_proj) + self.class_embedder(class_labels)


class _CombinedTimestepTextEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int, pooled_projection_dim: int, with_guidance: bool = False) -> None:
        super().__init__()
        self.timestep_embedder = _TimestepMLP(256, embedding_dim)
        self.guidance_embedder = _TimestepMLP(256, embedding_dim) if with_guidance else None
        self.text_embedder = _TimestepMLP(pooled_projection_dim, embedding_dim)

    def forward(
        self,
        timestep: torch.Tensor,
        pooled_projection: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_proj = sinusoidal_timestep_embedding(timestep, 256, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        emb = self.timestep_embedder(t_proj.to(dtype=pooled_projection.dtype))
        if self.guidance_embedder is not None and guidance is not None:
            g_proj = sinusoidal_timestep_embedding(guidance, 256, flip_sin_to_cos=True, downscale_freq_shift=0.0)
            emb = emb + self.guidance_embedder(g_proj.to(dtype=pooled_projection.dtype))
        return emb + self.text_embedder(pooled_projection)


class _AdaLayerNormZero(nn.Module):
    def __init__(self, dim: int, num_embeddings: int | None = None) -> None:
        super().__init__()
        self.emb = _CombinedTimestepLabelEmbeddings(num_embeddings, dim) if num_embeddings is not None else None
        self.linear = nn.Linear(dim, 6 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.emb is not None:
            assert timestep is not None and class_labels is not None
            emb = self.emb(timestep, class_labels, hidden_dtype=x.dtype)
        assert emb is not None
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.linear(F.silu(emb)).chunk(6, dim=1)
        x = adaln_zero_modulate(x, shift_msa, scale_msa, norm=self.norm)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class _AdaLayerNormZeroSingle(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 3 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = self.linear(F.silu(emb)).chunk(3, dim=1)
        return adaln_zero_modulate(x, shift, scale, norm=self.norm), gate


class _AdaLayerNormContinuous(nn.Module):
    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.linear = nn.Linear(cond_dim, dim * 2, bias=True)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return adaln_continuous_modulate(x, emb, self.linear, self.norm)


class _GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, gate = self.proj(x).chunk(2, dim=-1)
        return h * F.gelu(gate)


class _GELUProj(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, approximate: str = "tanh") -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=True)
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate=self.approximate)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, activation: str = "geglu") -> None:
        super().__init__()
        inner = int(dim * mult)
        act_layer: nn.Module = _GEGLU(dim, inner) if activation == "geglu" else _GELUProj(dim, inner, "tanh")
        self.net = nn.ModuleList([act_layer, nn.Identity(), nn.Linear(inner, dim, bias=True)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for mod in self.net:
            x = mod(x)
        return x


class _Downsample2D(nn.Module):
    def __init__(self, channels: int, padding: int = 1) -> None:
        super().__init__()
        self.padding = padding
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding == 0:
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0)
        return self.conv(x)


class _Upsample2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, output_size: tuple[int, int] | None = None) -> torch.Tensor:
        if output_size is None:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        else:
            x = F.interpolate(x, size=output_size, mode="nearest")
        return self.conv(x)


class _SelfOrCrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        cross_attention_dim: int | None = None,
        heads: int = 8,
        qkv_bias: bool = False,
        out_bias: bool = True,
        group_norm_groups: int | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        kv_dim = query_dim if cross_attention_dim is None else cross_attention_dim
        self.group_norm = (
            nn.GroupNorm(group_norm_groups, query_dim, eps=1e-6, affine=True)
            if group_norm_groups is not None
            else None
        )
        self.to_q = nn.Linear(query_dim, query_dim, bias=qkv_bias)
        self.to_k = nn.Linear(kv_dim, query_dim, bias=qkv_bias)
        self.to_v = nn.Linear(kv_dim, query_dim, bias=qkv_bias)
        self.to_out = nn.ModuleList([nn.Linear(query_dim, query_dim, bias=out_bias), nn.Identity()])

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        seam: AtlasSeam | None = None,
        layer_id: str = "",
    ) -> torch.Tensor:
        is_4d = hidden_states.ndim == 4
        residual = hidden_states
        if is_4d:
            bsz, ch, h, w = hidden_states.shape
            if self.group_norm is not None:
                hidden_states = self.group_norm(hidden_states)
            hidden_states = hidden_states.view(bsz, ch, h * w).transpose(1, 2)
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        out = cross_and_joint_attention(
            self.to_q(hidden_states),
            self.to_k(ctx),
            self.to_v(ctx),
            heads=self.heads,
            seam=seam,
            layer_id=layer_id,
        )
        assert isinstance(out, torch.Tensor)
        out = self.to_out[0](out)
        if is_4d:
            out = out.transpose(1, 2).reshape(residual.shape)
            return residual + out
        return out


# ---------------------------------------------------------------------------
# 1. AtomicAutoencoderKL (2D VAE)
# ---------------------------------------------------------------------------


class _VAEDownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_layers: int, groups: int, add_downsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, temb_channels=None, groups=groups, eps=1e-6) for i in range(num_layers)]
        )
        self.downsamplers = nn.ModuleList([_Downsample2D(out_ch, padding=0)]) if add_downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if self.downsamplers is not None:
            for d in self.downsamplers:
                x = d(x)
        return x


class _VAEUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_layers: int, groups: int, add_upsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, temb_channels=None, groups=groups, eps=1e-6) for i in range(num_layers)]
        )
        self.upsamplers = nn.ModuleList([_Upsample2D(out_ch)]) if add_upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if self.upsamplers is not None:
            for u in self.upsamplers:
                x = u(x)
        return x


class _VAEMidBlock(nn.Module):
    def __init__(self, ch: int, groups: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                ResnetBlock2D(ch, ch, temb_channels=None, groups=groups, eps=1e-6),
                ResnetBlock2D(ch, ch, temb_channels=None, groups=groups, eps=1e-6),
            ]
        )
        self.attentions = nn.ModuleList(
            [_SelfOrCrossAttention(ch, heads=1, qkv_bias=True, out_bias=True, group_norm_groups=groups)]
        )

    def forward(self, x: torch.Tensor, seam: AtlasSeam, prefix: str) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x, seam=seam, layer_id=f"{prefix}.mid.attn")
        x = self.resnets[1](x)
        return x


class _VAEEncoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, block_out_channels: Sequence[int], layers_per_block: int, groups: int) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, block_out_channels[0], kernel_size=3, stride=1, padding=1)
        blocks = []
        ch = block_out_channels[0]
        for i, out_c in enumerate(block_out_channels):
            blocks.append(_VAEDownBlock(ch, out_c, layers_per_block, groups, add_downsample=(i < len(block_out_channels) - 1)))
            ch = out_c
        self.down_blocks = nn.ModuleList(blocks)
        self.mid_block = _VAEMidBlock(block_out_channels[-1], groups)
        self.conv_norm_out = nn.GroupNorm(groups, block_out_channels[-1], eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(block_out_channels[-1], out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, seam: AtlasSeam) -> torch.Tensor:
        x = self.conv_in(x)
        for idx, blk in enumerate(self.down_blocks):
            x = blk(x)
            x = seam.apply("post_block", x, model="AtomicAutoencoderKL", block=f"encoder.down.{idx}")
        x = self.mid_block(x, seam, "encoder")
        x = self.conv_out(F.silu(self.conv_norm_out(x)))
        return x


class _VAEDecoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, block_out_channels: Sequence[int], layers_per_block: int, groups: int) -> None:
        super().__init__()
        rev = list(reversed(block_out_channels))
        self.conv_in = nn.Conv2d(in_ch, rev[0], kernel_size=3, stride=1, padding=1)
        self.mid_block = _VAEMidBlock(rev[0], groups)
        blocks = []
        ch = rev[0]
        for i, out_c in enumerate(rev):
            blocks.append(_VAEUpBlock(ch, out_c, layers_per_block + 1, groups, add_upsample=(i < len(rev) - 1)))
            ch = out_c
        self.up_blocks = nn.ModuleList(blocks)
        self.conv_norm_out = nn.GroupNorm(groups, rev[-1], eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(rev[-1], out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor, seam: AtlasSeam) -> torch.Tensor:
        x = self.conv_in(z)
        x = self.mid_block(x, seam, "decoder")
        for idx, blk in enumerate(self.up_blocks):
            x = blk(x)
            x = seam.apply("post_block", x, model="AtomicAutoencoderKL", block=f"decoder.up.{idx}")
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class AtomicAutoencoderKL(nn.Module):
    """Unified 2D AutoencoderKL with fp32 parity against Hugging Face diffusers."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        block_out_channels: Sequence[int] = (64,),
        layers_per_block: int = 1,
        latent_channels: int = 4,
        norm_num_groups: int = 32,
        scaling_factor: float = 0.18215,
        shift_factor: float | None = None,
        use_quant_conv: bool = True,
        use_post_quant_conv: bool = True,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        self.config = {
            "_class_name": "AutoencoderKL",
            "in_channels": in_channels,
            "out_channels": out_channels,
            "block_out_channels": list(block_out_channels),
            "layers_per_block": layers_per_block,
            "latent_channels": latent_channels,
            "norm_num_groups": norm_num_groups,
            "scaling_factor": scaling_factor,
            "shift_factor": shift_factor,
            "use_quant_conv": use_quant_conv,
            "use_post_quant_conv": use_post_quant_conv,
        }
        self.seam: AtlasSeam = seam if seam is not None else DEFAULT_SEAM
        self.encoder = _VAEEncoder(in_channels, 2 * latent_channels, block_out_channels, layers_per_block, norm_num_groups)
        self.decoder = _VAEDecoder(latent_channels, out_channels, block_out_channels, layers_per_block, norm_num_groups)
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, kernel_size=1) if use_quant_conv else None
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, kernel_size=1) if use_post_quant_conv else None

    def encode(self, x: torch.Tensor, return_dict: bool = True) -> ModelOutput | tuple[DiagonalGaussianDistribution]:
        h = self.encoder(x, self.seam)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        h = self.seam.apply("vae_latent", h, model="AtomicAutoencoderKL", direction="encode")
        posterior = DiagonalGaussianDistribution(h)
        return ModelOutput(latent_dist=posterior) if return_dict else (posterior,)

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> ModelOutput | tuple[torch.Tensor]:
        z = self.seam.apply("vae_latent", z, model="AtomicAutoencoderKL", direction="decode")
        if self.post_quant_conv is not None:
            z = self.post_quant_conv(z)
        dec = self.decoder(z, self.seam)
        return ModelOutput(sample=dec) if return_dict else (dec,)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> ModelOutput | tuple[torch.Tensor]:
        post = self.encode(sample).latent_dist
        assert post is not None
        z = post.sample(generator) if sample_posterior else post.mode()
        return self.decode(z, return_dict=return_dict)


# ---------------------------------------------------------------------------
# 2. AtomicUNet2D (SD1.5 + SDXL UNet2DConditionModel)
# ---------------------------------------------------------------------------


class _UNetTransformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int, cross_attention_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn1 = _SelfOrCrossAttention(dim, cross_attention_dim=None, heads=heads, qkv_bias=False, out_bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.attn2 = _SelfOrCrossAttention(dim, cross_attention_dim=cross_attention_dim, heads=heads, qkv_bias=False, out_bias=True)
        self.norm3 = nn.LayerNorm(dim, eps=1e-5)
        self.ff = _FeedForward(dim, mult=4, activation="geglu")

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        seam: AtlasSeam,
        layer_id: str,
    ) -> torch.Tensor:
        x = x + self.attn1(self.norm1(x), seam=seam, layer_id=f"{layer_id}.attn1")
        x = x + self.attn2(self.norm2(x), encoder_hidden_states=encoder_hidden_states, seam=seam, layer_id=f"{layer_id}.attn2")
        x = x + self.ff(self.norm3(x))
        return x


class _UNetSpatialTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        heads: int,
        num_layers: int,
        cross_attention_dim: int,
        norm_num_groups: int,
        use_linear_projection: bool,
    ) -> None:
        super().__init__()
        self.use_linear_projection = use_linear_projection
        self.norm = nn.GroupNorm(norm_num_groups, in_channels, eps=1e-6, affine=True)
        if use_linear_projection:
            self.proj_in: nn.Module = nn.Linear(in_channels, in_channels)
            self.proj_out: nn.Module = nn.Linear(in_channels, in_channels)
        else:
            self.proj_in = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
            self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.transformer_blocks = nn.ModuleList(
            [_UNetTransformerLayer(in_channels, heads, cross_attention_dim) for _ in range(num_layers)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        seam: AtlasSeam,
        layer_id: str,
    ) -> torch.Tensor:
        bsz, ch, h, w = hidden_states.shape
        residual = hidden_states
        x = self.norm(hidden_states)
        if not self.use_linear_projection:
            x = self.proj_in(x)
            x = x.permute(0, 2, 3, 1).reshape(bsz, h * w, ch)
        else:
            x = x.permute(0, 2, 3, 1).reshape(bsz, h * w, ch)
            x = self.proj_in(x)
        for i, blk in enumerate(self.transformer_blocks):
            x = blk(x, encoder_hidden_states, seam=seam, layer_id=f"{layer_id}.tb.{i}")
        if not self.use_linear_projection:
            x = x.reshape(bsz, h, w, ch).permute(0, 3, 1, 2).contiguous()
            x = self.proj_out(x)
        else:
            x = self.proj_out(x)
            x = x.reshape(bsz, h, w, ch).permute(0, 3, 1, 2).contiguous()
        return x + residual


class _UNetDownBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        temb_ch: int,
        num_layers: int,
        groups: int,
        norm_eps: float,
        has_attn: bool,
        heads: int,
        transformer_layers: int,
        cross_attention_dim: int,
        use_linear_projection: bool,
        add_downsample: bool,
        downsample_padding: int,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [ResnetBlock2D(in_ch if i == 0 else out_ch, out_ch, temb_channels=temb_ch, groups=groups, eps=norm_eps) for i in range(num_layers)]
        )
        self.attentions = (
            nn.ModuleList(
                [
                    _UNetSpatialTransformer(out_ch, heads, transformer_layers, cross_attention_dim, groups, use_linear_projection)
                    for _ in range(num_layers)
                ]
            )
            if has_attn
            else None
        )
        self.downsamplers = nn.ModuleList([_Downsample2D(out_ch, padding=downsample_padding)]) if add_downsample else None

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        seam: AtlasSeam,
        block_id: str,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        out_states: list[torch.Tensor] = []
        for i, resnet in enumerate(self.resnets):
            x = resnet(x, temb)
            if self.attentions is not None:
                x = self.attentions[i](x, encoder_hidden_states, seam=seam, layer_id=f"{block_id}.attn.{i}")
            out_states.append(x)
        if self.downsamplers is not None:
            for d in self.downsamplers:
                x = d(x)
            out_states.append(x)
        return x, tuple(out_states)


class _UNetUpBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        prev_out_ch: int,
        out_ch: int,
        temb_ch: int,
        num_layers: int,
        groups: int,
        norm_eps: float,
        has_attn: bool,
        heads: int,
        transformer_layers: int,
        cross_attention_dim: int,
        use_linear_projection: bool,
        add_upsample: bool,
    ) -> None:
        super().__init__()
        resnets = []
        for i in range(num_layers):
            res_skip = in_ch if (i == num_layers - 1) else out_ch
            resnet_in = prev_out_ch if i == 0 else out_ch
            resnets.append(ResnetBlock2D(resnet_in + res_skip, out_ch, temb_channels=temb_ch, groups=groups, eps=norm_eps))
        self.resnets = nn.ModuleList(resnets)
        self.attentions = (
            nn.ModuleList(
                [
                    _UNetSpatialTransformer(out_ch, heads, transformer_layers, cross_attention_dim, groups, use_linear_projection)
                    for _ in range(num_layers)
                ]
            )
            if has_attn
            else None
        )
        self.upsamplers = nn.ModuleList([_Upsample2D(out_ch)]) if add_upsample else None

    def forward(
        self,
        x: torch.Tensor,
        res_hidden_states_tuple: tuple[torch.Tensor, ...],
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        upsample_size: tuple[int, int] | None,
        seam: AtlasSeam,
        block_id: str,
    ) -> torch.Tensor:
        for i, resnet in enumerate(self.resnets):
            res_x = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]
            x = torch.cat([x, res_x], dim=1)
            x = resnet(x, temb)
            if self.attentions is not None:
                x = self.attentions[i](x, encoder_hidden_states, seam=seam, layer_id=f"{block_id}.attn.{i}")
        if self.upsamplers is not None:
            for u in self.upsamplers:
                x = u(x, output_size=upsample_size)
        return x


class _UNetMidBlock(nn.Module):
    def __init__(
        self,
        ch: int,
        temb_ch: int,
        groups: int,
        norm_eps: float,
        has_attn: bool,
        heads: int,
        transformer_layers: int,
        cross_attention_dim: int,
        use_linear_projection: bool,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                ResnetBlock2D(ch, ch, temb_channels=temb_ch, groups=groups, eps=norm_eps),
                ResnetBlock2D(ch, ch, temb_channels=temb_ch, groups=groups, eps=norm_eps),
            ]
        )
        self.attentions = (
            nn.ModuleList(
                [_UNetSpatialTransformer(ch, heads, transformer_layers, cross_attention_dim, groups, use_linear_projection)]
            )
            if has_attn
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        seam: AtlasSeam,
    ) -> torch.Tensor:
        x = self.resnets[0](x, temb)
        if self.attentions is not None:
            x = self.attentions[0](x, encoder_hidden_states, seam=seam, layer_id="mid.attn.0")
        x = self.resnets[1](x, temb)
        return x


class AtomicUNet2D(nn.Module):
    """Unified declarative UNet covering SD1.5 and SDXL UNet2DConditionModel."""

    def __init__(
        self,
        sample_size: int | None = None,
        in_channels: int = 4,
        out_channels: int = 4,
        down_block_types: Sequence[str] = ("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"),
        mid_block_type: str | None = "UNetMidBlock2DCrossAttn",
        up_block_types: Sequence[str] = ("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
        block_out_channels: Sequence[int] = (320, 640, 1280, 1280),
        layers_per_block: int = 2,
        downsample_padding: int = 1,
        cross_attention_dim: int = 1280,
        attention_head_dim: int | Sequence[int] = 8,
        num_attention_heads: int | Sequence[int] | None = None,
        transformer_layers_per_block: int | Sequence[int] = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
        flip_sin_to_cos: bool = True,
        freq_shift: int = 0,
        use_linear_projection: bool = False,
        addition_embed_type: str | None = None,
        addition_time_embed_dim: int | None = None,
        projection_class_embeddings_input_dim: int | None = None,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        self.config = {
            "_class_name": "UNet2DConditionModel",
            "sample_size": sample_size,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "down_block_types": list(down_block_types),
            "mid_block_type": mid_block_type,
            "up_block_types": list(up_block_types),
            "block_out_channels": list(block_out_channels),
            "layers_per_block": layers_per_block,
            "downsample_padding": downsample_padding,
            "cross_attention_dim": cross_attention_dim,
            "attention_head_dim": list(attention_head_dim) if isinstance(attention_head_dim, (list, tuple)) else attention_head_dim,
            "num_attention_heads": list(num_attention_heads) if isinstance(num_attention_heads, (list, tuple)) else num_attention_heads,
            "transformer_layers_per_block": list(transformer_layers_per_block) if isinstance(transformer_layers_per_block, (list, tuple)) else transformer_layers_per_block,
            "norm_num_groups": norm_num_groups,
            "norm_eps": norm_eps,
            "flip_sin_to_cos": flip_sin_to_cos,
            "freq_shift": freq_shift,
            "use_linear_projection": use_linear_projection,
            "addition_embed_type": addition_embed_type,
            "addition_time_embed_dim": addition_time_embed_dim,
            "projection_class_embeddings_input_dim": projection_class_embeddings_input_dim,
        }
        self.seam: AtlasSeam = seam if seam is not None else DEFAULT_SEAM
        n_blocks = len(block_out_channels)
        head_spec = num_attention_heads if num_attention_heads is not None else attention_head_dim
        heads_list = [head_spec] * n_blocks if isinstance(head_spec, int) else list(head_spec)
        tl_list = (
            [transformer_layers_per_block] * n_blocks
            if isinstance(transformer_layers_per_block, int)
            else list(transformer_layers_per_block)
        )

        temb_dim = block_out_channels[0] * 4
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)
        self.time_embedding = _TimestepMLP(block_out_channels[0], temb_dim)
        if addition_embed_type == "text_time":
            if projection_class_embeddings_input_dim is None or addition_time_embed_dim is None:
                raise ValueError("SDXL text_time requires addition_time_embed_dim and projection_class_embeddings_input_dim.")
            self.add_embedding: nn.Module | None = _TimestepMLP(projection_class_embeddings_input_dim, temb_dim)
        else:
            self.add_embedding = None

        down_blocks = []
        out_ch = block_out_channels[0]
        for i, block_type in enumerate(down_block_types):
            in_ch = out_ch
            out_ch = block_out_channels[i]
            down_blocks.append(
                _UNetDownBlock(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    temb_ch=temb_dim,
                    num_layers=layers_per_block,
                    groups=norm_num_groups,
                    norm_eps=norm_eps,
                    has_attn=("CrossAttn" in block_type),
                    heads=heads_list[i],
                    transformer_layers=tl_list[i],
                    cross_attention_dim=cross_attention_dim,
                    use_linear_projection=use_linear_projection,
                    add_downsample=(i < n_blocks - 1),
                    downsample_padding=downsample_padding,
                )
            )
        self.down_blocks = nn.ModuleList(down_blocks)

        self.mid_block = _UNetMidBlock(
            ch=block_out_channels[-1],
            temb_ch=temb_dim,
            groups=norm_num_groups,
            norm_eps=norm_eps,
            has_attn=(mid_block_type == "UNetMidBlock2DCrossAttn"),
            heads=heads_list[-1],
            transformer_layers=tl_list[-1],
            cross_attention_dim=cross_attention_dim,
            use_linear_projection=use_linear_projection,
        )

        rev_ch = list(reversed(block_out_channels))
        rev_heads = list(reversed(heads_list))
        rev_tl = list(reversed(tl_list))
        up_blocks = []
        out_ch = rev_ch[0]
        for i, block_type in enumerate(up_block_types):
            prev_out_ch = out_ch
            out_ch = rev_ch[i]
            in_ch = rev_ch[min(i + 1, n_blocks - 1)]
            up_blocks.append(
                _UNetUpBlock(
                    in_ch=in_ch,
                    prev_out_ch=prev_out_ch,
                    out_ch=out_ch,
                    temb_ch=temb_dim,
                    num_layers=layers_per_block + 1,
                    groups=norm_num_groups,
                    norm_eps=norm_eps,
                    has_attn=("CrossAttn" in block_type),
                    heads=rev_heads[i],
                    transformer_layers=rev_tl[i],
                    cross_attention_dim=cross_attention_dim,
                    use_linear_projection=use_linear_projection,
                    add_upsample=(i < n_blocks - 1),
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.conv_norm_out = nn.GroupNorm(norm_num_groups, block_out_channels[0], eps=norm_eps)
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | float | int,
        encoder_hidden_states: torch.Tensor,
        added_cond_kwargs: dict[str, torch.Tensor] | None = None,
        return_dict: bool = True,
    ) -> ModelOutput | tuple[torch.Tensor]:
        if not isinstance(timestep, torch.Tensor):
            timesteps = torch.tensor([timestep], dtype=torch.long, device=sample.device)
        elif timestep.ndim == 0:
            timesteps = timestep[None].to(sample.device)
        else:
            timesteps = timestep.to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])

        t_proj = sinusoidal_timestep_embedding(
            timesteps,
            self.config["block_out_channels"][0],
            flip_sin_to_cos=self.config["flip_sin_to_cos"],
            downscale_freq_shift=float(self.config["freq_shift"]),
        ).to(dtype=sample.dtype)
        emb = self.time_embedding(t_proj)

        if self.config["addition_embed_type"] == "text_time" and self.add_embedding is not None:
            if added_cond_kwargs is None or "text_embeds" not in added_cond_kwargs or "time_ids" not in added_cond_kwargs:
                raise ValueError("SDXL UNet requires added_cond_kwargs with 'text_embeds' and 'time_ids'.")
            text_embeds = added_cond_kwargs["text_embeds"]
            time_ids = added_cond_kwargs["time_ids"]
            time_embeds = sinusoidal_timestep_embedding(
                time_ids.flatten(),
                int(self.config["addition_time_embed_dim"]),
                flip_sin_to_cos=True,
                downscale_freq_shift=0.0,
            ).to(dtype=text_embeds.dtype)
            time_embeds = time_embeds.reshape(text_embeds.shape[0], -1)
            emb = emb + self.add_embedding(torch.cat([text_embeds, time_embeds], dim=-1).to(emb.dtype))

        emb = self.seam.apply("post_timestep_embed", emb, model="AtomicUNet2D")

        x = self.conv_in(sample)
        down_res: tuple[torch.Tensor, ...] = (x,)
        for idx, down_blk in enumerate(self.down_blocks):
            x, res = down_blk(x, emb, encoder_hidden_states, self.seam, f"down.{idx}")
            x = self.seam.apply("post_block", x, model="AtomicUNet2D", block=f"down.{idx}")
            down_res = down_res + res

        x = self.mid_block(x, emb, encoder_hidden_states, self.seam)
        x = self.seam.apply("post_block", x, model="AtomicUNet2D", block="mid")

        for idx, up_blk in enumerate(self.up_blocks):
            n_res = len(up_blk.resnets)
            res_slice = down_res[-n_res:]
            down_res = down_res[:-n_res]
            upsample_size = down_res[-1].shape[2:] if idx < len(self.up_blocks) - 1 else None
            x = up_blk(x, res_slice, emb, encoder_hidden_states, upsample_size, self.seam, f"up.{idx}")
            x = self.seam.apply("post_block", x, model="AtomicUNet2D", block=f"up.{idx}")

        x = self.conv_out(F.silu(self.conv_norm_out(x)))
        return ModelOutput(sample=x) if return_dict else (x,)


# ---------------------------------------------------------------------------
# 3. AtomicDiT (DiTTransformer2DModel)
# ---------------------------------------------------------------------------


class _PatchEmbed(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
        pos_embed_max_size: int | None = None,
        interpolation_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.height = height // patch_size
        self.width = width // patch_size
        self.base_size = height // patch_size
        self.interpolation_scale = interpolation_scale
        self.pos_embed_max_size = pos_embed_max_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        grid = pos_embed_max_size if pos_embed_max_size is not None else (self.height, self.width)
        pe = get_2d_sincos_pos_embed(
            embed_dim=embed_dim,
            grid_size=grid,
            interpolation_scale=interpolation_scale,
            base_size=self.base_size,
        ).float().unsqueeze(0)
        self.register_buffer("pos_embed", pe, persistent=bool(pos_embed_max_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_in, w_in = x.shape[-2], x.shape[-1]
        h_p, w_p = h_in // self.patch_size, w_in // self.patch_size
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        if self.pos_embed_max_size is not None:
            m = self.pos_embed_max_size
            top, left = (m - h_p) // 2, (m - w_p) // 2
            pe = self.pos_embed.reshape(1, m, m, -1)[:, top : top + h_p, left : left + w_p, :].reshape(1, -1, tokens.shape[-1])
        elif h_p != self.height or w_p != self.width:
            pe = get_2d_sincos_pos_embed(
                embed_dim=tokens.shape[-1],
                grid_size=(h_p, w_p),
                interpolation_scale=self.interpolation_scale,
                base_size=self.base_size,
                device=x.device,
            ).float().unsqueeze(0)
        else:
            pe = self.pos_embed
        return (tokens + pe).to(tokens.dtype)


class _DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, num_embeds_ada_norm: int) -> None:
        super().__init__()
        self.norm1 = _AdaLayerNormZero(dim, num_embeddings=num_embeds_ada_norm)
        self.attn1 = _SelfOrCrossAttention(dim, heads=heads, qkv_bias=True, out_bias=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = _FeedForward(dim, mult=4, activation="gelu-approximate")

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: torch.Tensor,
        seam: AtlasSeam,
        layer_id: str,
    ) -> torch.Tensor:
        norm_x, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(x, timestep=timestep, class_labels=class_labels)
        attn_out = self.attn1(norm_x, seam=seam, layer_id=f"{layer_id}.attn1")
        x = x + gate_msa.unsqueeze(1) * attn_out
        mlp_in = adaln_zero_modulate(x, shift_mlp, scale_mlp, norm=self.norm3)
        x = x + gate_mlp.unsqueeze(1) * self.ff(mlp_in)
        return x


class AtomicDiT(nn.Module):
    """Unified DiTTransformer2DModel (Peebles & Xie 2022) with fp32 parity."""

    def __init__(
        self,
        num_attention_heads: int = 16,
        attention_head_dim: int = 72,
        in_channels: int = 4,
        out_channels: int | None = None,
        num_layers: int = 28,
        sample_size: int = 32,
        patch_size: int = 2,
        num_embeds_ada_norm: int = 1000,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        inner_dim = num_attention_heads * attention_head_dim
        out_ch = in_channels if out_channels is None else out_channels
        self.patch_size = patch_size
        self.out_channels = out_ch
        self.config = {
            "_class_name": "DiTTransformer2DModel",
            "num_attention_heads": num_attention_heads,
            "attention_head_dim": attention_head_dim,
            "in_channels": in_channels,
            "out_channels": out_ch,
            "num_layers": num_layers,
            "sample_size": sample_size,
            "patch_size": patch_size,
            "num_embeds_ada_norm": num_embeds_ada_norm,
        }
        self.seam: AtlasSeam = seam if seam is not None else DEFAULT_SEAM
        self.pos_embed = _PatchEmbed(sample_size, sample_size, patch_size, in_channels, inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [_DiTBlock(inner_dim, num_attention_heads, num_embeds_ada_norm) for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(inner_dim, 2 * inner_dim)
        self.proj_out_2 = nn.Linear(inner_dim, patch_size * patch_size * out_ch)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: torch.Tensor,
        return_dict: bool = True,
    ) -> ModelOutput | tuple[torch.Tensor]:
        x = self.pos_embed(hidden_states)
        for idx, blk in enumerate(self.transformer_blocks):
            x = blk(x, timestep, class_labels, self.seam, f"dit.{idx}")
            x = self.seam.apply("post_block", x, model="AtomicDiT", block=idx)
        assert self.transformer_blocks[0].norm1.emb is not None
        cond = self.transformer_blocks[0].norm1.emb(timestep, class_labels, hidden_dtype=x.dtype)
        cond = self.seam.apply("post_timestep_embed", cond, model="AtomicDiT")
        shift, scale = self.proj_out_1(F.silu(cond)).chunk(2, dim=1)
        x = adaln_zero_modulate(x, shift, scale, norm=self.norm_out)
        x = self.proj_out_2(x)
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(-1, h, w, self.patch_size, self.patch_size, self.out_channels)
        out = torch.einsum("nhwpqc->nchpwq", x).reshape(-1, self.out_channels, h * self.patch_size, w * self.patch_size)
        return ModelOutput(sample=out) if return_dict else (out,)


# ---------------------------------------------------------------------------
# 4. AtomicMMDiT (Unified SD3Transformer2DModel + FluxTransformer2DModel)
# ---------------------------------------------------------------------------


class _JointAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        context_pre_only: bool = False,
        use_qk_rmsnorm: bool = False,
        joint_concat_order: str = "hidden_first",
        is_single_stream: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.context_pre_only = context_pre_only
        self.joint_concat_order = joint_concat_order
        self.is_single_stream = is_single_stream
        head_dim = dim // heads
        self.norm_q = _RMSNorm(head_dim, eps=1e-6) if use_qk_rmsnorm else None
        self.norm_k = _RMSNorm(head_dim, eps=1e-6) if use_qk_rmsnorm else None
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        if not is_single_stream:
            self.norm_added_q = _RMSNorm(head_dim, eps=1e-6) if use_qk_rmsnorm else None
            self.norm_added_k = _RMSNorm(head_dim, eps=1e-6) if use_qk_rmsnorm else None
            self.add_q_proj = nn.Linear(dim, dim, bias=True)
            self.add_k_proj = nn.Linear(dim, dim, bias=True)
            self.add_v_proj = nn.Linear(dim, dim, bias=True)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True), nn.Identity()])
            self.to_add_out = None if context_pre_only else nn.Linear(dim, dim, bias=True)
        else:
            self.norm_added_q = None
            self.norm_added_k = None
            self.add_q_proj = None
            self.add_k_proj = None
            self.add_v_proj = None
            self.to_out = None
            self.to_add_out = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        seam: AtlasSeam | None = None,
        layer_id: str = "",
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.is_single_stream or encoder_hidden_states is None:
            out = cross_and_joint_attention(
                self.to_q(hidden_states),
                self.to_k(hidden_states),
                self.to_v(hidden_states),
                heads=self.heads,
                norm_q=self.norm_q,
                norm_k=self.norm_k,
                rotary_emb=rotary_emb,
                seam=seam,
                layer_id=layer_id,
            )
            assert isinstance(out, torch.Tensor)
            return out

        assert self.add_q_proj is not None and self.add_k_proj is not None and self.add_v_proj is not None
        res = cross_and_joint_attention(
            self.to_q(hidden_states),
            self.to_k(hidden_states),
            self.to_v(hidden_states),
            heads=self.heads,
            encoder_query=self.add_q_proj(encoder_hidden_states),
            encoder_key=self.add_k_proj(encoder_hidden_states),
            encoder_value=self.add_v_proj(encoder_hidden_states),
            norm_q=self.norm_q,
            norm_k=self.norm_k,
            norm_added_q=self.norm_added_q,
            norm_added_k=self.norm_added_k,
            rotary_emb=rotary_emb,
            joint_concat_order=self.joint_concat_order,
            seam=seam,
            layer_id=layer_id,
        )
        assert isinstance(res, tuple) and self.to_out is not None
        h_out, c_out = res
        h_out = self.to_out[0](h_out)
        if not self.context_pre_only and self.to_add_out is not None:
            c_out = self.to_add_out(c_out)
        return h_out, c_out


class _DualStreamMMDiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        context_pre_only: bool,
        use_qk_rmsnorm: bool,
        joint_concat_order: str,
    ) -> None:
        super().__init__()
        self.context_pre_only = context_pre_only
        self.norm1 = _AdaLayerNormZero(dim)
        self.norm1_context: nn.Module = _AdaLayerNormContinuous(dim, dim, eps=1e-6) if context_pre_only else _AdaLayerNormZero(dim)
        self.attn = _JointAttention(
            dim=dim,
            heads=heads,
            context_pre_only=context_pre_only,
            use_qk_rmsnorm=use_qk_rmsnorm,
            joint_concat_order=joint_concat_order,
            is_single_stream=False,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = _FeedForward(dim, mult=4, activation="gelu-approximate")
        if not context_pre_only:
            self.norm2_context: nn.Module | None = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_context: nn.Module | None = _FeedForward(dim, mult=4, activation="gelu-approximate")
        else:
            self.norm2_context = None
            self.ff_context = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        seam: AtlasSeam,
        layer_id: str,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        norm_h, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=temb)
        if self.context_pre_only:
            norm_c = self.norm1_context(encoder_hidden_states, temb)
            c_gate_msa = c_shift_mlp = c_scale_mlp = c_gate_mlp = None
        else:
            norm_c, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(encoder_hidden_states, emb=temb)

        attn_h, attn_c = self.attn(norm_h, norm_c, rotary_emb=rotary_emb, seam=seam, layer_id=f"{layer_id}.attn")
        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_h
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * self.ff(
            adaln_zero_modulate(hidden_states, shift_mlp, scale_mlp, norm=self.norm2)
        )

        if self.context_pre_only:
            return None, hidden_states
        assert c_gate_msa is not None and c_shift_mlp is not None and c_scale_mlp is not None and c_gate_mlp is not None
        assert self.norm2_context is not None and self.ff_context is not None
        encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * attn_c
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * self.ff_context(
            adaln_zero_modulate(encoder_hidden_states, c_shift_mlp, c_scale_mlp, norm=self.norm2_context)
        )
        return encoder_hidden_states, hidden_states


class _SingleStreamFluxBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.norm = _AdaLayerNormZeroSingle(dim)
        self.proj_mlp = nn.Linear(dim, mlp_dim, bias=True)
        self.proj_out = nn.Linear(dim + mlp_dim, dim, bias=True)
        self.attn = _JointAttention(dim=dim, heads=heads, use_qk_rmsnorm=True, is_single_stream=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        seam: AtlasSeam,
        layer_id: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        txt_len = encoder_hidden_states.shape[1]
        x = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        residual = x
        norm_x, gate = self.norm(x, emb=temb)
        mlp_h = F.gelu(self.proj_mlp(norm_x), approximate="tanh")
        attn_h = self.attn(norm_x, rotary_emb=rotary_emb, seam=seam, layer_id=f"{layer_id}.attn")
        assert isinstance(attn_h, torch.Tensor)
        x = residual + gate.unsqueeze(1) * self.proj_out(torch.cat([attn_h, mlp_h], dim=2))
        return x[:, :txt_len], x[:, txt_len:]


class AtomicMMDiT(nn.Module):
    """Unified MMDiT substrate covering both SD3 (variant='sd3') and Flux (variant='flux')."""

    def __init__(
        self,
        variant: str = "sd3",
        sample_size: int = 128,
        patch_size: int = 2,
        in_channels: int = 16,
        out_channels: int | None = None,
        num_layers: int = 18,
        num_single_layers: int = 0,
        attention_head_dim: int = 64,
        num_attention_heads: int = 18,
        joint_attention_dim: int = 4096,
        caption_projection_dim: int | None = None,
        pooled_projection_dim: int = 2048,
        pos_embed_max_size: int = 96,
        guidance_embeds: bool = False,
        axes_dims_rope: Sequence[int] = (16, 56, 56),
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        if variant not in ("sd3", "flux"):
            raise ValueError(f"Unsupported AtomicMMDiT variant={variant!r}; expected 'sd3' or 'flux'.")
        self.variant = variant
        self.patch_size = patch_size
        inner_dim = num_attention_heads * attention_head_dim
        self.out_channels = in_channels if out_channels is None else out_channels
        self.axes_dims_rope = tuple(axes_dims_rope)
        self.seam: AtlasSeam = seam if seam is not None else DEFAULT_SEAM
        self.config = {
            "_class_name": "SD3Transformer2DModel" if variant == "sd3" else "FluxTransformer2DModel",
            "variant": variant,
            "sample_size": sample_size,
            "patch_size": patch_size,
            "in_channels": in_channels,
            "out_channels": self.out_channels,
            "num_layers": num_layers,
            "num_single_layers": num_single_layers,
            "attention_head_dim": attention_head_dim,
            "num_attention_heads": num_attention_heads,
            "joint_attention_dim": joint_attention_dim,
            "caption_projection_dim": caption_projection_dim if caption_projection_dim is not None else inner_dim,
            "pooled_projection_dim": pooled_projection_dim,
            "pos_embed_max_size": pos_embed_max_size,
            "guidance_embeds": guidance_embeds,
            "axes_dims_rope": list(axes_dims_rope),
        }

        if variant == "sd3":
            self.pos_embed: nn.Module | None = _PatchEmbed(
                sample_size, sample_size, patch_size, in_channels, inner_dim, pos_embed_max_size=pos_embed_max_size
            )
            self.x_embedder: nn.Module | None = None
            self.time_text_embed = _CombinedTimestepTextEmbeddings(inner_dim, pooled_projection_dim, with_guidance=False)
            self.context_embedder = nn.Linear(joint_attention_dim, self.config["caption_projection_dim"])
            self.transformer_blocks = nn.ModuleList(
                [
                    _DualStreamMMDiTBlock(
                        dim=inner_dim,
                        heads=num_attention_heads,
                        context_pre_only=(i == num_layers - 1),
                        use_qk_rmsnorm=False,
                        joint_concat_order="hidden_first",
                    )
                    for i in range(num_layers)
                ]
            )
            self.single_transformer_blocks: nn.ModuleList | None = None
            self.norm_out = _AdaLayerNormContinuous(inner_dim, inner_dim, eps=1e-6)
            self.proj_out = nn.Linear(inner_dim, patch_size * patch_size * self.out_channels, bias=True)
        else:
            self.pos_embed = None
            self.time_text_embed = _CombinedTimestepTextEmbeddings(inner_dim, pooled_projection_dim, with_guidance=guidance_embeds)
            self.context_embedder = nn.Linear(joint_attention_dim, inner_dim)
            self.x_embedder = nn.Linear(in_channels, inner_dim)
            self.transformer_blocks = nn.ModuleList(
                [
                    _DualStreamMMDiTBlock(
                        dim=inner_dim,
                        heads=num_attention_heads,
                        context_pre_only=False,
                        use_qk_rmsnorm=True,
                        joint_concat_order="context_first",
                    )
                    for _ in range(num_layers)
                ]
            )
            self.single_transformer_blocks = nn.ModuleList(
                [_SingleStreamFluxBlock(inner_dim, num_attention_heads) for _ in range(num_single_layers)]
            )
            self.norm_out = _AdaLayerNormContinuous(inner_dim, inner_dim, eps=1e-6)
            self.proj_out = nn.Linear(inner_dim, patch_size * patch_size * self.out_channels, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        guidance: torch.Tensor | None = None,
        txt_ids: torch.Tensor | None = None,
        img_ids: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> ModelOutput | tuple[torch.Tensor]:
        if self.variant == "sd3":
            assert self.pos_embed is not None
            h_in, w_in = hidden_states.shape[-2], hidden_states.shape[-1]
            x = self.pos_embed(hidden_states)
            temb = self.time_text_embed(timestep, pooled_projections)
            temb = self.seam.apply("post_timestep_embed", temb, model="AtomicMMDiT:sd3")
            ctx: torch.Tensor | None = self.context_embedder(encoder_hidden_states)
            for idx, blk in enumerate(self.transformer_blocks):
                assert ctx is not None
                ctx, x = blk(x, ctx, temb, rotary_emb=None, seam=self.seam, layer_id=f"sd3.{idx}")
                x = self.seam.apply("post_block", x, model="AtomicMMDiT:sd3", block=idx)
            x = self.proj_out(self.norm_out(x, temb))
            hp, wp = h_in // self.patch_size, w_in // self.patch_size
            x = x.reshape(x.shape[0], hp, wp, self.patch_size, self.patch_size, self.out_channels)
            out = torch.einsum("nhwpqc->nchpwq", x).reshape(x.shape[0], self.out_channels, hp * self.patch_size, wp * self.patch_size)
            return ModelOutput(sample=out) if return_dict else (out,)

        assert self.x_embedder is not None and self.single_transformer_blocks is not None
        x = self.x_embedder(hidden_states)
        t_scaled = timestep.to(x.dtype) * 1000.0
        g_scaled = guidance.to(x.dtype) * 1000.0 if guidance is not None else None
        temb = self.time_text_embed(t_scaled, pooled_projections, guidance=g_scaled)
        temb = self.seam.apply("post_timestep_embed", temb, model="AtomicMMDiT:flux")
        ctx_f = self.context_embedder(encoder_hidden_states)

        if txt_ids is None or img_ids is None:
            raise ValueError("Flux forward requires `txt_ids` and `img_ids` coordinate tensors.")
        t_ids = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
        i_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
        rotary_emb = axial_nd_rope(torch.cat((t_ids, i_ids), dim=0), self.axes_dims_rope, theta=10000.0)

        for idx, blk in enumerate(self.transformer_blocks):
            ctx_next, x = blk(x, ctx_f, temb, rotary_emb=rotary_emb, seam=self.seam, layer_id=f"flux.dual.{idx}")
            assert ctx_next is not None
            ctx_f = ctx_next
            x = self.seam.apply("post_block", x, model="AtomicMMDiT:flux", block=f"dual.{idx}")

        for idx, sblk in enumerate(self.single_transformer_blocks):
            ctx_f, x = sblk(x, ctx_f, temb, rotary_emb=rotary_emb, seam=self.seam, layer_id=f"flux.single.{idx}")
            x = self.seam.apply("post_block", x, model="AtomicMMDiT:flux", block=f"single.{idx}")

        out = self.proj_out(self.norm_out(x, temb))
        return ModelOutput(sample=out) if return_dict else (out,)
