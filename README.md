# atlas-diffusers

`atlas-diffusers` is a from-zero, Apache-2.0, zero-pickle diffusion substrate targeting Hugging Face `diffusers` (`config.json` + `*.safetensors`) with measured float32 differential parity against pinned `diffusers 0.39.0.dev0` and one default-OFF (`Toggle-OFF == 0.0`) universal Atlas extension seam.

Built under the **Thank -> Break -> Remake -> Cite First Finder** workflow: credit upstream maintainers and earliest paper originators ([ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)), deduplicate repeated helper code into one canonical primitive layer, and verify every included model and scheduler family against live upstream reference tensors.

## Architecture (`T0 -> T1 -> T2`)

- **T0 Declarative Registry** (`atlas_diffusers/specs/registry.json`): Data-driven architecture and scheduler routing table mapping Hugging Face `_class_name` values to unified substrates instead of per-pipeline file copies.
- **T1 Canonical Primitives** (`atlas_diffusers/primitives.py`): Single canonical implementations of `retrieve_timesteps` (138 copies in `diffusers 0.39.0.dev0`), `prepare_extra_step_kwargs` (112 copies), `retrieve_latents` (104 copies), `sinusoidal_timestep_embedding`, `get_2d_sincos_pos_embed`, `group_norm_silu_resnet_block`, `adaln_zero_modulate`, `adaln_continuous_modulate`, `cross_and_joint_attention` (PyTorch SDPA), `axial_nd_rope`, and `safe_safetensors_loader`.
- **T2 Minimal Core** (`atlas_diffusers/schedulers.py`, `atlas_diffusers/models.py`, `atlas_diffusers/bridge.py`): Four schedulers, four unified model classes covering six denoiser/VAE architectures, direct `from_pretrained(dir)` + `from_hf_model(hf_obj)` bridges, and lazy multimodal serving hooks (`vllm_omni`, `sglang_diffusion`, `openai_images`).
- **Universal Atlas Extension Seam** (`atlas_diffusers/seam.py`): Single hook registry (`post_timestep_embed`, `attn_kv_cache`, `post_block`, `scheduler_step_residual`, `vae_latent`) with `enabled=False` by default (`Toggle-OFF == 0.0` bit-exact identity). Supports attaching Atlas Molt, Bolt, Verified Ledger (T0), N-Gram/Trie caches (T1), Language Falsification Generator (LFG), Ternary kernels, Plato's Key (Stanford Hazy Research), and Visual Diphthongs across all supported models from one hook interface.

## Measured `t=0` vs `t=2` Delta

All measurements are recorded verbatim in [evidence/parity_and_delta_receipt.json](evidence/parity_and_delta_receipt.json) (Python 3.12.3, PyTorch `2.13.0+cu130`, `diffusers 0.39.0.dev0` oracle, CPU float32).

| Metric | `diffusers 0.39.0.dev0` (`t=0`) | `atlas-diffusers 0.1.0` (`t=2`) | Ratio / Delta |
| --- | ---: | ---: | ---: |
| Package `.py` files | 942 | 6 | 157.0x fewer |
| Package raw LOC | 534,908 | 3,098 | 172.66x reduction |
| Cold import (package-only, no `torch`) | 3,079.13 ms | 11.60 ms | 265.44x faster |
| Peak RSS (package-only) | 660.13 MB | 15.25 MB | 43.29x lower |
| Cold import (with `torch` + model/scheduler) | 3,079.13 ms | 1,045.46 ms | 2.95x faster |
| Peak RSS (with `torch` + model/scheduler) | 660.13 MB | 499.68 MB | 1.32x lower |
| `pickle` / `torch.load` / `eval` / `exec` calls | Legacy paths present | 0 | Strictly zero-pickle |

`import atlas_diffusers` uses PEP 562 lazy attribute loading (`__getattr__`) and never imports `torch`, `numpy`, or `diffusers` at package import time. Both package-only and with-torch cold-import timings are reported transparently.

## Verified Float32 Differential Parity

Every family below was verified live against `diffusers 0.39.0.dev0` on identical random-init float32 weights (`strict=True` state-dict load) and identical inputs with pass criterion `max_abs_diff <= 1e-5`:

| Family | Upstream HF Class | Atlas Class | State-Dict Keys | Measured `max_abs_diff` (fp32) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `scheduler_ddim` | `DDIMScheduler` | `DDIMScheduler` | — | `0.0` (5 steps) | PASS |
| `scheduler_euler` | `EulerDiscreteScheduler` | `EulerDiscreteScheduler` | — | `0.0` (5 steps) | PASS |
| `scheduler_dpm_solver` | `DPMSolverMultistepScheduler` | `DPMSolverMultistepScheduler` | — | `0.0` (6 steps) | PASS |
| `scheduler_flow_match_euler` | `FlowMatchEulerDiscreteScheduler` | `FlowMatchEulerDiscreteScheduler` | — | `0.0` (5 steps) | PASS |
| `autoencoder_kl_2d` | `AutoencoderKL` | `AtomicAutoencoderKL` | 124 | `5.01e-06` (`5.36e-07` enc / `5.01e-06` dec) | PASS |
| `sd15_unet` | `UNet2DConditionModel` (SD1.5) | `AtomicUNet2D` | 208 | `0.0` | PASS |
| `sdxl_unet` | `UNet2DConditionModel` (SDXL) | `AtomicUNet2D` | 292 | `0.0` | PASS |
| `dit_2d` | `DiTTransformer2DModel` | `AtomicDiT` | 44 | `6.68e-06` | PASS |
| `sd3_mmdit` | `SD3Transformer2DModel` | `AtomicMMDiT(variant='sd3')` | 67 | `0.0` | PASS |
| `flux_mmdit` | `FluxTransformer2DModel` | `AtomicMMDiT(variant='flux')` | 66 | `0.0` | PASS |

Additional verified invariants:

- **Atlas Seam `Toggle-OFF`**: `max_abs_diff == 0.0` (bit-exact across `AtomicUNet2D` and `FlowMatchEulerDiscreteScheduler`).
- **Atlas Seam `Toggle-ON`**: deterministic repeat diff `0.0`, measured intervention delta `6.05e-02`.
- **`safetensors` disk round-trip**: `save_file` -> `from_pretrained(tmpdir)` on SD1.5 UNet achieves `max_abs_diff == 0.0`; legacy `.bin`/`.pt`/`.ckpt`/`.pkl` files raise `ValueError`.

## Quick Usage

```python
import atlas_diffusers as ad

# Zero-pickle directory load (config.json + *.safetensors)
unet = ad.from_pretrained("/path/to/unet_dir", device="cpu")

# Or direct in-memory conversion from an HF diffusers instance
# unet = ad.from_hf_model(hf_unet)

scheduler = ad.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
timesteps, num_steps = ad.retrieve_timesteps(scheduler, num_inference_steps=20)
```

## Running Verification

```bash
python3 -B -m unittest discover -s tests -v
sha256sum --strict -c SHA256SUMS.txt
```

## Scope, Limitations, and Honest Unknowns (`certifies_zero_unknowns: false`)

- `certifies_zero_unknowns: false`: passing tiny-config float32 parity and mechanical static checks does **not** certify zero unobserved differences at full production weight scale, across all `bfloat16`/`float16` CUDA kernels, or for unimplemented config flags.
- **Unverified / planned architectures**: `WanTransformer3DModel` (`wan_video_dit`) is registered in `specs/registry.json` as `planned_unverified` and raises `NotImplementedError` in `v0.1.0`. It is intentionally excluded from `verified_families`.
- **Not included in `v0.1.0`**: text encoders (CLIP/T5 — pair with `atlas-transformers`), ControlNet/IP-Adapter/LoRA runtime adapters, 3D video VAEs, and full end-to-end multi-component pipeline wrappers.
- **Zero-pickle policy**: `.bin`, `.pt`, `.pth`, `.ckpt`, and `.pkl` checkpoints are explicitly rejected. Convert legacy weights to `.safetensors` before loading.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
