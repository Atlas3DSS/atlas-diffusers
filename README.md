# atlas-diffusers

`atlas-diffusers` is a from-zero, Apache-2.0, zero-pickle diffusion substrate targeting Hugging Face `diffusers` (`config.json` + `*.safetensors`) with measured float32 differential parity against pinned `diffusers 0.39.0.dev0` and one default-OFF (`Toggle-OFF == 0.0`) universal Atlas extension seam.

Built under the **Thank -> Break -> Remake -> Cite First Finder** workflow: credit upstream maintainers and earliest paper originators ([ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)), deduplicate repeated helper code into one canonical primitive layer, and verify every included model and scheduler family against live upstream reference tensors.

## Architecture (`T0 -> T1 -> T2`)

- **T0 Declarative Registry** (`atlas_diffusers/specs/registry.json`): Data-driven architecture and scheduler routing table mapping Hugging Face `_class_name` values to unified substrates instead of per-pipeline file copies.
- **T1 Canonical Primitives** (`atlas_diffusers/primitives.py`): Single canonical implementations of `retrieve_timesteps` (138 copies in `diffusers 0.39.0.dev0`), `prepare_extra_step_kwargs` (112 copies), `retrieve_latents` (104 copies), `sinusoidal_timestep_embedding`, `get_2d_sincos_pos_embed`, `group_norm_silu_resnet_block`, `adaln_zero_modulate`, `adaln_continuous_modulate`, `cross_and_joint_attention` (PyTorch SDPA), `axial_nd_rope`, and `safe_safetensors_loader`.
- **T2 Minimal Core** (`atlas_diffusers/schedulers.py`, `atlas_diffusers/models.py`, `atlas_diffusers/bridge.py`, `atlas_diffusers/platonic_scheduler.py`, `atlas_diffusers/multimodal_bridge.py`): Four verified base schedulers, four unified model classes covering six denoiser/VAE architectures, direct `from_pretrained(dir)` + `from_hf_model(hf_obj)` bridges, `AtlasPlatonicScheduler` (4-state causal adaptive scheduler wrapper with default `enabled=False`), a zero-HF `atlas-transformers -> atlas-diffusers` multimodal bridge (`run_multimodal_latent_pipeline`), and lazy multimodal serving hooks (`vllm_omni`, `sglang_diffusion`, `openai_images`).
- **Universal Atlas Extension Seam** (`atlas_diffusers/seam.py`): Single hook registry (`post_timestep_embed`, `attn_kv_cache`, `post_block`, `scheduler_step_residual`, `vae_latent`) with `enabled=False` by default (`Toggle-OFF == 0.0` bit-exact identity). Supports attaching Atlas Molt, Bolt, Verified Ledger (T0), N-Gram/Trie caches (T1), Language Falsification Generator (LFG), Ternary kernels, Plato's Key (Stanford Hazy Research), and Visual Diphthongs across all supported models from one hook interface.

## Measured `t=0` vs `t=2` Delta

All measurements are recorded verbatim in [evidence/parity_and_delta_receipt.json](evidence/parity_and_delta_receipt.json).

- **Hardware**: `AMD Ryzen 9 5900XT 16-Core Processor` (`x86_64`, 32 logical cores), `62.69 GiB` host RAM, `Linux 6.8.0-149-generic`
- **Runtime**: Python `3.12.3`, PyTorch `2.13.0+cu130`, `diffusers 0.39.0.dev0` oracle, CPU `float32`

| Metric | `diffusers 0.39.0.dev0` (`t=0`) | `atlas-diffusers 0.1.0` (`t=2`) | Ratio / Delta |
| --- | ---: | ---: | ---: |
| Package `.py` files | 942 | 8 | 117.75x fewer |
| Package raw LOC | 534,908 | 3,827 | 139.77x reduction |
| Exact duplicate functions (`ast_sieve`) | 2,843 | 0 | `t2_exact_dup_functions = 0` (`t1_alpha_dup = 0`) |
| Cold import (package-only, no `torch`) | 3,079.13 ms | 11.97 ms | 257.32x faster |
| Peak RSS (package-only) | 660.13 MB | 15.25 MB | 43.29x lower |
| Cold import (with `torch` + model/scheduler) | 3,079.13 ms | 1,045.46 ms | 2.95x faster |
| Peak RSS (with `torch` + model/scheduler) | 660.13 MB | 499.68 MB | 1.32x lower |
| `pickle` / `torch.load` / `eval` / `exec` calls | Legacy paths present | 0 | Strictly zero-pickle |

`import atlas_diffusers` uses PEP 562 lazy attribute loading (`__getattr__`) and never imports `torch`, `numpy`, or `diffusers` at package import time. Both package-only and with-torch cold-import timings are reported transparently.

### Per-Component CPU Float32 Forward Latency (`t=0` vs `t=2`)

Median wall-clock latency over 15 runs after 3 warmups (`torch.no_grad`, single-process CPU `float32`, tiny-config parity workloads; see [evidence/parity_and_delta_receipt.json](evidence/parity_and_delta_receipt.json)):

| Component | Workload | `diffusers` (`t=0`, ms) | `atlas-diffusers` (`t=2`, ms) | `t0 / t2` Ratio |
| --- | --- | ---: | ---: | ---: |
| `scheduler_ddim` | 5-step loop `[2,4,8,8]` | 0.420 | 0.320 | 1.31x |
| `scheduler_euler` | 5-step loop `[2,4,8,8]` | 0.391 | 0.323 | 1.21x |
| `scheduler_dpm_solver` | 6-step loop `[2,4,8,8]` | 0.902 | 0.807 | 1.12x |
| `scheduler_flow_match_euler` | 5-step loop `[2,4,8,8]` | 0.144 | 0.111 | 1.30x |
| `autoencoder_kl_2d` | encode+decode `[2,3,16,16]` | 4.661 | 4.222 | 1.10x |
| `sd15_unet` | forward `[2,4,8,8]` | 6.166 | 5.236 | 1.18x |
| `sdxl_unet` | forward `[2,4,8,8]` | 7.217 | 5.777 | 1.25x |
| `dit_2d` | forward `[2,4,8,8]` | 1.130 | 0.955 | 1.18x |
| `sd3_mmdit` | forward `[2,4,8,8]` | 1.331 | 1.117 | 1.19x |
| `flux_mmdit` | forward `[2,9,8]` | 1.582 | 1.430 | 1.11x |

On small CPU configs, the modest `1.10x–1.31x` latency advantage comes from reduced Python dispatch overhead. At full 83.65M-parameter VAE scale (below), runtime is dominated by PyTorch Conv2d/SDPA kernels, yielding near-parity forward latency (`5,107.15 ms` vs `5,116.26 ms` on SD1.5 VAE; `5,069.69 ms` vs `4,975.30 ms` on SDXL VAE).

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

## Show, Not Tell: Live Pretrained & Multi-Step Denoising Demos

Executable demo script: [demos/run_diffusion_demos.py](demos/run_diffusion_demos.py) -> machine-readable receipt: [evidence/live_diffusion_demos.json](evidence/live_diffusion_demos.json). Checkpoints are resolved read-only from the local Hugging Face hub cache (`HF_HUB_CACHE` / `HF_HOME` / `~/.cache/huggingface/hub`) strictly via `.safetensors` (zero pickle).

### Demos 1 & 2 — Full Real Pretrained VAEs (`83.65M` params, `335 MB` `.safetensors`)

Side-by-side `encode -> latent -> decode` on a deterministic synthetic 256×256 geometric test pattern (`PIL`, CPU `float32`) against `diffusers.AutoencoderKL`, plus live `AtlasSeam` `vae_latent` hook round-trip:

| Demo | Checkpoint (`repo_id@rev`) | Params / Keys | `encode_max_abs_diff` | `decode_max_abs_diff` | PSNR vs HF / Recon PSNR | `diffusers` vs `atlas` (ms) | `AtlasSeam` OFF -> ON -> OFF |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Demo 1 (SD1.5 VAE) | `stabilityai/sd-vae-ft-mse@31f26fde` | 83,653,863 / 248 | `0.0` | `0.0` | `inf` (`0` u8 diff) / `29.15 dB` | `5,107.15` vs `5,116.26` | `0.0` -> `4.84e-01` (`rep=0.0`) -> `0.0` |
| Demo 2 (SDXL VAE) | `stabilityai/sdxl-vae@6f5909a7` | 83,653,863 / 248 | `0.0` | `0.0` | `inf` (`0` u8 diff) / `29.88 dB` | `5,069.69` vs `4,975.30` | `0.0` -> `6.80e-01` (`rep=0.0`) -> `0.0` |

`atlas_diffusers.from_pretrained` transparently remaps pre-0.17 Hugging Face VAE attention keys (`query`/`key`/`value`/`proj_attn` -> `to_q`/`to_k`/`to_v`/`to_out.0`) while enforcing `strict=True` state-dict loading.

### Demo 3 — 5-Step Chained Denoising Matrix (All 5 Denoiser Families + All 4 Schedulers + 1 Shared `AtlasSeam`)

Full 5-step chained trajectory (`x_T -> ... -> x_0` via `retrieve_timesteps` + denoiser forward + scheduler `step()`) on seeded tiny-config `float32` weights with pass criterion `final_x0_max_abs_diff <= 1e-4` and one shared `AtlasSeam` instance (`post_block` + `scheduler_step_residual`) attached across every loop:

| Loop (5 steps) | `final_x0_max_abs_diff` | `diffusers` (ms) | `atlas-diffusers` (ms) | Shared `AtlasSeam` OFF / ON / Restored | Status |
| --- | ---: | ---: | ---: | --- | --- |
| SD1.5 UNet + `DDIMScheduler` | `0.0` | 23.903 | 19.766 | `0.0` / `2.00e-01` (`rep=0.0`) / `0.0` | PASS |
| SDXL UNet + `EulerDiscreteScheduler` | `0.0` | 31.599 | 25.522 | `0.0` / `2.45e-01` (`rep=0.0`) / `0.0` | PASS |
| DiT + `DPMSolverMultistepScheduler` | `2.48e-05` | 6.188 | 5.268 | `0.0` / `3.73e-01` (`rep=0.0`) / `0.0` | PASS |
| SD3 MMDiT + `FlowMatchEulerDiscreteScheduler` | `0.0` | 6.541 | 5.304 | `0.0` / `1.57e-01` (`rep=0.0`) / `0.0` | PASS |
| Flux MMDiT + `FlowMatchEulerDiscreteScheduler` | `0.0` | 8.415 | 7.188 | `0.0` / `1.40e-01` (`rep=0.0`) / `0.0` | PASS |

### Demo 4 — `AtlasPlatonicScheduler` (4-State Adaptive Scheduler) + Zero-HF E2E Multimodal Bridge

Executable benchmark: [demos/bench_platonic_scheduler.py](demos/bench_platonic_scheduler.py) -> machine-readable receipt: [evidence/platonic_scheduler_benchmark.json](evidence/platonic_scheduler_benchmark.json).

`AtlasPlatonicScheduler` wraps any of the four verified base schedulers with a causal 4-state controller (`10_PROBABLY_GOOD`, `00+_MAYBE_GOOD`, `00-_LIKELY_NO_GOOD`, `01_NO_GOOD`), Smith (1981) 2-bit saturating hysteresis, Adams-Bashforth velocity extrapolation, and a T0 nogood recycle floor back to the exact wrapped base step. Default `enabled=False` produces bit-exact `0.0` diff (`torch.equal`) across all 4 schedulers and all 5 denoisers (`K1_TOGGLE_OFF_BIT_EXACT: PASS`).

On 20-step smooth + phase-transition latent trajectories decoded through real pretrained `stabilityai/sd-vae-ft-mse` (`[1, 4, 32, 32] -> [1, 3, 256, 256]`, `tau_good=0.08`, `tau_maybe=0.20`, `max_consecutive_skips=2`, `extrapolation_order=2`), compared against Naive Uniform Skip at the **exact same neural NFE count** (`K2_BEATS_UNIFORM_SKIP_AT_EQUAL_NFE: PASS`):

| Scheduler Family | NFE (vs 20 Oracle) | Platonic L2 vs Oracle | Uniform Skip L2 (Same NFE) | L2 Reduction | Platonic PSNR vs Oracle | Uniform PSNR (Same NFE) | Wall Speedup vs Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlowMatchEulerDiscreteScheduler` (`Flux`/`SD3` style) | `12 / 20` | `0.020333` | `2.596689` | `127.71x` | `75.75 dB` | `34.43 dB` (`+41.33 dB`) | `1.648x` |
| `DDIMScheduler` (`SD1.5` style) | `13 / 20` | `0.080001` | `0.552487` | `6.91x` | `66.08 dB` | `50.86 dB` (`+15.21 dB`) | `1.567x` |

- **Zero-HF E2E Multimodal Check (`K3_E2E_MULTIMODAL_ZERO_HF_IMPORTS: PASS`)**: `run_multimodal_latent_pipeline` pipes real pretrained `BAAI/bge-small-en-v1.5` (`atlas-transformers`, `[1, 13, 384]`) -> linear projection (`[1, 13, 32]`) -> `AtomicUNet2D` driven by `AtlasPlatonicScheduler` (`5/6` NFEs) -> real pretrained `stabilityai/sd-vae-ft-mse` -> finite `[1, 3, 256, 256]` RGB image with `transformers` and `diffusers` strictly absent from `sys.modules`.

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
python3 -B demos/run_diffusion_demos.py
python3 -B demos/bench_platonic_scheduler.py
sha256sum --strict -c SHA256SUMS.txt
```

## Scope, Limitations, and Honest Unknowns (`certifies_zero_unknowns: false`)

- `certifies_zero_unknowns: false`: real pretrained `float32` parity is verified on full 83.65M-param SD1.5 and SDXL VAEs (`evidence/live_diffusion_demos.json`), while denoiser parity (UNet/DiT/SD3/Flux) is verified on seeded tiny-config `float32` weights and `AtlasPlatonicScheduler` equal-NFE Pareto gains are measured on controlled 20-step smooth + phase-transition latent trajectories decoded with real `stabilityai/sd-vae-ft-mse` (`evidence/platonic_scheduler_benchmark.json`). Passing these checks does **not** certify zero unobserved differences at full production denoiser weight scale, across all `bfloat16`/`float16` CUDA kernels, or across arbitrary trained diffusion denoisers.
- **Unverified / planned architectures**: `WanTransformer3DModel` (`wan_video_dit`) is registered in `specs/registry.json` as `planned_unverified` and raises `NotImplementedError` in `v0.1.0`. It is intentionally excluded from `verified_families`.
- **Not included in `v0.1.0`**: bundled text encoders (use `atlas-transformers` via `run_multimodal_latent_pipeline`), ControlNet/IP-Adapter/LoRA runtime adapters, and 3D video VAEs.
- **Zero-pickle policy**: `.bin`, `.pt`, `.pth`, `.ckpt`, and `.pkl` checkpoints are explicitly rejected. Convert legacy weights to `.safetensors` before loading.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
