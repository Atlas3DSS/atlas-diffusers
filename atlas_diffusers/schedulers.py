"""Unified diffusion & flow-matching schedulers.

Implements DDIM (Song et al. 2020), Euler Discrete (Karras et al. 2022),
DPM-Solver / DPM-Solver++ Multistep (Lu et al. 2022), and Flow-Matching Euler
Discrete (Lipman et al. 2022) sharing one canonical schedule helper set and
the default-OFF ``AtlasSeam`` ``scheduler_step_residual`` hook point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .seam import DEFAULT_SEAM, AtlasSeam


@dataclass
class SchedulerOutput:
    """Lightweight scheduler step output supporting both attribute and tuple access."""

    prev_sample: torch.Tensor
    pred_original_sample: torch.Tensor | None = None

    def __getitem__(self, idx: int) -> torch.Tensor | None:
        if idx == 0:
            return self.prev_sample
        if idx == 1:
            return self.pred_original_sample
        raise IndexError(idx)


def _betas_for_alpha_bar(
    num_diffusion_timesteps: int,
    max_beta: float = 0.999,
) -> torch.Tensor:
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        alpha_t1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_t2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2) ** 2
        betas.append(min(1 - alpha_t2 / alpha_t1, max_beta))
    return torch.tensor(betas, dtype=torch.float32)


def _rescale_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = alphas_cumprod.sqrt()
    a0 = alphas_bar_sqrt[0].clone()
    aT = alphas_bar_sqrt[-1].clone()
    alphas_bar_sqrt = alphas_bar_sqrt - aT
    alphas_bar_sqrt = alphas_bar_sqrt * a0 / (a0 - aT)
    alphas_bar = alphas_bar_sqrt**2
    alphas = alphas_bar[1:] / alphas_bar[:-1]
    alphas = torch.cat([alphas_bar[0:1], alphas])
    return 1.0 - alphas


def _build_betas(
    num_train_timesteps: int,
    beta_start: float,
    beta_end: float,
    beta_schedule: str,
    trained_betas: Sequence[float] | np.ndarray | None = None,
    rescale_betas_zero_snr: bool = False,
) -> torch.Tensor:
    if trained_betas is not None:
        betas = torch.tensor(trained_betas, dtype=torch.float32)
    elif beta_schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
    elif beta_schedule == "scaled_linear":
        betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=torch.float32) ** 2
    elif beta_schedule == "squaredcos_cap_v2":
        betas = _betas_for_alpha_bar(num_train_timesteps)
    else:
        raise NotImplementedError(f"beta_schedule={beta_schedule!r} is not supported.")
    if rescale_betas_zero_snr:
        betas = _rescale_zero_terminal_snr(betas)
    return betas


def _convert_to_karras(in_sigmas: np.ndarray, num_inference_steps: int, rho: float = 7.0) -> np.ndarray:
    sigma_min = float(in_sigmas[-1])
    sigma_max = float(in_sigmas[0])
    ramp = np.linspace(0, 1, num_inference_steps)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    return (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho


def _sigma_to_t(sigma: float, log_sigmas: np.ndarray) -> float:
    log_sigma = np.log(np.maximum(sigma, 1e-10))
    dists = log_sigma - log_sigmas[:, np.newaxis]
    low_idx = int(np.cumsum((dists >= 0), axis=0).argmax(axis=0).clip(max=log_sigmas.shape[0] - 2).item())
    high_idx = low_idx + 1
    low = log_sigmas[low_idx]
    high = log_sigmas[high_idx]
    w = np.clip((low - log_sigma) / (low - high), 0, 1)
    return float((1 - w) * low_idx + w * high_idx)


def _randn_like(
    shape: tuple[int, ...],
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if generator is not None and generator.device.type == "cpu" and device.type != "cpu":
        return torch.randn(shape, generator=generator, device="cpu", dtype=dtype).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


class _BaseScheduler:
    """Shared config container and Toggle-OFF=0.0 Atlas seam support."""

    def __init__(self, config: dict[str, Any], seam: AtlasSeam | None = None) -> None:
        self.config = dict(config)
        self.seam: AtlasSeam = seam if seam is not None else DEFAULT_SEAM
        self.timesteps: torch.Tensor = torch.tensor([], dtype=torch.int64)
        self.num_inference_steps: int | None = None

    @property
    def init_noise_sigma(self) -> float:
        return 1.0

    def scale_model_input(self, sample: torch.Tensor, timestep: int | float | torch.Tensor | None = None) -> torch.Tensor:
        return sample

    def _apply_step_hook(self, prev_sample: torch.Tensor, timestep: Any) -> torch.Tensor:
        return self.seam.apply(
            "scheduler_step_residual",
            prev_sample,
            scheduler=type(self).__name__,
            timestep=timestep,
        )


class DDIMScheduler(_BaseScheduler):
    """DDIM scheduler (Song et al. 2020) with fp32 parity against diffusers."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        trained_betas: Sequence[float] | np.ndarray | None = None,
        clip_sample: bool = True,
        set_alpha_to_one: bool = True,
        steps_offset: int = 0,
        prediction_type: str = "epsilon",
        clip_sample_range: float = 1.0,
        timestep_spacing: str = "leading",
        rescale_betas_zero_snr: bool = False,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(
            {
                "num_train_timesteps": num_train_timesteps,
                "beta_start": beta_start,
                "beta_end": beta_end,
                "beta_schedule": beta_schedule,
                "clip_sample": clip_sample,
                "set_alpha_to_one": set_alpha_to_one,
                "steps_offset": steps_offset,
                "prediction_type": prediction_type,
                "clip_sample_range": clip_sample_range,
                "timestep_spacing": timestep_spacing,
                "rescale_betas_zero_snr": rescale_betas_zero_snr,
            },
            seam=seam,
        )
        self.betas = _build_betas(
            num_train_timesteps, beta_start, beta_end, beta_schedule, trained_betas, rescale_betas_zero_snr
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.final_alpha_cumprod = torch.tensor(1.0) if set_alpha_to_one else self.alphas_cumprod[0]
        self.timesteps = torch.from_numpy(np.arange(0, num_train_timesteps)[::-1].copy().astype(np.int64))

    def set_timesteps(self, num_inference_steps: int, device: str | torch.device | None = None) -> None:
        num_train = self.config["num_train_timesteps"]
        if num_inference_steps > num_train:
            raise ValueError(f"num_inference_steps ({num_inference_steps}) > num_train_timesteps ({num_train}).")
        self.num_inference_steps = num_inference_steps
        spacing = self.config["timestep_spacing"]
        if spacing == "linspace":
            ts = np.linspace(0, num_train - 1, num_inference_steps).round()[::-1].copy().astype(np.int64)
        elif spacing == "leading":
            step_ratio = num_train // num_inference_steps
            ts = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
            ts += self.config["steps_offset"]
        elif spacing == "trailing":
            step_ratio = num_train / num_inference_steps
            ts = np.round(np.arange(num_train, 0, -step_ratio)).astype(np.int64) - 1
        else:
            raise ValueError(f"Unsupported timestep_spacing={spacing!r}")
        self.timesteps = torch.from_numpy(ts).to(device)

    def _get_variance(self, timestep: int, prev_timestep: int) -> torch.Tensor:
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        return (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | torch.Tensor,
        sample: torch.Tensor,
        eta: float = 0.0,
        use_clipped_model_output: bool = False,
        generator: torch.Generator | None = None,
        variance_noise: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> SchedulerOutput | tuple[torch.Tensor, torch.Tensor]:
        if self.num_inference_steps is None:
            raise ValueError("Call set_timesteps before step().")
        t_int = int(timestep.item()) if isinstance(timestep, torch.Tensor) else int(timestep)
        prev_t = t_int - self.config["num_train_timesteps"] // self.num_inference_steps

        alpha_prod_t = self.alphas_cumprod[t_int]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        pred_type = self.config["prediction_type"]
        if pred_type == "epsilon":
            pred_x0 = (sample - beta_prod_t**0.5 * model_output) / alpha_prod_t**0.5
            pred_eps = model_output
        elif pred_type == "sample":
            pred_x0 = model_output
            pred_eps = (sample - alpha_prod_t**0.5 * pred_x0) / beta_prod_t**0.5
        elif pred_type == "v_prediction":
            pred_x0 = (alpha_prod_t**0.5) * sample - (beta_prod_t**0.5) * model_output
            pred_eps = (alpha_prod_t**0.5) * model_output + (beta_prod_t**0.5) * sample
        else:
            raise ValueError(f"Unsupported prediction_type={pred_type!r}")

        if self.config["clip_sample"]:
            r = self.config["clip_sample_range"]
            pred_x0 = pred_x0.clamp(-r, r)

        variance = self._get_variance(t_int, prev_t)
        std_dev_t = eta * variance**0.5
        if use_clipped_model_output:
            pred_eps = (sample - alpha_prod_t**0.5 * pred_x0) / beta_prod_t**0.5

        pred_dir = (1 - alpha_prod_t_prev - std_dev_t**2) ** 0.5 * pred_eps
        prev_sample = alpha_prod_t_prev**0.5 * pred_x0 + pred_dir

        if eta > 0:
            if variance_noise is None:
                variance_noise = _randn_like(model_output.shape, generator, model_output.device, model_output.dtype)
            prev_sample = prev_sample + std_dev_t * variance_noise

        prev_sample = self._apply_step_hook(prev_sample, t_int)
        if not return_dict:
            return (prev_sample, pred_x0)
        return SchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_x0)


class EulerDiscreteScheduler(_BaseScheduler):
    """Euler Discrete scheduler (Karras et al. 2022) with fp32 parity against diffusers."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        trained_betas: Sequence[float] | np.ndarray | None = None,
        prediction_type: str = "epsilon",
        interpolation_type: str = "linear",
        use_karras_sigmas: bool = False,
        timestep_spacing: str = "linspace",
        timestep_type: str = "discrete",
        steps_offset: int = 0,
        rescale_betas_zero_snr: bool = False,
        final_sigmas_type: str = "zero",
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(
            {
                "num_train_timesteps": num_train_timesteps,
                "beta_start": beta_start,
                "beta_end": beta_end,
                "beta_schedule": beta_schedule,
                "prediction_type": prediction_type,
                "interpolation_type": interpolation_type,
                "use_karras_sigmas": bool(use_karras_sigmas),
                "timestep_spacing": timestep_spacing,
                "timestep_type": timestep_type,
                "steps_offset": steps_offset,
                "rescale_betas_zero_snr": rescale_betas_zero_snr,
                "final_sigmas_type": final_sigmas_type,
            },
            seam=seam,
        )
        self.betas = _build_betas(
            num_train_timesteps, beta_start, beta_end, beta_schedule, trained_betas, rescale_betas_zero_snr
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        sigmas = np.array(((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5)
        sigmas = np.concatenate([sigmas[::-1], [0.0]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas)
        self.timesteps = torch.from_numpy(np.linspace(0, num_train_timesteps - 1, num_train_timesteps, dtype=np.float32)[::-1].copy())
        self._step_index: int | None = None

    @property
    def init_noise_sigma(self) -> float:
        max_sigma = float(self.sigmas.max().item())
        if self.config["timestep_spacing"] in ("linspace", "trailing"):
            return max_sigma
        return (max_sigma**2 + 1.0) ** 0.5

    def _init_step_index(self, timestep: float | torch.Tensor) -> None:
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else torch.tensor(timestep, device=self.timesteps.device)
        idx = (self.timesteps == t).nonzero()
        self._step_index = int(idx[0].item()) if len(idx) > 0 else 0

    def scale_model_input(self, sample: torch.Tensor, timestep: float | torch.Tensor | None = None) -> torch.Tensor:
        if self._step_index is None:
            self._init_step_index(timestep if timestep is not None else self.timesteps[0])
        sigma = self.sigmas[self._step_index]
        return sample / ((sigma**2 + 1) ** 0.5)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        timesteps: Sequence[float] | None = None,
        sigmas: Sequence[float] | None = None,
    ) -> None:
        num_train = self.config["num_train_timesteps"]
        if num_inference_steps is None:
            num_inference_steps = len(timesteps) if timesteps is not None else len(sigmas) - 1  # type: ignore[arg-type]
        self.num_inference_steps = num_inference_steps

        base_sigmas = np.array(((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5)
        log_sigmas = np.log(base_sigmas)

        if sigmas is not None:
            sig_arr = np.array(sigmas, dtype=np.float32)
            ts_arr = np.array([_sigma_to_t(float(s), log_sigmas) for s in sig_arr[:-1]], dtype=np.float32)
        else:
            if timesteps is not None:
                ts_arr = np.array(timesteps, dtype=np.float32)
            else:
                spacing = self.config["timestep_spacing"]
                if spacing == "linspace":
                    ts_arr = np.linspace(0, num_train - 1, num_inference_steps, dtype=np.float32)[::-1].copy()
                elif spacing == "leading":
                    step_ratio = num_train // num_inference_steps
                    ts_arr = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.float32)
                    ts_arr += self.config["steps_offset"]
                elif spacing == "trailing":
                    step_ratio = num_train / num_inference_steps
                    ts_arr = np.arange(num_train, 0, -step_ratio).round().copy().astype(np.float32) - 1
                else:
                    raise ValueError(f"Unsupported timestep_spacing={spacing!r}")

            if self.config["interpolation_type"] == "linear":
                sig_arr = np.interp(ts_arr, np.arange(0, len(base_sigmas)), base_sigmas)
            elif self.config["interpolation_type"] == "log_linear":
                sig_arr = torch.linspace(np.log(base_sigmas[-1]), np.log(base_sigmas[0]), num_inference_steps + 1).exp().numpy()
            else:
                raise ValueError(f"Unsupported interpolation_type={self.config['interpolation_type']!r}")

            if self.config["use_karras_sigmas"]:
                sig_arr = _convert_to_karras(sig_arr, num_inference_steps)
                ts_arr = np.array([_sigma_to_t(float(s), log_sigmas) for s in sig_arr], dtype=np.float32)

            sigma_last = (
                float(((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]) ** 0.5)
                if self.config["final_sigmas_type"] == "sigma_min"
                else 0.0
            )
            sig_arr = np.concatenate([sig_arr, [sigma_last]]).astype(np.float32)

        sig_tensor = torch.from_numpy(sig_arr).to(dtype=torch.float32, device=device)
        if self.config["timestep_type"] == "continuous" and self.config["prediction_type"] == "v_prediction":
            self.timesteps = torch.tensor([0.25 * float(s.log()) for s in sig_tensor[:-1]], device=device)
        else:
            self.timesteps = torch.from_numpy(ts_arr.astype(np.float32)).to(device=device)
        self.sigmas = sig_tensor.to("cpu")
        self._step_index = None

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> SchedulerOutput | tuple[torch.Tensor, torch.Tensor]:
        if self._step_index is None:
            self._init_step_index(timestep)
        sample_f32 = sample.to(torch.float32)
        sigma = self.sigmas[self._step_index]
        gamma = min(s_churn / (len(self.sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigma <= s_tmax else 0.0
        sigma_hat = sigma * (gamma + 1)

        if gamma > 0:
            noise = _randn_like(model_output.shape, generator, model_output.device, model_output.dtype)
            sample_f32 = sample_f32 + (noise * s_noise) * (sigma_hat**2 - sigma**2) ** 0.5

        pred_type = self.config["prediction_type"]
        if pred_type in ("original_sample", "sample"):
            pred_x0 = model_output
        elif pred_type == "epsilon":
            pred_x0 = sample_f32 - sigma_hat * model_output
        elif pred_type == "v_prediction":
            pred_x0 = model_output * (-sigma / (sigma**2 + 1) ** 0.5) + (sample_f32 / (sigma**2 + 1))
        else:
            raise ValueError(f"Unsupported prediction_type={pred_type!r}")

        derivative = (sample_f32 - pred_x0) / sigma_hat
        dt = self.sigmas[self._step_index + 1] - sigma_hat
        prev_sample = (sample_f32 + derivative * dt).to(model_output.dtype)
        self._step_index += 1

        prev_sample = self._apply_step_hook(prev_sample, timestep)
        if not return_dict:
            return (prev_sample, pred_x0)
        return SchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_x0)


class DPMSolverMultistepScheduler(_BaseScheduler):
    """DPM-Solver / DPM-Solver++ Multistep scheduler (Lu et al. 2022)."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        trained_betas: Sequence[float] | np.ndarray | None = None,
        solver_order: int = 2,
        prediction_type: str = "epsilon",
        algorithm_type: str = "dpmsolver++",
        solver_type: str = "midpoint",
        lower_order_final: bool = True,
        euler_at_final: bool = False,
        use_karras_sigmas: bool = False,
        use_flow_sigmas: bool = False,
        flow_shift: float = 1.0,
        final_sigmas_type: str = "zero",
        lambda_min_clipped: float = -float("inf"),
        timestep_spacing: str = "linspace",
        steps_offset: int = 0,
        rescale_betas_zero_snr: bool = False,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(
            {
                "num_train_timesteps": num_train_timesteps,
                "beta_start": beta_start,
                "beta_end": beta_end,
                "beta_schedule": beta_schedule,
                "solver_order": solver_order,
                "prediction_type": prediction_type,
                "algorithm_type": algorithm_type,
                "solver_type": solver_type,
                "lower_order_final": lower_order_final,
                "euler_at_final": euler_at_final,
                "use_karras_sigmas": use_karras_sigmas,
                "use_flow_sigmas": use_flow_sigmas,
                "flow_shift": flow_shift,
                "final_sigmas_type": final_sigmas_type,
                "lambda_min_clipped": lambda_min_clipped,
                "timestep_spacing": timestep_spacing,
                "steps_offset": steps_offset,
                "rescale_betas_zero_snr": rescale_betas_zero_snr,
            },
            seam=seam,
        )
        self.betas = _build_betas(
            num_train_timesteps, beta_start, beta_end, beta_schedule, trained_betas, rescale_betas_zero_snr
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_t = torch.sqrt(self.alphas_cumprod)
        self.sigma_t = torch.sqrt(1 - self.alphas_cumprod)
        self.lambda_t = torch.log(self.alpha_t) - torch.log(self.sigma_t)
        self.sigmas = ((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5
        self.model_outputs: list[torch.Tensor | None] = [None] * solver_order
        self.lower_order_nums = 0
        self._step_index: int | None = None

    def _sigma_to_alpha_sigma_t(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config["use_flow_sigmas"]:
            return 1.0 - sigma, sigma
        alpha_t = 1.0 / ((sigma**2 + 1) ** 0.5)
        sigma_t = sigma * alpha_t
        return alpha_t, sigma_t

    def _init_step_index(self, timestep: int | torch.Tensor) -> None:
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else torch.tensor(timestep, device=self.timesteps.device)
        idx = (self.timesteps == t).nonzero()
        self._step_index = int(idx[0].item()) if len(idx) > 0 else 0

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        timesteps: Sequence[int] | None = None,
    ) -> None:
        num_train = self.config["num_train_timesteps"]
        if timesteps is not None:
            ts = np.array(timesteps, dtype=np.int64)
            num_inference_steps = len(ts)
        else:
            assert num_inference_steps is not None
            clipped_idx = torch.searchsorted(torch.flip(self.lambda_t, [0]), self.config["lambda_min_clipped"])
            last_timestep = int((num_train - clipped_idx).item())
            spacing = self.config["timestep_spacing"]
            if spacing == "linspace":
                ts = np.linspace(0, last_timestep - 1, num_inference_steps + 1).round()[::-1][:-1].copy().astype(np.int64)
            elif spacing == "leading":
                step_ratio = last_timestep // (num_inference_steps + 1)
                ts = (np.arange(0, num_inference_steps + 1) * step_ratio).round()[::-1][:-1].copy().astype(np.int64)
                ts += self.config["steps_offset"]
            elif spacing == "trailing":
                step_ratio = num_train / num_inference_steps
                ts = np.arange(last_timestep, 0, -step_ratio).round().copy().astype(np.int64) - 1
            else:
                raise ValueError(f"Unsupported timestep_spacing={spacing!r}")

        base_sigmas = np.array(((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5)
        log_sigmas = np.log(base_sigmas)
        if self.config["use_karras_sigmas"]:
            sig = _convert_to_karras(np.flip(base_sigmas).copy(), num_inference_steps)
            ts = np.array([_sigma_to_t(float(s), log_sigmas) for s in sig])
            if self.config["beta_schedule"] != "squaredcos_cap_v2":
                ts = ts.round()
        elif self.config["use_flow_sigmas"]:
            alphas = np.linspace(1, 1 / num_train, num_inference_steps + 1)
            sig = 1.0 - alphas
            shift = self.config["flow_shift"]
            sig = np.flip(shift * sig / (1 + (shift - 1) * sig))[:-1].copy()
            ts = (sig * num_train).copy()
        else:
            sig = np.interp(ts, np.arange(0, len(base_sigmas)), base_sigmas)

        sigma_last = (
            float(((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]) ** 0.5)
            if self.config["final_sigmas_type"] == "sigma_min"
            else 0.0
        )
        sig = np.concatenate([sig, [sigma_last]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sig).to("cpu")
        self.timesteps = torch.from_numpy(ts).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(ts)
        self.model_outputs = [None] * self.config["solver_order"]
        self.lower_order_nums = 0
        self._step_index = None

    def convert_model_output(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None
        alg = self.config["algorithm_type"]
        pred = self.config["prediction_type"]
        sigma = self.sigmas[self._step_index]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma)

        if alg in ("dpmsolver++", "sde-dpmsolver++"):
            if pred == "epsilon":
                return (sample - sigma_t * model_output) / alpha_t
            if pred == "sample":
                return model_output
            if pred == "v_prediction":
                return alpha_t * sample - sigma_t * model_output
            if pred == "flow_prediction":
                return sample - sigma * model_output
        elif alg in ("dpmsolver", "sde-dpmsolver"):
            if pred == "epsilon":
                return model_output
            if pred == "sample":
                return (sample - alpha_t * model_output) / sigma_t
            if pred == "v_prediction":
                return alpha_t * model_output + sigma_t * sample
        raise ValueError(f"Unsupported algorithm_type={alg!r} / prediction_type={pred!r}")

    def _first_order(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index + 1])
        alpha_s, sigma_s = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index])
        h = (torch.log(alpha_t) - torch.log(sigma_t)) - (torch.log(alpha_s) - torch.log(sigma_s))
        if self.config["algorithm_type"] == "dpmsolver++":
            return (sigma_t / sigma_s) * sample - (alpha_t * (torch.exp(-h) - 1.0)) * model_output
        return (alpha_t / alpha_s) * sample - (sigma_t * (torch.exp(h) - 1.0)) * model_output

    def _second_order(self, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index + 1])
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index])
        alpha_s1, sigma_s1 = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index - 1])
        lam_t = torch.log(alpha_t) - torch.log(sigma_t)
        lam_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        lam_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
        m0, m1 = self.model_outputs[-1], self.model_outputs[-2]
        assert m0 is not None and m1 is not None
        h, h0 = lam_t - lam_s0, lam_s0 - lam_s1
        r0 = h0 / h
        d0, d1 = m0, (1.0 / r0) * (m0 - m1)
        alg = self.config["algorithm_type"]
        stype = self.config["solver_type"]
        if alg == "dpmsolver++":
            if stype == "midpoint":
                return (
                    (sigma_t / sigma_s0) * sample
                    - (alpha_t * (torch.exp(-h) - 1.0)) * d0
                    - 0.5 * (alpha_t * (torch.exp(-h) - 1.0)) * d1
                )
            return (
                (sigma_t / sigma_s0) * sample
                - (alpha_t * (torch.exp(-h) - 1.0)) * d0
                + (alpha_t * ((torch.exp(-h) - 1.0) / h + 1.0)) * d1
            )
        if stype == "midpoint":
            return (
                (alpha_t / alpha_s0) * sample
                - (sigma_t * (torch.exp(h) - 1.0)) * d0
                - 0.5 * (sigma_t * (torch.exp(h) - 1.0)) * d1
            )
        return (
            (alpha_t / alpha_s0) * sample
            - (sigma_t * (torch.exp(h) - 1.0)) * d0
            - (sigma_t * ((torch.exp(h) - 1.0) / h - 1.0)) * d1
        )

    def _third_order(self, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index + 1])
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index])
        alpha_s1, sigma_s1 = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index - 1])
        alpha_s2, sigma_s2 = self._sigma_to_alpha_sigma_t(self.sigmas[self._step_index - 2])
        lam_t = torch.log(alpha_t) - torch.log(sigma_t)
        lam_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        lam_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
        lam_s2 = torch.log(alpha_s2) - torch.log(sigma_s2)
        m0, m1, m2 = self.model_outputs[-1], self.model_outputs[-2], self.model_outputs[-3]
        assert m0 is not None and m1 is not None and m2 is not None
        h, h0, h1 = lam_t - lam_s0, lam_s0 - lam_s1, lam_s1 - lam_s2
        r0, r1 = h0 / h, h1 / h
        d0 = m0
        d1_0 = (1.0 / r0) * (m0 - m1)
        d1_1 = (1.0 / r1) * (m1 - m2)
        d1 = d1_0 + (r0 / (r0 + r1)) * (d1_0 - d1_1)
        d2 = (1.0 / (r0 + r1)) * (d1_0 - d1_1)
        if self.config["algorithm_type"] == "dpmsolver++":
            return (
                (sigma_t / sigma_s0) * sample
                - (alpha_t * (torch.exp(-h) - 1.0)) * d0
                + (alpha_t * ((torch.exp(-h) - 1.0) / h + 1.0)) * d1
                - (alpha_t * ((torch.exp(-h) - 1.0 + h) / h**2 - 0.5)) * d2
            )
        return (
            (alpha_t / alpha_s0) * sample
            - (sigma_t * (torch.exp(h) - 1.0)) * d0
            - (sigma_t * ((torch.exp(h) - 1.0) / h - 1.0)) * d1
            - (sigma_t * ((torch.exp(h) - 1.0 - h) / h**2 - 0.5)) * d2
        )

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | torch.Tensor,
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> SchedulerOutput | tuple[torch.Tensor]:
        if self.num_inference_steps is None:
            raise ValueError("Call set_timesteps before step().")
        if self._step_index is None:
            self._init_step_index(timestep)
        assert self._step_index is not None

        n = len(self.timesteps)
        lower_order_final = (self._step_index == n - 1) and (
            self.config["euler_at_final"]
            or (self.config["lower_order_final"] and n < 15)
            or self.config["final_sigmas_type"] == "zero"
        )
        lower_order_second = (self._step_index == n - 2) and self.config["lower_order_final"] and n < 15

        converted = self.convert_model_output(model_output, sample=sample)
        for i in range(self.config["solver_order"] - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
        self.model_outputs[-1] = converted

        sample_f32 = sample.to(torch.float32)
        if self.config["solver_order"] == 1 or self.lower_order_nums < 1 or lower_order_final:
            prev_sample = self._first_order(converted, sample_f32)
        elif self.config["solver_order"] == 2 or self.lower_order_nums < 2 or lower_order_second:
            prev_sample = self._second_order(sample_f32)
        else:
            prev_sample = self._third_order(sample_f32)

        if self.lower_order_nums < self.config["solver_order"]:
            self.lower_order_nums += 1

        prev_sample = prev_sample.to(model_output.dtype)
        self._step_index += 1
        prev_sample = self._apply_step_hook(prev_sample, timestep)
        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)


class FlowMatchEulerDiscreteScheduler(_BaseScheduler):
    """Flow-Matching Euler Discrete scheduler (Lipman et al. 2022; SD3 / Flux)."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_dynamic_shifting: bool = False,
        base_shift: float | None = 0.5,
        max_shift: float | None = 1.15,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 4096,
        invert_sigmas: bool = False,
        shift_terminal: float | None = None,
        use_karras_sigmas: bool = False,
        time_shift_type: str = "exponential",
        stochastic_sampling: bool = False,
        seam: AtlasSeam | None = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(
            {
                "num_train_timesteps": num_train_timesteps,
                "shift": shift,
                "use_dynamic_shifting": use_dynamic_shifting,
                "base_shift": base_shift,
                "max_shift": max_shift,
                "base_image_seq_len": base_image_seq_len,
                "max_image_seq_len": max_image_seq_len,
                "invert_sigmas": invert_sigmas,
                "shift_terminal": shift_terminal,
                "use_karras_sigmas": use_karras_sigmas,
                "time_shift_type": time_shift_type,
                "stochastic_sampling": stochastic_sampling,
            },
            seam=seam,
        )
        ts = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        sigmas = ts / num_train_timesteps
        if not use_dynamic_shifting:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = torch.from_numpy(sigmas * num_train_timesteps)
        self.sigmas = torch.from_numpy(sigmas)
        self.sigma_min = float(self.sigmas[-1].item())
        self.sigma_max = float(self.sigmas[0].item())
        self._step_index: int | None = None

    def _time_shift(self, mu: float, sigma: float, t: np.ndarray) -> np.ndarray:
        if self.config["time_shift_type"] == "exponential":
            return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)
        return mu / (mu + (1 / t - 1) ** sigma)

    def _init_step_index(self, timestep: float | torch.Tensor) -> None:
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else torch.tensor(timestep, device=self.timesteps.device)
        idx = (self.timesteps == t).nonzero()
        self._step_index = int(idx[0].item()) if len(idx) > 0 else 0

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: Sequence[float] | None = None,
        mu: float | None = None,
        timesteps: Sequence[float] | None = None,
    ) -> None:
        if self.config["use_dynamic_shifting"] and mu is None:
            raise ValueError("`mu` must be passed when `use_dynamic_shifting=True`.")
        if num_inference_steps is None:
            num_inference_steps = len(sigmas) if sigmas is not None else len(timesteps)  # type: ignore[arg-type]
        self.num_inference_steps = num_inference_steps

        num_train = self.config["num_train_timesteps"]
        is_ts_provided = timesteps is not None
        ts_arr = np.array(timesteps, dtype=np.float32) if is_ts_provided else None

        if sigmas is None:
            if ts_arr is None:
                ts_arr = np.linspace(self.sigma_max * num_train, self.sigma_min * num_train, num_inference_steps)
            sig_arr = ts_arr / num_train
        else:
            sig_arr = np.array(sigmas, dtype=np.float32)

        if self.config["use_dynamic_shifting"]:
            assert mu is not None
            sig_arr = self._time_shift(mu, 1.0, sig_arr)
        else:
            shift = self.config["shift"]
            sig_arr = shift * sig_arr / (1 + (shift - 1) * sig_arr)

        if self.config["shift_terminal"]:
            one_minus_z = 1 - sig_arr
            scale_factor = one_minus_z[-1] / (1 - self.config["shift_terminal"])
            sig_arr = 1 - (one_minus_z / scale_factor)

        if self.config["use_karras_sigmas"]:
            sig_arr = _convert_to_karras(sig_arr, num_inference_steps)

        sig_tensor = torch.from_numpy(sig_arr).to(dtype=torch.float32, device=device)
        if not is_ts_provided:
            ts_tensor = sig_tensor * num_train
        else:
            assert ts_arr is not None
            ts_tensor = torch.from_numpy(ts_arr).to(dtype=torch.float32, device=device)

        if self.config["invert_sigmas"]:
            sig_tensor = 1.0 - sig_tensor
            ts_tensor = sig_tensor * num_train
            sig_tensor = torch.cat([sig_tensor, torch.ones(1, device=sig_tensor.device)])
        else:
            sig_tensor = torch.cat([sig_tensor, torch.zeros(1, device=sig_tensor.device)])

        self.timesteps = ts_tensor
        self.sigmas = sig_tensor
        self._step_index = None

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> SchedulerOutput | tuple[torch.Tensor]:
        if self._step_index is None:
            self._init_step_index(timestep)
        assert self._step_index is not None
        sample_f32 = sample.to(torch.float32)
        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]
        dt = sigma_next - sigma

        if self.config["stochastic_sampling"]:
            x0 = sample_f32 - sigma * model_output
            noise = _randn_like(sample_f32.shape, generator, sample_f32.device, sample_f32.dtype)
            prev_sample = (1.0 - sigma_next) * x0 + sigma_next * noise
        else:
            prev_sample = sample_f32 + dt * model_output

        self._step_index += 1
        prev_sample = prev_sample.to(model_output.dtype)
        prev_sample = self._apply_step_hook(prev_sample, timestep)
        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)
