"""AtlasPlatonicScheduler: 4-state adaptive diffusion & flow-matching scheduler.

Implements a causal 4-state Smart Splitter wrapper around any of the four
verified base schedulers (``DDIMScheduler``, ``EulerDiscreteScheduler``,
``DPMSolverMultistepScheduler``, ``FlowMatchEulerDiscreteScheduler``):

- ``10_PROBABLY_GOOD``: Relative velocity curvature ``<= tau_good`` (with
  Smith 1981 2-bit saturating hysteresis confirmation and bounded skip streak)
  -> skips the neural denoiser call via cached velocity (order 1) or
  Adams-Bashforth linear extrapolation (order 2).
- ``00+_MAYBE_GOOD``: ``tau_good < curvature <= tau_maybe`` -> standard neural
  denoiser evaluation + wrapped base scheduler step.
- ``00-_LIKELY_NO_GOOD``: ``curvature > tau_maybe`` (phase transition) ->
  resets skip streak and forces full neural evaluation with hysteresis
  re-confirmation before skipping may resume.
- ``01_NO_GOOD``: Non-finite residual/latent or norm blowup -> rejects the
  candidate step, restores scheduler internal state, records a T0 step-nogood
  entry, and recycles back to an exact finite wrapped base scheduler step.

Default configuration sets ``enabled=False`` (strict ``Toggle-OFF == 0.0``
bit-exact identity against the wrapped base scheduler).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import torch

from .primitives import retrieve_timesteps


class PlatonicStepState(str, Enum):
    """Four-valued causal step state (Belnap 1977 / Stallman & Sussman 1977 / Smith 1981)."""

    NO_GOOD = "01_NO_GOOD"
    LIKELY_NO_GOOD = "00-_LIKELY_NO_GOOD"
    MAYBE_GOOD = "00+_MAYBE_GOOD"
    PROBABLY_GOOD = "10_PROBABLY_GOOD"


@dataclass(frozen=True)
class PlatonicSchedulerConfig:
    """Configuration for ``AtlasPlatonicScheduler`` (default ``enabled=False``)."""

    enabled: bool = False
    tau_good: float = 0.08
    tau_maybe: float = 0.25
    max_consecutive_skips: int = 2
    norm_blowup_ratio: float = 3.0
    extrapolation_order: int = 2
    warmup_steps: int = 2
    always_eval_final_step: bool = True
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.tau_good < 0.0:
            raise ValueError(f"tau_good must be >= 0, got {self.tau_good}")
        if self.tau_maybe < self.tau_good:
            raise ValueError(f"tau_maybe ({self.tau_maybe}) must be >= tau_good ({self.tau_good})")
        if self.max_consecutive_skips < 0:
            raise ValueError(f"max_consecutive_skips must be >= 0, got {self.max_consecutive_skips}")
        if self.norm_blowup_ratio <= 1.0:
            raise ValueError(f"norm_blowup_ratio must be > 1.0, got {self.norm_blowup_ratio}")
        if self.extrapolation_order not in (1, 2):
            raise ValueError(f"extrapolation_order must be 1 or 2, got {self.extrapolation_order}")
        if self.warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {self.warmup_steps}")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}")


@dataclass
class PlatonicTrajectoryResult:
    """Full execution receipt for an ``AtlasPlatonicScheduler.run_trajectory`` call."""

    latents: torch.Tensor
    nfe_used: int
    steps_total: int
    skips: int
    nogood_recycles: int
    state_histogram: dict[str, int]
    step_curvatures: list[float | None]
    wall_ms: float
    step_states: list[str] = field(default_factory=list)
    nogood_ledger: list[dict[str, Any]] = field(default_factory=list)


def _extract_prev_sample(step_output: Any) -> torch.Tensor:
    if hasattr(step_output, "prev_sample"):
        return step_output.prev_sample
    return step_output[0]


def _relative_curvature(v_curr: torch.Tensor, v_prev: torch.Tensor, eps: float) -> float:
    diff_norm = float(torch.linalg.vector_norm((v_curr - v_prev).float()).item())
    curr_norm = float(torch.linalg.vector_norm(v_curr.float()).item())
    return diff_norm / (curr_norm + eps)


def _tensor_l2_norm(x: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(x.float()).item())


def _is_finite_tensor(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def _extrapolate_velocity(
    v_prev: torch.Tensor,
    v_prev2: torch.Tensor | None,
    *,
    t_curr: float,
    t_prev: float,
    t_prev2: float | None,
    step_curr: int,
    step_prev: int,
    step_prev2: int | None,
    order: int,
) -> torch.Tensor:
    """Compute cached (order 1) or Adams-Bashforth linear extrapolated (order 2) velocity."""
    if order == 1 or v_prev2 is None or t_prev2 is None or step_prev2 is None:
        return v_prev
    dt_prev = t_prev - t_prev2
    if abs(dt_prev) > 1e-12:
        ratio = (t_curr - t_prev) / dt_prev
    else:
        ratio = float(step_curr - step_prev) / float(max(step_prev - step_prev2, 1))
    return v_prev + (v_prev - v_prev2) * ratio


class AtlasPlatonicScheduler:
    """4-state causal adaptive wrapper around any atlas-diffusers base scheduler.

    When ``config.enabled`` is ``False`` (the default), ``run_trajectory`` calls
    ``denoiser_fn`` and ``base_scheduler.step`` verbatim with zero intermediate
    copies, casts, or arithmetic, guaranteeing bit-exact ``max_abs_diff == 0.0``
    against running ``base_scheduler`` directly.
    """

    def __init__(
        self,
        base_scheduler: Any,
        config: PlatonicSchedulerConfig | None = None,
    ) -> None:
        self.base_scheduler = base_scheduler
        self.config: PlatonicSchedulerConfig = config if config is not None else PlatonicSchedulerConfig()

    @property
    def timesteps(self) -> torch.Tensor:
        return self.base_scheduler.timesteps

    @property
    def init_noise_sigma(self) -> float:
        return float(getattr(self.base_scheduler, "init_noise_sigma", 1.0))

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: int | float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.base_scheduler.scale_model_input(sample, timestep)

    def _snapshot_scheduler_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        if hasattr(self.base_scheduler, "_step_index"):
            snap["_step_index"] = self.base_scheduler._step_index
        if hasattr(self.base_scheduler, "lower_order_nums"):
            snap["lower_order_nums"] = self.base_scheduler.lower_order_nums
        if hasattr(self.base_scheduler, "model_outputs"):
            snap["model_outputs"] = list(self.base_scheduler.model_outputs)
        return snap

    def _restore_scheduler_state(self, snap: dict[str, Any]) -> None:
        for key, value in snap.items():
            if key == "model_outputs":
                setattr(self.base_scheduler, key, list(value))
            else:
                setattr(self.base_scheduler, key, value)

    def _advance_hysteresis_belief(
        self,
        belief: PlatonicStepState,
        curvature: float,
        prev_curvature: float | None,
    ) -> PlatonicStepState:
        """Smith (1981) 2-bit 4-state saturating counter transition on measured curvature."""
        cfg = self.config
        if curvature > cfg.tau_maybe:
            return PlatonicStepState.LIKELY_NO_GOOD
        if curvature <= cfg.tau_good:
            # After NO_GOOD or LIKELY_NO_GOOD, require one confirming MAYBE_GOOD step
            # before re-enabling speculative skips.
            if belief in (PlatonicStepState.NO_GOOD, PlatonicStepState.LIKELY_NO_GOOD):
                return PlatonicStepState.MAYBE_GOOD
            # Causal acceleration guard: if curvature is rapidly rising toward a
            # phase transition, hold in MAYBE_GOOD to verify before skipping.
            if prev_curvature is not None and curvature > max(2.0 * prev_curvature, 0.25 * cfg.tau_good):
                return PlatonicStepState.MAYBE_GOOD
            return PlatonicStepState.PROBABLY_GOOD
        return PlatonicStepState.MAYBE_GOOD

    def _check_candidate_safety(
        self,
        candidate_latent: torch.Tensor,
        current_latent: torch.Tensor,
        velocity: torch.Tensor,
        reference_velocity: torch.Tensor | None,
        *,
        is_speculative: bool,
    ) -> str | None:
        """Return a T0 nogood reason string if the step is unsafe, else None."""
        if not _is_finite_tensor(velocity):
            return "non_finite_velocity"
        if not _is_finite_tensor(candidate_latent):
            return "non_finite_latent"

        cfg = self.config
        lat_norm_curr = max(_tensor_l2_norm(current_latent), 1.0)
        lat_norm_next = _tensor_l2_norm(candidate_latent)
        if lat_norm_next > cfg.norm_blowup_ratio * lat_norm_curr:
            return f"latent_norm_blowup:{lat_norm_next:.3f}/{lat_norm_curr:.3f}"

        if is_speculative and reference_velocity is not None:
            v_ref_norm = max(_tensor_l2_norm(reference_velocity), 1.0)
            v_norm = _tensor_l2_norm(velocity)
            if v_norm > cfg.norm_blowup_ratio * v_ref_norm:
                return f"extrapolated_velocity_blowup:{v_norm:.3f}/{v_ref_norm:.3f}"
        return None

    def run_trajectory(
        self,
        denoiser_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        latents: torch.Tensor,
        num_inference_steps: int,
        *,
        device: str | torch.device | None = None,
        timesteps: Sequence[int | float] | None = None,
        sigmas: Sequence[float] | None = None,
        step_kwargs: dict[str, Any] | None = None,
        set_timesteps_kwargs: dict[str, Any] | None = None,
        fallback_denoiser_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> PlatonicTrajectoryResult:
        """Execute a complete denoising trajectory through the wrapped base scheduler."""
        cfg = self.config
        extra_step = dict(step_kwargs) if step_kwargs else {}
        extra_ts = dict(set_timesteps_kwargs) if set_timesteps_kwargs else {}
        schedule, steps_total = retrieve_timesteps(
            self.base_scheduler,
            num_inference_steps=num_inference_steps,
            device=device,
            timesteps=timesteps,
            sigmas=sigmas,
            **extra_ts,
        )

        hist: dict[str, int] = {state.value: 0 for state in PlatonicStepState}
        step_states: list[str] = []
        step_curvatures: list[float | None] = []
        nogood_ledger: list[dict[str, Any]] = []

        t_start = time.perf_counter()

        # Strict Toggle-OFF == 0.0 bit-exact path.
        if not cfg.enabled:
            x = latents
            for t in schedule:
                v = denoiser_fn(x, t)
                x = _extract_prev_sample(self.base_scheduler.step(v, t, x, **extra_step))
                hist[PlatonicStepState.MAYBE_GOOD.value] += 1
                step_states.append(PlatonicStepState.MAYBE_GOOD.value)
                step_curvatures.append(None)
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            return PlatonicTrajectoryResult(
                latents=x,
                nfe_used=steps_total,
                steps_total=steps_total,
                skips=0,
                nogood_recycles=0,
                state_histogram=hist,
                step_curvatures=step_curvatures,
                wall_ms=wall_ms,
                step_states=step_states,
                nogood_ledger=nogood_ledger,
            )

        # Enabled 4-state causal Smart Splitter loop.
        x = latents
        nfe_used = 0
        skips = 0
        nogood_recycles = 0

        belief = PlatonicStepState.MAYBE_GOOD
        consecutive_skips = 0
        last_measured_curv: float | None = None

        v_prev_neural: torch.Tensor | None = None
        v_prev2_neural: torch.Tensor | None = None
        t_prev_neural: float = 0.0
        t_prev2_neural: float | None = None
        step_prev_neural: int = -1
        step_prev2_neural: int | None = None
        v_last_applied: torch.Tensor | None = None

        for step_idx, t in enumerate(schedule):
            t_scalar = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
            is_final_step = step_idx == steps_total - 1
            # Reserve multi-step skip bursts for deeply smooth regions (curv <= 0.5 * tau_good);
            # near the boundary, cap to a single skip to bound O((k*dt)^2) extrapolation error.
            allowed_skips = (
                cfg.max_consecutive_skips
                if (last_measured_curv is None or last_measured_curv <= 0.5 * cfg.tau_good)
                else min(1, cfg.max_consecutive_skips)
            )
            can_skip = (
                step_idx >= cfg.warmup_steps
                and belief == PlatonicStepState.PROBABLY_GOOD
                and consecutive_skips < allowed_skips
                and v_prev_neural is not None
                and not (cfg.always_eval_final_step and is_final_step)
            )

            snap = self._snapshot_scheduler_state()

            if can_skip:
                assert v_prev_neural is not None
                v_hat = _extrapolate_velocity(
                    v_prev_neural,
                    v_prev2_neural,
                    t_curr=t_scalar,
                    t_prev=t_prev_neural,
                    t_prev2=t_prev2_neural,
                    step_curr=step_idx,
                    step_prev=step_prev_neural,
                    step_prev2=step_prev2_neural,
                    order=cfg.extrapolation_order,
                )
                x_cand = _extract_prev_sample(self.base_scheduler.step(v_hat, t, x, **extra_step))
                reason = self._check_candidate_safety(
                    x_cand,
                    x,
                    v_hat,
                    v_prev_neural,
                    is_speculative=True,
                )
                if reason is None:
                    x = x_cand
                    v_last_applied = v_hat
                    skips += 1
                    consecutive_skips += 1
                    hist[PlatonicStepState.PROBABLY_GOOD.value] += 1
                    step_states.append(PlatonicStepState.PROBABLY_GOOD.value)
                    step_curvatures.append(None)
                    continue

                # 01_NO_GOOD Recycle Loop on speculative blowup/non-finite step.
                self._restore_scheduler_state(snap)
                nogood_recycles += 1
                consecutive_skips = 0
                nogood_ledger.append(
                    {"step": step_idx, "timestep": t_scalar, "phase": "speculative", "reason": reason}
                )
                v_exact = denoiser_fn(x, t)
                nfe_used += 1
                x_rec = _extract_prev_sample(self.base_scheduler.step(v_exact, t, x, **extra_step))
                rec_reason = self._check_candidate_safety(
                    x_rec,
                    x,
                    v_exact,
                    v_prev_neural,
                    is_speculative=False,
                )
                if rec_reason is not None:
                    self._restore_scheduler_state(snap)
                    v_exact = (
                        fallback_denoiser_fn(x, t)
                        if fallback_denoiser_fn is not None
                        else (v_prev_neural if v_prev_neural is not None else torch.zeros_like(x))
                    )
                    x_rec = _extract_prev_sample(self.base_scheduler.step(v_exact, t, x, **extra_step))
                x = x_rec
                curv = _relative_curvature(v_exact, v_last_applied, cfg.eps) if v_last_applied is not None else None
                v_prev2_neural, t_prev2_neural, step_prev2_neural = v_prev_neural, t_prev_neural, step_prev_neural
                v_prev_neural, t_prev_neural, step_prev_neural = v_exact, t_scalar, step_idx
                v_last_applied = v_exact
                belief = PlatonicStepState.LIKELY_NO_GOOD
                hist[PlatonicStepState.NO_GOOD.value] += 1
                step_states.append(PlatonicStepState.NO_GOOD.value)
                step_curvatures.append(curv)
                continue

            # Full neural evaluation step (warmup, grounding, MAYBE_GOOD, or LIKELY_NO_GOOD).
            v_curr = denoiser_fn(x, t)
            nfe_used += 1
            x_cand = _extract_prev_sample(self.base_scheduler.step(v_curr, t, x, **extra_step))
            reason = self._check_candidate_safety(
                x_cand,
                x,
                v_curr,
                v_prev_neural,
                is_speculative=False,
            )

            if reason is not None:
                # 01_NO_GOOD Recycle Loop on corrupted/exploding neural residual.
                self._restore_scheduler_state(snap)
                nogood_recycles += 1
                consecutive_skips = 0
                nogood_ledger.append(
                    {"step": step_idx, "timestep": t_scalar, "phase": "neural", "reason": reason}
                )
                if fallback_denoiser_fn is not None:
                    v_safe = fallback_denoiser_fn(x, t)
                elif v_prev_neural is not None and _is_finite_tensor(v_prev_neural):
                    v_safe = v_prev_neural
                else:
                    v_safe = torch.zeros_like(x)
                x = _extract_prev_sample(self.base_scheduler.step(v_safe, t, x, **extra_step))
                v_last_applied = v_safe
                belief = PlatonicStepState.LIKELY_NO_GOOD
                hist[PlatonicStepState.NO_GOOD.value] += 1
                step_states.append(PlatonicStepState.NO_GOOD.value)
                step_curvatures.append(None)
                continue

            x = x_cand
            consecutive_skips = 0
            curv = _relative_curvature(v_curr, v_last_applied, cfg.eps) if v_last_applied is not None else None
            v_prev2_neural, t_prev2_neural, step_prev2_neural = v_prev_neural, t_prev_neural, step_prev_neural
            v_prev_neural, t_prev_neural, step_prev_neural = v_curr, t_scalar, step_idx
            v_last_applied = v_curr

            if curv is None:
                step_state = PlatonicStepState.MAYBE_GOOD
                belief = PlatonicStepState.MAYBE_GOOD
            else:
                step_state = (
                    PlatonicStepState.LIKELY_NO_GOOD if curv > cfg.tau_maybe else PlatonicStepState.MAYBE_GOOD
                )
                belief = self._advance_hysteresis_belief(belief, curv, last_measured_curv)
                last_measured_curv = curv

            hist[step_state.value] += 1
            step_states.append(step_state.value)
            step_curvatures.append(curv)

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        return PlatonicTrajectoryResult(
            latents=x,
            nfe_used=nfe_used,
            steps_total=steps_total,
            skips=skips,
            nogood_recycles=nogood_recycles,
            state_histogram=hist,
            step_curvatures=step_curvatures,
            wall_ms=wall_ms,
            step_states=step_states,
            nogood_ledger=nogood_ledger,
        )
