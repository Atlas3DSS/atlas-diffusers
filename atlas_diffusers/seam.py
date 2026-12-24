"""Universal Atlas Extension Seam for diffusion models and schedulers.

Strictly Toggle-OFF == 0.0 by default: when ``enabled`` is False (the default),
every ``apply`` call returns the input tensor object verbatim with zero copies,
zero casts, and zero arithmetic, guaranteeing bit-exact identity against
unhooked execution.

Supports attaching Atlas extension modules (Molt, Bolt, T0 Verified Ledger,
T1 N-Gram/Trie caches, Language Falsification Generator [LFG], Ternary kernels,
Plato's Key [Stanford Hazy Research], and Visual Diphthongs) across all
supported diffusion architectures from a single hook registry.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

VALID_HOOK_POINTS: frozenset[str] = frozenset(
    {
        "post_timestep_embed",
        "attn_kv_cache",
        "post_block",
        "scheduler_step_residual",
        "vae_latent",
    }
)

HookFn = Callable[..., Any]


class AtlasSeam:
    """Default-OFF hook registry shared across all models and schedulers."""

    __slots__ = ("enabled", "_hooks")

    def __init__(self, enabled: bool = False) -> None:
        self.enabled: bool = bool(enabled)
        self._hooks: dict[str, list[HookFn]] = {name: [] for name in VALID_HOOK_POINTS}

    def register(self, hook_point: str, fn: HookFn) -> None:
        if hook_point not in VALID_HOOK_POINTS:
            raise ValueError(
                f"Unknown hook_point {hook_point!r}. Expected one of {sorted(VALID_HOOK_POINTS)}."
            )
        self._hooks[hook_point].append(fn)

    def unregister(self, hook_point: str, fn: HookFn) -> None:
        if hook_point not in VALID_HOOK_POINTS:
            raise ValueError(
                f"Unknown hook_point {hook_point!r}. Expected one of {sorted(VALID_HOOK_POINTS)}."
            )
        self._hooks[hook_point] = [h for h in self._hooks[hook_point] if h is not fn]

    def clear(self, hook_point: str | None = None) -> None:
        if hook_point is None:
            for k in self._hooks:
                self._hooks[k].clear()
        else:
            if hook_point not in VALID_HOOK_POINTS:
                raise ValueError(
                    f"Unknown hook_point {hook_point!r}. Expected one of {sorted(VALID_HOOK_POINTS)}."
                )
            self._hooks[hook_point].clear()

    def hook_count(self, hook_point: str | None = None) -> int:
        if hook_point is None:
            return sum(len(v) for v in self._hooks.values())
        return len(self._hooks[hook_point])

    @contextmanager
    def activate(self, enabled: bool = True) -> Iterator[AtlasSeam]:
        prev = self.enabled
        self.enabled = bool(enabled)
        try:
            yield self
        finally:
            self.enabled = prev

    def apply(self, hook_point: str, value: Any, **context: Any) -> Any:
        """Apply registered hooks if and only if ``self.enabled`` is True."""
        if not self.enabled:
            return value
        hooks = self._hooks.get(hook_point)
        if not hooks:
            return value
        out = value
        for fn in hooks:
            out = fn(out, **context)
        return out


DEFAULT_SEAM = AtlasSeam(enabled=False)
