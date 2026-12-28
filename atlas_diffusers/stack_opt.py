"""Fail-closed v1.1 diffusion kernel hints, dormant page reclaim, and private JEPA seam for atlas-diffusers.

General inference stack rollout (Toggle-OFF=0.0 exact identity):
  1. Fail-closed exact-(arch, op) hints for diffusion ops (`kb_l2_conv2d_silu`, `kb_l2_conv2d_gn_silu`,
     `kb_l1_bmm_strided`) on measured `sm89`/`sm120` only (`sm70/sm75/sm80/sm86` -> None).
  2. POSIX page-aligned interior-only `madvise(..., MADV_DONTNEED)` dormant staging buffer reclaim
     matching chemistry v1.1 `madv_dormant_reclaim.hpp` (guard bytes bit-exact; Toggle-OFF no-op).
  3. Isolated read-only private JEPA conditioning seam (`atlas.jepa.prediction.v1` hash-only telemetry;
     zero raw embeddings on telemetry; default-OFF identity).
"""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MADV_DONTNEED = 4

_DIFFUSION_HINTS: dict[str, dict[str, dict[str, Any]]] = {
    "sm89": {
        "kb_l2_conv2d_silu": {"backend": "pytorch", "speedup_x": 1.4150, "max_abs_err": 0.0, "config": "inductor_aggressive_fuse_nocg"},
        "kb_l2_conv2d_gn_silu": {"backend": "pytorch", "speedup_x": 1.2507, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
        "kb_l1_bmm_strided": {"backend": "pytorch", "speedup_x": 1.3750, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
    },
    "sm120": {
        "kb_l2_conv2d_silu": {"backend": "pytorch", "speedup_x": 1.5281, "max_abs_err": 0.046875, "config": "inductor_split_red_coord"},
        "kb_l1_bmm_strided": {"backend": "pytorch", "speedup_x": 2.2273, "max_abs_err": 0.0, "config": "inductor_max_autotune_nocg"},
    },
}


def lookup_diffusion_kernel_hint(arch: str, op: str, *, enabled: bool = False) -> dict[str, Any] | None:
    """Fail-closed exact-(arch, op) diffusion compile hint lookup."""
    if not enabled:
        return None
    norm = arch.lower().strip().replace("sm_", "sm").rstrip("a")
    arch_map = _DIFFUSION_HINTS.get(norm)
    if arch_map is None or op not in arch_map:
        return None
    return {"arch": norm, "op": op, "confound_status": "clean_microbench_hint", **arch_map[op]}


@dataclass(frozen=True)
class DormantReclaimReceipt:
    attempted: bool
    ok: bool
    page_size: int
    advised_bytes: int


def reclaim_dormant_buffer_pages(addr: int, nbytes: int, *, enabled: bool = False) -> DormantReclaimReceipt:
    """Page-aligned interior-only POSIX madvise(MADV_DONTNEED) dormant buffer release."""
    if not enabled:
        return DormantReclaimReceipt(attempted=False, ok=True, page_size=0, advised_bytes=0)
    if sys.platform != "linux" or addr <= 0 or nbytes <= 0:
        return DormantReclaimReceipt(attempted=False, ok=True, page_size=0, advised_bytes=0)
    page = os.sysconf("SC_PAGE_SIZE")
    aligned_start = (addr + (page - 1)) & ~(page - 1)
    aligned_end = (addr + nbytes) & ~(page - 1)
    if aligned_end <= aligned_start:
        return DormantReclaimReceipt(attempted=False, ok=True, page_size=page, advised_bytes=0)
    advised = aligned_end - aligned_start
    libc = ctypes.CDLL(None)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    rc = libc.madvise(ctypes.c_void_p(aligned_start), ctypes.c_size_t(advised), ctypes.c_int(_MADV_DONTNEED))
    return DormantReclaimReceipt(attempted=True, ok=(rc == 0), page_size=page, advised_bytes=advised if rc == 0 else 0)


def probe_dormant_reclaim_bit_exact(*, enabled: bool = False, size_mib: int = 4) -> dict[str, Any]:
    """Self-test live anonymous mmap interior reclaim while proving boundary guard bytes stay bit-exact."""
    page = os.sysconf("SC_PAGE_SIZE")
    total = (size_mib << 20) + 2 * page
    buf = mmap.mmap(-1, total, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        mv = memoryview(buf)
        mv[:] = b"\x3c" * total
        mv[:page] = b"\xa5" * page
        mv[-page:] = b"\x5a" * page
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        rec = reclaim_dormant_buffer_pages(base_addr + page // 2, total - page, enabled=enabled)
        guards_exact = (bytes(mv[:page]) == b"\xa5" * page) and (bytes(mv[-page:]) == b"\x5a" * page)
        mv.release()
        return {
            "enabled": enabled,
            "attempted": rec.attempted,
            "ok": rec.ok,
            "page_size": rec.page_size,
            "advised_bytes": rec.advised_bytes,
            "guards_bit_exact": guards_exact,
        }
    finally:
        buf.close()


def validate_jepa_prediction_telemetry(payload: dict[str, Any], *, private_eval_enabled: bool = False) -> dict[str, Any] | None:
    """Validate hash-only 7-key atlas.jepa.prediction.v1 telemetry; returns None when default OFF."""
    required = {"schema", "model_sha256", "context_shape", "prediction_shape", "dtype", "context_sha256", "prediction_sha256"}
    if not isinstance(payload, dict) or set(payload.keys()) != required:
        raise ValueError("atlas.jepa.prediction.v1 requires exact 7-key hash-only set (no raw tensors)")
    if payload["schema"] != "atlas.jepa.prediction.v1" or payload["dtype"] != "float32":
        raise ValueError("invalid prediction schema or dtype")
    if payload["context_shape"] != [28, 192] or payload["prediction_shape"] != [36, 192]:
        raise ValueError("prediction shapes must be [28,192] and [36,192]")
    for k in ("model_sha256", "context_sha256", "prediction_sha256"):
        if not isinstance(payload[k], str) or not _SHA256_RE.fullmatch(payload[k]):
            raise ValueError(f"invalid sha256 for {k}")
    if not private_eval_enabled:
        return None
    return dict(payload)
