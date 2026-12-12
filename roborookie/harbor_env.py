"""Multi-GPU slot-pooled Harbor 0.28.0 DockerEnvironment for RoboRookie.

Usage with Harbor:

    harbor run -p <tasks_dir> -a roborookie.harbor_agent:RoboRookieHarborAgent -m <model> \\
      -e roborookie.harbor_env:GpuPoolDockerEnvironment \\
      --ek gpu_ids=0,1,2,3 --ek slots_per_gpu=2 -n 8

Why: standalone ``docker compose`` (non-Swarm) does not dynamically schedule GPUs
when a service declares ``count: 1``; concurrent trials all land on GPU 0. Tasks
compiled with ``device_ids: ["${TRIALS_GPU_ID:-0}"]`` read ``TRIALS_GPU_ID`` from
Harbor's compose subprocess environment, which this subclass allocates from a
process-wide async slot pool and releases on container stop or startup failure.

Multi-slot safety:
  - Allocates ``(gpu_id, slot_idx)`` in GPU round-robin order so load spreads across
    all GPUs first before placing a 2nd concurrent container on any card.
  - Gives each concurrent slot its own ``TRIALS_SHADER_CACHE_DIR`` to prevent
    Omniverse/Warp/Vulkan cache lock contention on shared GPUs.
  - Sets a per-trial unique ``ROBOROOKIE_EPISODE_HOST_DIR`` inside ``trial_dir`` so
    bind-mounted ``/tmp/episode`` outputs never collide across concurrent trials.
  - Supports optional ``startup_stagger_s`` to smooth CPU/RAM spikes when booting
    many Isaac Sim containers in parallel.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, ClassVar

try:
    from typing import override
except ImportError:  # Python 3.11 compatibility
    def override(func):  # type: ignore[misc]
        return func

from harbor.environments.docker.docker import DockerEnvironment, DockerOptions


def parse_gpu_ids(
    raw: str | int | list[str | int] | tuple[str | int, ...],
) -> tuple[str, ...]:
    if isinstance(raw, bool):
        raise ValueError("gpu_ids cannot be a boolean")
    if isinstance(raw, int):
        return (str(raw),)
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        items = [x.strip() for x in str(raw).split(",") if x.strip()]
    if not items:
        raise ValueError("gpu_ids must contain at least one GPU identifier")
    return tuple(dict.fromkeys(items))


class GpuPoolDockerOptions(DockerOptions):
    """User-facing kwargs (``--ek``) for :class:`GpuPoolDockerEnvironment`."""

    gpu_ids: str | int | list[str | int] = "0"
    slots_per_gpu: int = 1
    shader_cache_root: str | None = None
    startup_stagger_s: float = 0.0


class GpuPoolDockerEnvironment(DockerEnvironment):
    """DockerEnvironment that assigns each concurrent trial an isolated GPU slot."""

    options_model = GpuPoolDockerOptions
    options: GpuPoolDockerOptions

    _gpu_pools: ClassVar[
        dict[tuple[int, tuple[str, ...], int], asyncio.Queue[tuple[str, int]]]
    ] = {}
    _stagger_locks: ClassVar[dict[int, asyncio.Lock]] = {}
    _stagger_last_start: ClassVar[dict[int, float]] = {}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._gpu_ids = parse_gpu_ids(self.options.gpu_ids)
        if self.options.slots_per_gpu < 1:
            raise ValueError("slots_per_gpu must be >= 1")
        if self.options.startup_stagger_s < 0:
            raise ValueError("startup_stagger_s must be >= 0")
        self._slots_per_gpu = int(self.options.slots_per_gpu)
        self._startup_stagger_s = float(self.options.startup_stagger_s)
        self._assigned_gpu_id: str | None = None
        self._assigned_slot: tuple[str, int] | None = None
        self._assigned_pool: asyncio.Queue[tuple[str, int]] | None = None

    def _get_pool(self) -> asyncio.Queue[tuple[str, int]]:
        loop_id = id(asyncio.get_running_loop())
        key = (loop_id, self._gpu_ids, self._slots_per_gpu)
        pool = self._gpu_pools.get(key)
        if pool is None:
            pool = asyncio.Queue()
            for slot_idx in range(self._slots_per_gpu):
                for gid in self._gpu_ids:
                    pool.put_nowait((gid, slot_idx))
            self._gpu_pools[key] = pool
        return pool

    async def _wait_stagger(self) -> None:
        stagger_s = float(getattr(self, "_startup_stagger_s", 0.0))
        if stagger_s <= 0:
            return
        loop_id = id(asyncio.get_running_loop())
        lock = self._stagger_locks.setdefault(loop_id, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last = self._stagger_last_start.get(loop_id)
            if last is not None:
                wait_s = stagger_s - (now - last)
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
            self._stagger_last_start[loop_id] = time.monotonic()

    def _release_gpu_slot(self) -> None:
        slot = getattr(self, "_assigned_slot", None)
        if slot is not None and self._assigned_pool is not None:
            pool = self._assigned_pool
            self._assigned_slot = None
            self._assigned_gpu_id = None
            self._assigned_pool = None
            pool.put_nowait(slot)

    @override
    async def start(self, force_build: bool) -> None:
        pool = self._get_pool()
        gpu_id, slot_idx = await pool.get()
        self._assigned_slot = (gpu_id, slot_idx)
        self._assigned_gpu_id = gpu_id
        self._assigned_pool = pool
        self._persistent_env["TRIALS_GPU_ID"] = gpu_id
        self._persistent_env["TRIALS_GPU_SLOT"] = f"gpu{gpu_id}-slot{slot_idx}"
        if self.options.shader_cache_root:
            root = self.options.shader_cache_root.rstrip("/")
            cache_dir = (
                f"{root}-gpu{gpu_id}"
                if self._slots_per_gpu == 1
                else f"{root}-gpu{gpu_id}-slot{slot_idx}"
            )
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self._persistent_env["TRIALS_SHADER_CACHE_DIR"] = cache_dir
        trial_paths = getattr(self, "trial_paths", None)
        trial_dir = getattr(trial_paths, "trial_dir", None)
        if trial_dir is not None:
            ep_dir = Path(trial_dir) / "host_episode"
            ep_dir.mkdir(parents=True, exist_ok=True)
            self._persistent_env["ROBOROOKIE_EPISODE_HOST_DIR"] = str(ep_dir)
        try:
            await self._wait_stagger()
            await super().start(force_build)
        except BaseException:
            self._release_gpu_slot()
            raise

    @override
    async def stop(self, delete: bool) -> None:
        try:
            await super().stop(delete)
        finally:
            self._release_gpu_slot()
