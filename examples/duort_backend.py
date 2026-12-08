"""Optional DuoRT CUDA-Graph inference backend for MolmoAct2 HTTP servers."""

from __future__ import annotations

import atexit
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch


def parse_cuda_device_id(device: str) -> int:
    dev = str(device or "").strip()
    if dev == "cuda":
        return 0
    if dev.startswith("cuda:"):
        tail = dev.split(":", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    raise ValueError(f"DuoRT backend requires a CUDA device ('cuda' or 'cuda:<id>'), got {device!r}")


def _to_rgb_uint8(arr: Any) -> np.ndarray:
    if isinstance(arr, Image.Image):
        return np.asarray(arr.convert("RGB"), dtype=np.uint8)
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got shape {a.shape}")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a


class DuoRTMolmoAct2Policy:
    """Runs a MolmoAct2 checkpoint through DuoRT Slow/Fast CUDA-Graph execution."""

    backend = "duort"

    def __init__(
        self,
        *,
        repo_id: str,
        norm_tag: str,
        num_cameras: int,
        state_dim: int,
        device: str = "cuda:0",
        num_steps: int = 10,
        fast_precision: str = "bf16",
        async_slow: bool = False,
        slow_rate_hz: float = 10.0,
        fast_rate_hz: float = 30.0,
        max_slow_age_s: float = 1.0,
    ) -> None:
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(f"fast_precision must be 'bf16' or 'fp8', got {fast_precision!r}")
        if int(num_steps) < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if int(num_cameras) < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}")
        if int(state_dim) < 1:
            raise ValueError(f"state_dim must be >= 1, got {state_dim}")
        if float(slow_rate_hz) <= 0.0 or float(fast_rate_hz) <= 0.0:
            raise ValueError(
                f"slow_rate_hz and fast_rate_hz must be > 0, got ({slow_rate_hz}, {fast_rate_hz})"
            )
        if float(max_slow_age_s) <= 0.0:
            raise ValueError(f"max_slow_age_s must be > 0, got {max_slow_age_s}")

        gpu_id = parse_cuda_device_id(device)
        try:
            import duort
            from duort.models.base import ModelRegistry
            from duort.models.hub import resolve_checkpoint
        except ImportError as exc:
            raise ImportError(
                'The \'duort\' backend requires DuoRT (`uv pip install --no-build-isolation '
                '"git+https://github.com/duort-project/duort.git"`).'
            ) from exc

        self.device = device
        self.dtype = f"duort-{fast_precision}"
        self.norm_tag = norm_tag
        self.num_cameras = int(num_cameras)
        self.state_dim = int(state_dim)
        self.default_num_steps = int(num_steps)
        self.default_cuda_graph = True
        self.async_slow = bool(async_slow)
        self.max_slow_age_s = float(max_slow_age_s)
        self._lock = threading.Lock()
        self._last_instruction: str | None = None
        self._last_slow_t: float = 0.0
        self._needs_slow_sync = True
        self._closed = False

        cfg_dict, ckpt_dir = resolve_checkpoint(repo_id)
        self.processor = ModelRegistry.build_processor(
            ckpt_dir,
            config=cfg_dict,
            embodiment_tag=norm_tag,
        )
        model_kwargs = dict(self.processor.model_init_kwargs())
        model_kwargs["num_cameras"] = self.num_cameras
        model_kwargs["num_inference_steps"] = self.default_num_steps

        self.engine = duort.Engine(
            str(ckpt_dir),
            slow_devices=[gpu_id],
            fast_devices=[gpu_id],
            slow_rate_hz=float(slow_rate_hz),
            fast_rate_hz=float(fast_rate_hz),
            fast_precision=fast_precision,
            rtc_inpaint=False,
            interpolate_actions=False,
            prompt="warmup",
            auto_start=False,
            model_kwargs=model_kwargs,
        )
        try:
            self.engine.set_prompt(
                "warmup",
                state=torch.zeros(self.state_dim, dtype=torch.float32),
                num_images=self.num_cameras,
            )
            self.engine.start()
        except Exception:
            self.engine.stop()
            raise
        atexit.register(self.close)

    def reset(self) -> None:
        with self._lock:
            self._needs_slow_sync = True
            self._last_instruction = None
            self._last_slow_t = 0.0

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.stop()

    @torch.inference_mode()
    def predict_views(
        self,
        images: Sequence[Any],
        instruction: str,
        state: Any,
        *,
        num_steps: int | None = None,
        enable_cuda_graph: bool = True,
    ) -> np.ndarray:
        if len(images) != self.num_cameras:
            raise ValueError(f"expected {self.num_cameras} camera views, got {len(images)}")
        resolved_steps = self.default_num_steps if num_steps is None else int(num_steps)
        if resolved_steps != self.default_num_steps:
            raise ValueError(
                f"DuoRT graph was compiled with num_steps={self.default_num_steps}, "
                f"got per-request num_steps={num_steps}"
            )
        if not enable_cuda_graph:
            raise ValueError(
                "DuoRT backend executes with captured CUDA graphs; enable_cuda_graph cannot be False"
            )

        rgb_images = [_to_rgb_uint8(img) for img in images]
        state_f32 = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_f32.shape != (self.state_dim,):
            raise ValueError(f"state must be shape ({self.state_dim},), got {state_f32.shape}")

        with self._lock:
            now = time.monotonic()
            stale_slow = (now - self._last_slow_t) >= self.max_slow_age_s
            wait_slow = (
                (not self.async_slow)
                or self._needs_slow_sync
                or stale_slow
                or (instruction != self._last_instruction)
            )
            push_slow = wait_slow or self.engine.should_refresh_slow(0)
            proc = self.processor.preprocess_observation(
                {
                    "images": rgb_images,
                    "state": state_f32,
                    "instruction": instruction,
                },
                slow_obs_shape=self.engine.slow_obs_shape if push_slow else (),
                fast_obs_shape=self.engine.fast_obs_shape,
                fast_obs_is_noise=True,
            )
            if push_slow:
                self.engine.set_prompt(
                    instruction,
                    state=proc.norm_state,
                    num_images=self.num_cameras,
                )
                self._last_instruction = instruction
                self._last_slow_t = now
            chunk = self.engine.infer_chunk(
                proc.slow_obs if push_slow else None,
                proc.fast_obs,
                wait_slow=wait_slow,
                cpu=True,
            )
            self._needs_slow_sync = False

        actions_t = self.processor.postprocess_actions(chunk, context=proc.context)
        actions = np.asarray(
            actions_t.detach().to(dtype=torch.float32, device="cpu").numpy(),
            dtype=np.float32,
        )
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        return actions


class DuoRTDroidPolicy(DuoRTMolmoAct2Policy):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(num_cameras=2, state_dim=8, **kwargs)

    def predict(
        self,
        external_cam: np.ndarray,
        wrist_cam: np.ndarray,
        instruction: str,
        state: np.ndarray,
        num_steps: int | None = None,
        enable_cuda_graph: bool = True,
    ) -> np.ndarray:
        return self.predict_views(
            [external_cam, wrist_cam],
            instruction,
            state,
            num_steps=num_steps,
            enable_cuda_graph=enable_cuda_graph,
        )


class DuoRTYAMPolicy(DuoRTMolmoAct2Policy):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(num_cameras=3, state_dim=14, **kwargs)

    def predict(
        self,
        top_cam: np.ndarray,
        left_cam: np.ndarray,
        right_cam: np.ndarray,
        instruction: str,
        state: np.ndarray,
        num_steps: int | None = None,
        enable_cuda_graph: bool = True,
    ) -> np.ndarray:
        return self.predict_views(
            [top_cam, left_cam, right_cam],
            instruction,
            state,
            num_steps=num_steps,
            enable_cuda_graph=enable_cuda_graph,
        )
