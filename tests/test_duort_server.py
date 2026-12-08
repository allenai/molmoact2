from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.droid.host_server_droid import parse_args as parse_droid_args
from examples.duort_backend import DuoRTDroidPolicy, DuoRTYAMPolicy, parse_cuda_device_id
from examples.yam.host_server_yam import parse_args as parse_yam_args


class _FakeProcessor:
    def __init__(self, out_dim: int, horizon: int = 10) -> None:
        self.out_dim = out_dim
        self.horizon = horizon
        self.last_obs = None

    def model_init_kwargs(self):
        return {"embodiment_tag": "fake_tag"}

    def preprocess_observation(self, obs, *, slow_obs_shape, fast_obs_shape, fast_obs_is_noise):
        self.last_obs = obs
        self.last_slow_obs_shape = slow_obs_shape
        return SimpleNamespace(
            slow_obs=torch.zeros(slow_obs_shape, dtype=torch.float32) if slow_obs_shape else None,
            norm_state=torch.as_tensor(obs["state"], dtype=torch.float32),
            fast_obs=None,
            prompt=obs["instruction"],
            context={"num_images": len(obs["images"])} if slow_obs_shape else {},
        )

    def postprocess_actions(self, chunk, *, context=None):
        del context
        return chunk[:, : self.out_dim] + 0.5


class _FakeEngine:
    def __init__(self, ckpt_dir: str, **kwargs) -> None:
        self.ckpt_dir = ckpt_dir
        self.kwargs = kwargs
        n_cams = kwargs["model_kwargs"]["num_cameras"]
        self.slow_obs_shape = (n_cams, 3, 378, 378)
        self.fast_obs_shape = (10, 32)
        self.prompt_calls = []
        self.infer_calls = []
        self.refresh_flag = False
        self.stopped = False

    def set_prompt(self, prompt, *, state=None, num_images=None):
        self.prompt_calls.append((prompt, state, num_images))

    def compile_and_calibrate(self):
        return None

    def reset(self):
        return None

    def start(self):
        return None

    def stop(self):
        self.stopped = True

    def should_refresh_slow(self, stream_id: int) -> bool:
        del stream_id
        return self.refresh_flag

    def infer_chunk(self, slow_obs, fast_obs, *, wait_slow=False, cpu=False):
        self.infer_calls.append((slow_obs is not None, wait_slow, cpu))
        return torch.zeros((10, 32), dtype=torch.float32)


def _install_fake_duort(out_dim: int):
    proc = _FakeProcessor(out_dim=out_dim)
    engines = []

    duort_mod = ModuleType("duort")

    def _make_engine(ckpt_dir: str, **kwargs):
        eng = _FakeEngine(ckpt_dir, **kwargs)
        engines.append(eng)
        return eng

    duort_mod.Engine = _make_engine

    models_mod = ModuleType("duort.models")
    base_mod = ModuleType("duort.models.base")
    base_mod.ModelRegistry = SimpleNamespace(build_processor=lambda *a, **kw: proc)
    hub_mod = ModuleType("duort.models.hub")
    hub_mod.resolve_checkpoint = lambda repo_id: ({"repo": repo_id}, Path("/tmp/fake_ckpt"))

    return (
        {
            "duort": duort_mod,
            "duort.models": models_mod,
            "duort.models.base": base_mod,
            "duort.models.hub": hub_mod,
        },
        proc,
        engines,
    )


class DuoRTServerBackendTest(unittest.TestCase):
    def test_cli_defaults_and_flag_validation(self) -> None:
        d_args = parse_droid_args([])
        self.assertEqual(d_args.backend, "hf")
        self.assertEqual(d_args.dtype, "bfloat16")
        self.assertEqual(d_args.num_steps, 10)

        y_args = parse_yam_args(["--backend", "duort", "--fast-precision", "fp8", "--async-slow"])
        self.assertEqual(y_args.backend, "duort")
        self.assertEqual(y_args.fast_precision, "fp8")
        self.assertTrue(y_args.async_slow)

        for bad in (
            ["--backend", "duort", "--dtype", "float32"],
            ["--backend", "hf", "--fast-precision", "fp8"],
            ["--async-slow"],
            ["--num-steps", "0"],
        ):
            with self.assertRaises(SystemExit):
                parse_droid_args(bad)

    def test_parse_cuda_device_id(self) -> None:
        self.assertEqual(parse_cuda_device_id("cuda"), 0)
        self.assertEqual(parse_cuda_device_id("cuda:2"), 2)
        with self.assertRaises(ValueError):
            parse_cuda_device_id("cpu")

    def test_droid_and_yam_camera_order_async_sync_and_staleness_guard(self) -> None:
        modules, proc, engines = _install_fake_duort(out_dim=8)
        with patch.dict(sys.modules, modules):
            policy = DuoRTDroidPolicy(
                repo_id="allenai/MolmoAct2-DROID",
                norm_tag="franka_droid",
                device="cuda:1",
                num_steps=8,
                fast_precision="fp8",
                async_slow=True,
                max_slow_age_s=0.08,
            )

        eng = engines[0]
        self.assertEqual(eng.kwargs["slow_devices"], [1])
        self.assertEqual(eng.kwargs["fast_precision"], "fp8")
        self.assertEqual(eng.kwargs["slow_rate_hz"], 10.0)
        self.assertEqual(eng.kwargs["fast_rate_hz"], 30.0)
        self.assertEqual(eng.kwargs["model_kwargs"]["num_cameras"], 2)
        self.assertEqual(eng.kwargs["model_kwargs"]["num_inference_steps"], 8)

        ext = np.full((16, 16, 3), 11, dtype=np.uint8)
        wri = np.full((16, 16, 3), 22, dtype=np.uint8)
        st = np.zeros(8, dtype=np.float32)

        # First call after startup must synchronize Slow VLM (omitting num_steps uses default_num_steps=8).
        out1 = policy.predict(ext, wri, "pick cup", st)
        self.assertEqual(out1.shape, (10, 8))
        self.assertEqual(int(proc.last_obs["images"][0][0, 0, 0]), 11)
        self.assertEqual(int(proc.last_obs["images"][1][0, 0, 0]), 22)
        self.assertEqual(proc.last_slow_obs_shape, eng.slow_obs_shape)
        self.assertEqual(eng.infer_calls[-1], (True, True, True))

        # Immediate high-rate call skips Slow VLM preprocessing and runs FastHead without blocking.
        out2 = policy.predict(ext, wri, "pick cup", st)
        self.assertEqual(out2.shape, (10, 8))
        self.assertEqual(proc.last_slow_obs_shape, ())
        self.assertEqual(eng.infer_calls[-1], (False, False, True))

        # Periodic Slow cadence tick triggers non-blocking Slow VLM submission (push_slow=True, wait_slow=False).
        eng.refresh_flag = True
        out3 = policy.predict(ext, wri, "pick cup", st)
        eng.refresh_flag = False
        self.assertEqual(out3.shape, (10, 8))
        self.assertEqual(proc.last_slow_obs_shape, eng.slow_obs_shape)
        self.assertEqual(eng.infer_calls[-1], (True, False, True))

        # Open-loop chunk gap or episode reset exceeding max_slow_age_s forces wait_slow=True.
        time.sleep(0.09)
        _ = policy.predict(ext, wri, "pick cup", st)
        self.assertEqual(eng.infer_calls[-1], (True, True, True))

        # Instruction change also forces synchronous Slow VLM refresh.
        _ = policy.predict(ext, wri, "place cup", st)
        self.assertEqual(eng.infer_calls[-1], (True, True, True))

        with self.assertRaises(ValueError):
            policy.predict(ext, wri, "place cup", st, num_steps=5)
        with self.assertRaises(ValueError):
            policy.predict(ext, wri, "place cup", np.zeros(7, dtype=np.float32))
        policy.close()
        self.assertTrue(eng.stopped)

        modules_yam, proc_yam, _ = _install_fake_duort(out_dim=14)
        with patch.dict(sys.modules, modules_yam):
            yam = DuoRTYAMPolicy(
                repo_id="allenai/MolmoAct2-BimanualYAM",
                norm_tag="yam_dual_molmoact2",
                device="cuda:0",
            )
        top = np.full((8, 8, 3), 1, dtype=np.uint8)
        left = np.full((8, 8, 3), 2, dtype=np.uint8)
        right = np.full((8, 8, 3), 3, dtype=np.uint8)
        y_out = yam.predict(top, left, right, "fold towel", np.zeros(14, dtype=np.float32))
        self.assertEqual(y_out.shape, (10, 14))
        self.assertEqual(
            [int(img[0, 0, 0]) for img in proc_yam.last_obs["images"]],
            [1, 2, 3],
        )
        yam.close()


if __name__ == "__main__":
    unittest.main()
