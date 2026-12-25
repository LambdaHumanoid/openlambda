"""Unit tests for the optional DuoRT HTTP serving backend."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

if importlib.util.find_spec("lambda0") is None:
    _SRC_PKG = Path(__file__).resolve().parents[1] / "src" / "openlambda"
    _spec = importlib.machinery.ModuleSpec("lambda0", loader=None, is_package=True)
    _spec.submodule_search_locations = [str(_SRC_PKG)]
    _mod = importlib.util.module_from_spec(_spec)
    _mod.__path__ = [str(_SRC_PKG)]
    sys.modules["lambda0"] = _mod

from lambda0.data.normalization import DatasetNormalizer
from lambda0.inference.duort_backend import (
    DuoRTLambda0Policy,
    DuoRTLambda0Processor,
    parse_cuda_device_id,
    parse_image_size_arg,
)

_HAS_SERVER_DEPS = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("cv2", "fastapi", "httpx", "json_numpy", "uvicorn")
)


def _write_test_normalizer(path: Path) -> DatasetNormalizer:
    payload = {
        "schema_version": 1,
        "release_contract": "lambda0_velocity_v1",
        "method": "q01_q99",
        "dataset_name": "psi_simple_task_03",
        "action_space": "robot_g1_simple_sim",
        "coordinate_contract": "psi_simple_absolute_v1",
        "normalization_contract": "quantile_q01_q99_v1",
        "action_dim": 36,
        "proprio_dim": 32,
        "action": {
            "q01": [-1.0] * 36,
            "location": [0.0] * 36,
            "scale": [1.0] * 36,
        },
        "proprio": {
            "q01": [-1.0] * 32,
            "location": [0.0] * 32,
            "scale": [1.0] * 32,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return DatasetNormalizer(path)


class _StubFastHead:
    def __init__(self, horizon: int = 50, action_dim: int = 36) -> None:
        self.base_noise = torch.zeros((1, horizon, action_dim), dtype=torch.float32)
        self.active_embodiment_id = torch.zeros((1,), dtype=torch.long)
        self.rtc_ext_prefix = torch.zeros((1, horizon, action_dim), dtype=torch.float32)
        self.rtc_ext_len = torch.zeros((1,), dtype=torch.int32)


class _StubNativeProcessor:
    last_kwargs: dict[str, object] = {}

    def __init__(self, image_size: tuple[int, int] = (448, 448)) -> None:
        spec = SimpleNamespace(
            id=3,
            name="robot_g1_simple_sim",
            action_dim=36,
            proprio_dim=32,
        )
        self.cfg = SimpleNamespace(
            action_space_id=3,
            action_dim=36,
            proprio_dim=32,
            num_cameras=1,
            image_size=image_size,
            num_domains=30,
            num_actions=50,
            state_conditioning_mode="discrete_vlm",
            state_discrete_bins=256,
            action_space_specs=(spec,),
        )
        self.normalizer: object | None = "must_be_cleared"

    @classmethod
    def from_checkpoint(
        cls,
        config: dict[str, object],
        ckpt_dir: Path,
        **kwargs: object,
    ) -> _StubNativeProcessor:
        del config, ckpt_dir
        cls.last_kwargs = dict(kwargs)
        raw_img = kwargs.get("image_size")
        if isinstance(raw_img, int):
            img_hw = (raw_img, raw_img)
        elif isinstance(raw_img, tuple):
            img_hw = (int(raw_img[0]), int(raw_img[1]))
        else:
            img_hw = (448, 448)
        return cls(image_size=img_hw)

    def model_init_kwargs(self) -> dict[str, object]:
        return {
            "action_space_id": 3,
            "embodiment_id": 7,
            "num_cameras": 1,
            "image_size": self.cfg.image_size,
            "prompt_len": 256,
        }

    def preprocess_observation(
        self,
        obs: dict[str, object],
        *,
        slow_obs_shape: tuple[int, ...],
        fast_obs_shape: tuple[int, ...],
        fast_obs_is_noise: bool,
    ) -> SimpleNamespace:
        del fast_obs_is_noise
        slow_t = torch.zeros(slow_obs_shape, dtype=torch.float32) if slow_obs_shape else None
        prop = torch.as_tensor(obs["proprio"], dtype=torch.float32).reshape(-1)
        fast_t = prop[: fast_obs_shape[0]] if fast_obs_shape else None
        return SimpleNamespace(slow_obs=slow_t, norm_state=prop, fast_obs=fast_t)

    def postprocess_actions(self, chunk: torch.Tensor) -> torch.Tensor:
        return chunk


class _StubEngine:
    def __init__(self, *args: object, **kwargs: object) -> None:
        del args
        mk = kwargs.get("model_kwargs")
        img_hw = mk["image_size"] if isinstance(mk, dict) and "image_size" in mk else (448, 448)
        self.slow_obs_shape = (1, 3, int(img_hw[0]), int(img_hw[1]))
        self.fast_obs_shape = (32,)
        self.fast_head = _StubFastHead()
        self.deployment = SimpleNamespace(fast_shards=[self.fast_head])
        self.prompts: list[tuple[str, torch.Tensor | None]] = []
        self.infer_calls: list[tuple[bool, bool]] = []
        self.started = False
        self.stopped = False

    def set_prompt(self, prompt: str, state: torch.Tensor | None = None) -> None:
        self.prompts.append((prompt, None if state is None else state.clone()))

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def should_refresh_slow(self, stream_id: int) -> bool:
        del stream_id
        return False

    def infer_chunk(
        self,
        slow_obs: torch.Tensor | None,
        fast_obs: torch.Tensor | None,
        *,
        wait_slow: bool,
        cpu: bool,
    ) -> torch.Tensor:
        del fast_obs, cpu
        self.infer_calls.append((slow_obs is not None, wait_slow))
        out = self.fast_head.base_noise.clone() * 0.0 + 0.5
        p_len = int(self.fast_head.rtc_ext_len.item())
        if p_len > 0:
            out[0, :p_len] = self.fast_head.rtc_ext_prefix[0, :p_len]
        return out


class DuoRTServerTests(unittest.TestCase):
    def test_parse_cuda_device_id_and_image_size(self) -> None:
        self.assertEqual(parse_cuda_device_id("cuda"), 0)
        self.assertEqual(parse_cuda_device_id(torch.device("cuda:2")), 2)
        with self.assertRaises(ValueError):
            parse_cuda_device_id("cpu")
        self.assertEqual(parse_image_size_arg(None), None)
        self.assertEqual(parse_image_size_arg("448"), 448)
        self.assertEqual(parse_image_size_arg("480x640"), (480, 640))
        with self.assertRaises(ValueError):
            parse_image_size_arg("0x640")
        with self.assertRaises(ValueError):
            parse_image_size_arg(True)

    def _make_policy(self, tmp: str, **kwargs: object) -> DuoRTLambda0Policy:
        fake_duort = SimpleNamespace(Engine=_StubEngine)
        fake_lambda0 = SimpleNamespace(Lambda0Processor=_StubNativeProcessor)
        fake_hub = SimpleNamespace(
            resolve_checkpoint=lambda p: ({"model_type": "lambda0"}, Path(p))
        )
        with patch.dict(
            sys.modules,
            {
                "duort": fake_duort,
                "duort.models": SimpleNamespace(),
                "duort.models.hub": fake_hub,
                "duort.models.lambda0": fake_lambda0,
            },
        ):
            return DuoRTLambda0Policy(
                tmp,
                device="cuda:0",
                action_space_id=3,
                normalizer_action_space="robot_g1_simple_sim",
                default_embodiment_id=7,
                inference_steps=10,
                async_slow=True,
                rtc_enabled=True,
                **kwargs,
            )

    def test_duort_policy_direct_embodiment_rtc_episode_boundary_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._make_policy(tmp, image_size="480x640")
            self.assertEqual(policy.image_size, (480, 640))
            self.assertEqual(_StubNativeProcessor.last_kwargs["action_space_id"], 3)
            self.assertEqual(
                _StubNativeProcessor.last_kwargs["embodiment_tag"], "robot_g1_simple_sim"
            )
            self.assertIsNone(policy._duort_processor.normalizer)

            proc_out = DuoRTLambda0Processor()(
                images=[np.zeros((32, 32, 3), dtype=np.uint8)],
                language_instruction="pick object",
                proprio=torch.zeros((1, 32), dtype=torch.float32),
            )
            # Implicit prefix_lengths=None uses action_prefix.shape[1]
            prefix = torch.full((1, 12, 36), -0.25, dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(123)
            out = policy.generate_actions(
                **proc_out,
                proprio=torch.zeros((1, 32), dtype=torch.float32),
                embodiment_id=torch.tensor([11], dtype=torch.long),
                action_space_id=torch.tensor([3], dtype=torch.long),
                steps=10,
                action_prefix=prefix,
                generator=gen,
            )
            self.assertEqual(tuple(out.shape), (1, 50, 36))
            self.assertEqual(int(policy.engine.fast_head.active_embodiment_id.item()), 11)
            self.assertEqual(int(policy.engine.fast_head.rtc_ext_len.item()), 12)
            torch.testing.assert_close(out[0, :12], torch.full((12, 36), -0.25))
            self.assertEqual(policy.engine.infer_calls[-1], (True, True))

            # Second step in same session reuses cached VLM hidden state under async_slow=True
            policy.observe_history({"session_id": "ep1", "step_index": 0})
            policy.generate_actions(
                **proc_out,
                proprio=torch.zeros((1, 32), dtype=torch.float32),
                embodiment_id=torch.tensor([11], dtype=torch.long),
                action_space_id=torch.tensor([3], dtype=torch.long),
                steps=10,
            )
            self.assertEqual(policy.engine.infer_calls[-1], (True, True))
            policy.observe_history({"session_id": "ep1", "step_index": 1})
            policy.generate_actions(
                **proc_out,
                proprio=torch.zeros((1, 32), dtype=torch.float32),
                embodiment_id=torch.tensor([11], dtype=torch.long),
                action_space_id=torch.tensor([3], dtype=torch.long),
                steps=10,
            )
            self.assertEqual(policy.engine.infer_calls[-1], (False, False))

            # Episode reset with identical instruction forces synchronous VLM refresh
            policy.observe_history({"session_id": "ep1", "step_index": 0})
            policy.generate_actions(
                **proc_out,
                proprio=torch.zeros((1, 32), dtype=torch.float32),
                embodiment_id=torch.tensor([11], dtype=torch.long),
                action_space_id=torch.tensor([3], dtype=torch.long),
                steps=10,
            )
            self.assertEqual(policy.engine.infer_calls[-1], (True, True))

            with self.assertRaises(ValueError):
                policy.generate_actions(
                    **proc_out,
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                    embodiment_id=torch.tensor([99], dtype=torch.long),
                    action_space_id=torch.tensor([3], dtype=torch.long),
                    steps=10,
                )
            with self.assertRaises(ValueError):
                policy.generate_actions(
                    **proc_out,
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                    embodiment_id=torch.tensor([7], dtype=torch.long),
                    action_space_id=torch.tensor([3], dtype=torch.long),
                    steps=10,
                    prefix_lengths=torch.tensor([5], dtype=torch.long),
                )
            with self.assertRaises(ValueError):
                DuoRTLambda0Processor()(
                    images=[],
                    language_instruction="pick object",
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                )
            with self.assertRaises(ValueError):
                policy.generate_actions(
                    raw_images=[],
                    language_instruction="pick object",
                    raw_norm_proprio=torch.zeros((1, 32), dtype=torch.float32),
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                    embodiment_id=torch.tensor([7], dtype=torch.long),
                    action_space_id=torch.tensor([3], dtype=torch.long),
                    steps=10,
                )
            with self.assertRaises(ValueError):
                policy.generate_actions(
                    **proc_out,
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                    embodiment_id=torch.tensor([7], dtype=torch.long),
                    action_space_id=torch.tensor([3], dtype=torch.long),
                    steps=10,
                    action_prefix=torch.zeros((1, 51, 36), dtype=torch.float32),
                    prefix_lengths=torch.tensor([10], dtype=torch.long),
                )
            with self.assertRaises(ValueError):
                policy.generate_actions(
                    **proc_out,
                    proprio=torch.zeros((1, 32), dtype=torch.float32),
                    embodiment_id=torch.tensor([7, 8], dtype=torch.long),
                    action_space_id=torch.tensor([3], dtype=torch.long),
                    steps=10,
                )
            policy.close()

    @unittest.skipUnless(_HAS_SERVER_DEPS, "requires server HTTP dependencies")
    def test_duort_policy_with_build_app_simple_and_rtc(self) -> None:
        from fastapi.testclient import TestClient
        from lambda0.inference.server import (
            build_app,
            decode_numpy_envelope,
            encode_numpy_envelope,
        )

        with tempfile.TemporaryDirectory() as tmp:
            norm = _write_test_normalizer(Path(tmp) / "stats.json")
            policy = self._make_policy(tmp)
            app = build_app(
                policy,
                DuoRTLambda0Processor(),
                torch.device("cpu"),
                default_embodiment_id=7,
                default_action_space_id=3,
                normalizer=norm,
                rtc_training_max_delay=30,
                inference_seed=42,
                inference_steps=10,
                model_path=tmp,
            )
            client = TestClient(app)
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["normalization_dataset"], "psi_simple_task_03")

            img = np.zeros((32, 32, 3), dtype=np.uint8)
            st = np.zeros((32,), dtype=np.float32)
            req1 = {
                "image": {"rgb_head_stereo_left": encode_numpy_envelope(img)},
                "state": {"states": encode_numpy_envelope(st)},
                "instruction": "pick object",
                "history": {
                    "session_id": "s1",
                    "step_index": 0,
                    "action_exec_horizon": 20,
                },
            }
            resp1 = client.post("/act", json=req1)
            self.assertEqual(resp1.status_code, 200)
            act1 = decode_numpy_envelope(resp1.json()["action"])
            self.assertEqual(act1.shape, (50, 36))
            np.testing.assert_allclose(act1, np.full((50, 36), 0.5, dtype=np.float32))
            self.assertEqual(int(policy.engine.fast_head.active_embodiment_id.item()), 7)

            req2 = dict(req1)
            req2["history"] = {
                "session_id": "s1",
                "step_index": 1,
                "action_exec_horizon": 20,
            }
            resp2 = client.post("/act", json=req2)
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(int(policy.engine.fast_head.rtc_ext_len.item()), 30)
            policy.close()


if __name__ == "__main__":
    unittest.main()
