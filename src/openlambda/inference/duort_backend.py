"""Optional DuoRT CUDA-Graph inference backend for the Lambda0 FastAPI server."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import torch


def parse_cuda_device_id(device: torch.device | str) -> int:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(
            f"DuoRT backend requires a CUDA device ('cuda' or 'cuda:<id>'), got {device!r}."
        )
    return 0 if dev.index is None else int(dev.index)


def parse_image_size_arg(raw: str | int | tuple[int, int] | None) -> int | tuple[int, int] | None:
    """Parse ``None``, ``'448'``, or ``'480x640'`` into ``int`` or ``(height, width)``."""
    if isinstance(raw, bool):
        raise ValueError(f"image_size cannot be bool, got {raw!r}.")
    if raw is None or isinstance(raw, int):
        if isinstance(raw, int) and raw <= 0:
            raise ValueError(f"image_size must be positive, got {raw}.")
        return raw
    if isinstance(raw, tuple):
        if (
            len(raw) != 2
            or isinstance(raw[0], bool)
            or isinstance(raw[1], bool)
            or int(raw[0]) <= 0
            or int(raw[1]) <= 0
        ):
            raise ValueError(f"image_size tuple must be positive (H, W), got {raw!r}.")
        return int(raw[0]), int(raw[1])
    text = str(raw).strip().lower()
    if "x" in text:
        parts = text.split("x")
        if len(parts) != 2:
            raise ValueError(f"Expected '<size>' or '<height>x<width>', got {raw!r}.")
        h, w = int(parts[0]), int(parts[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"image_size dimensions must be positive, got {raw!r}.")
        return h, w
    val = int(text)
    if val <= 0:
        raise ValueError(f"image_size must be positive, got {raw!r}.")
    return val


@dataclass(frozen=True)
class _ActionSpaceContainer:
    specs: dict[int, Any]


@dataclass(frozen=True)
class _PolicyConfigView:
    num_domains: int
    num_actions: int
    state_conditioning_mode: str
    state_discrete_bins: int


class DuoRTLambda0Processor:
    """Forwards decoded images, instruction, and normalized proprioception to DuoRTLambda0Policy."""

    def __call__(
        self,
        *,
        images: Sequence[Any],
        language_instruction: str,
        proprio: torch.Tensor,
        proprio_valid_mask: torch.Tensor | None = None,
        state_conditioning_mode: str | None = None,
        state_discrete_bins: int | None = None,
    ) -> dict[str, Any]:
        del proprio_valid_mask, state_conditioning_mode, state_discrete_bins
        raw_imgs = list(images)
        if not raw_imgs:
            raise ValueError("Expected at least one input image.")
        return {
            "raw_images": raw_imgs,
            "language_instruction": language_instruction,
            "raw_norm_proprio": proprio.detach().to(dtype=torch.float32, device="cpu"),
        }


class DuoRTLambda0Policy:
    """Executes a Lambda0 checkpoint via DuoRT Slow/Fast CUDA Graphs."""

    backend = "duort"
    vlm_dtype = torch.bfloat16

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        action_space_id: int | None = None,
        normalizer_action_space: str | None = None,
        default_embodiment_id: int | None = None,
        num_cameras: int = 1,
        image_size: int | tuple[int, int] | None = None,
        prompt_len: int | None = None,
        inference_steps: int = 10,
        fast_precision: str = "bf16",
        async_slow: bool = False,
        slow_rate_hz: float = 10.0,
        fast_rate_hz: float = 30.0,
        max_slow_age_s: float = 1.0,
        rtc_enabled: bool = False,
    ) -> None:
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(
                f"fast_precision must be 'bf16' or 'fp8', got {fast_precision!r}."
            )
        if int(inference_steps) <= 0:
            raise ValueError(f"inference_steps must be positive, got {inference_steps}.")
        if int(num_cameras) <= 0:
            raise ValueError(f"num_cameras must be positive, got {num_cameras}.")
        if prompt_len is not None and int(prompt_len) < 8:
            raise ValueError(f"prompt_len must be >= 8, got {prompt_len}.")
        if float(slow_rate_hz) <= 0.0 or float(fast_rate_hz) <= 0.0:
            raise ValueError("slow_rate_hz and fast_rate_hz must be positive.")
        if float(max_slow_age_s) <= 0.0:
            raise ValueError("max_slow_age_s must be positive.")
        parsed_img_size = parse_image_size_arg(image_size)

        gpu_id = parse_cuda_device_id(device)
        try:
            import duort
            from duort.models.hub import resolve_checkpoint
            from duort.models.lambda0 import Lambda0Processor as DuoRTNativeLambda0Processor
        except ImportError as exc:
            raise ImportError(
                'The \'duort\' backend requires DuoRT (`pip install --no-build-isolation '
                '"git+https://github.com/duort-project/duort.git"`).'
            ) from exc

        cfg_dict, ckpt_dir = resolve_checkpoint(model_path)
        proc_kwargs: dict[str, Any] = {"num_cameras": int(num_cameras)}
        if parsed_img_size is not None:
            proc_kwargs["image_size"] = parsed_img_size
        if prompt_len is not None:
            proc_kwargs["prompt_len"] = int(prompt_len)
        if default_embodiment_id is not None:
            proc_kwargs["embodiment_id"] = int(default_embodiment_id)
        if action_space_id is not None:
            proc_kwargs["action_space_id"] = int(action_space_id)
        if normalizer_action_space is not None:
            proc_kwargs["embodiment_tag"] = str(normalizer_action_space)

        self._duort_processor = DuoRTNativeLambda0Processor.from_checkpoint(
            cfg_dict,
            ckpt_dir,
            **proc_kwargs,
        )
        # Keep normalization in server.py's DatasetNormalizer so RTC commits normalized chunks once.
        self._duort_processor.normalizer = None
        duort_cfg = self._duort_processor.cfg

        self.device = torch.device(f"cuda:{gpu_id}")
        self.action_space_id = int(duort_cfg.action_space_id)
        self.action_dim = int(duort_cfg.action_dim)
        self.proprio_dim = int(duort_cfg.proprio_dim)
        self.num_cameras = int(duort_cfg.num_cameras)
        self.image_size = tuple(duort_cfg.image_size)
        self.inference_steps = int(inference_steps)
        self.fast_precision = fast_precision
        self.async_slow = bool(async_slow)
        self.max_slow_age_s = float(max_slow_age_s)

        specs_map = {int(s.id): s for s in duort_cfg.action_space_specs}
        self.action_space = _ActionSpaceContainer(specs=specs_map)
        self.max_proprio_dim = max(int(s.proprio_dim) for s in specs_map.values())
        self.config = _PolicyConfigView(
            num_domains=int(duort_cfg.num_domains),
            num_actions=int(duort_cfg.num_actions),
            state_conditioning_mode=str(duort_cfg.state_conditioning_mode),
            state_discrete_bins=int(duort_cfg.state_discrete_bins),
        )

        model_kwargs = dict(self._duort_processor.model_init_kwargs())
        model_kwargs["num_inference_steps"] = self.inference_steps
        model_kwargs["rtc_conditioning_supported"] = bool(rtc_enabled)

        self._lock = threading.Lock()
        self._last_instruction: str | None = None
        self._last_session_id: str | None = None
        self._last_slow_t: float = 0.0
        self._needs_slow_sync = True
        self._closed = False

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
                state=torch.zeros((max(1, self.proprio_dim),), dtype=torch.float32),
            )
            self.engine.start()
        except Exception:
            self.engine.stop()
            raise
        atexit.register(self.close)

    def observe_history(self, history: Any) -> None:
        """Force synchronous VLM refresh across episode resets and session transitions."""
        if not isinstance(history, dict):
            return
        with self._lock:
            sid = history.get("session_id")
            step_idx = history.get("step_index")
            is_new_session = isinstance(sid, str) and sid != self._last_session_id
            if isinstance(sid, str):
                self._last_session_id = sid
            if bool(history.get("reset")) or step_idx == 0 or is_new_session:
                self._needs_slow_sync = True

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.stop()

    @torch.inference_mode()
    def generate_actions(
        self,
        *,
        raw_images: Sequence[Any],
        language_instruction: str,
        raw_norm_proprio: torch.Tensor,
        proprio: torch.Tensor,
        embodiment_id: torch.Tensor,
        action_space_id: torch.Tensor,
        steps: int = 10,
        action_prefix: torch.Tensor | None = None,
        prefix_lengths: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del proprio
        if int(steps) != self.inference_steps:
            raise ValueError(
                f"DuoRT graph was compiled for steps={self.inference_steps}, got steps={steps}."
            )
        if action_space_id.numel() != 1:
            raise ValueError(
                f"action_space_id must contain a single scalar for batch=1, got shape {tuple(action_space_id.shape)}."
            )
        req_space = int(action_space_id.reshape(-1)[0].item())
        if req_space != self.action_space_id:
            raise ValueError(
                f"DuoRT server compiled for action_space_id={self.action_space_id}, got {req_space}."
            )
        if embodiment_id.numel() != 1:
            raise ValueError(
                f"embodiment_id must contain a single scalar for batch=1, got shape {tuple(embodiment_id.shape)}."
            )
        req_emb = int(embodiment_id.reshape(-1)[0].item())
        if not (0 <= req_emb < self.config.num_domains):
            raise ValueError(
                f"embodiment_id must be in [0,{self.config.num_domains}), got {req_emb}."
            )
        if not (1 <= len(raw_images) <= self.num_cameras):
            raise ValueError(
                f"Expected between 1 and {self.num_cameras} camera views, got {len(raw_images)}."
            )

        if action_prefix is None and prefix_lengths is not None:
            raise ValueError("prefix_lengths requires action_prefix.")
        if action_prefix is not None:
            if (
                action_prefix.ndim != 3
                or action_prefix.shape[0] != 1
                or action_prefix.shape[1] > self.config.num_actions
                or action_prefix.shape[2] < self.action_dim
            ):
                raise ValueError(
                    f"action_prefix must have shape [1, <={self.config.num_actions}, >={self.action_dim}], "
                    f"got {tuple(action_prefix.shape)}."
                )
            if prefix_lengths is not None and prefix_lengths.numel() != 1:
                raise ValueError(
                    f"prefix_lengths must contain a single scalar for batch=1, got shape {tuple(prefix_lengths.shape)}."
                )
            p_len = (
                int(action_prefix.shape[1])
                if prefix_lengths is None
                else int(prefix_lengths.reshape(-1)[0].item())
            )
            max_p = int(action_prefix.shape[1])
            if not (0 <= p_len <= max_p):
                raise ValueError(
                    f"prefix_length {p_len} out of range [0, {max_p}]."
                )
        else:
            p_len = 0

        norm_state_1d = raw_norm_proprio.reshape(-1).to(dtype=torch.float32, device="cpu")
        with self._lock:
            fast_head = self.engine.deployment.fast_shards[0]
            fast_head.active_embodiment_id.fill_(req_emb)
            if generator is not None:
                noise = torch.randn(
                    fast_head.base_noise.shape,
                    generator=generator,
                    device=generator.device,
                    dtype=torch.float32,
                )
                fast_head.base_noise.copy_(
                    noise.to(device=fast_head.base_noise.device, dtype=torch.float32)
                )
            else:
                fast_head.base_noise.normal_(0.0, 1.0)

            if action_prefix is not None and p_len > 0:
                fast_head.rtc_ext_prefix.zero_()
                fast_head.rtc_ext_prefix[0, :p_len].copy_(
                    action_prefix[0, :p_len, : self.action_dim].to(
                        device=fast_head.rtc_ext_prefix.device,
                        dtype=torch.float32,
                    )
                )
                fast_head.rtc_ext_len.fill_(p_len)
            else:
                fast_head.rtc_ext_len.zero_()

            if fast_head.base_noise.is_cuda:
                torch.cuda.current_stream(fast_head.base_noise.device).synchronize()

            now = time.monotonic()
            stale_slow = (now - self._last_slow_t) >= self.max_slow_age_s
            wait_slow = (
                (not self.async_slow)
                or self._needs_slow_sync
                or stale_slow
                or (language_instruction != self._last_instruction)
            )
            push_slow = wait_slow or bool(self.engine.should_refresh_slow(0))
            proc = self._duort_processor.preprocess_observation(
                {
                    "images": list(raw_images),
                    "proprio": norm_state_1d,
                    "language_instruction": language_instruction,
                },
                slow_obs_shape=self.engine.slow_obs_shape if push_slow else (),
                fast_obs_shape=self.engine.fast_obs_shape,
                fast_obs_is_noise=False,
            )
            if push_slow:
                self.engine.set_prompt(language_instruction, state=proc.norm_state)
                self._last_instruction = language_instruction
                self._last_slow_t = now
            chunk = self.engine.infer_chunk(
                proc.slow_obs if push_slow else None,
                proc.fast_obs,
                wait_slow=wait_slow,
                cpu=True,
            )
            self._needs_slow_sync = False

        actions = self._duort_processor.postprocess_actions(chunk)
        if actions.ndim == 2:
            actions = actions.unsqueeze(0)
        return actions.to(dtype=torch.float32)
