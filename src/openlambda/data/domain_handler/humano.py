"""Random-access reader for HUMANO LeRobot v2.1 G1 SONIC + Dex3 episodes."""

from __future__ import annotations

import json
import random
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from lambda0.data.normalization import DatasetNormalizer
from lambda0.models.action_specs import get_action_space_spec

from .base import DomainHandler
from ..video import decode

ACTION_SPACE = "robot_sonic_dex3"
COORDINATE_CONTRACT = "humano_g1_sonic_dex3_v1"
NORMALIZATION_CONTRACT = "quantile_q01_q99_v1"
PROPRIO_DIM = 46
ACTION_DIM = 78


def _list_col(column, width: int, name: str) -> np.ndarray:
    array = column.combine_chunks()
    if array.null_count:
        raise ValueError(f"{name} contains null values.")
    values = array.values.to_numpy(zero_copy_only=False)
    if values.size != len(array) * width:
        raise ValueError(
            f"{name} must contain {width} values per row, got {values.size} across {len(array)} rows."
        )
    matrix = np.asarray(values, dtype=np.float32).reshape(len(array), width)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values.")
    return matrix


def load_humano_parquet(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (state[N,46], action[N,78], task_index[N]) from a HUMANO v2.1 Parquet."""
    cols = [
        "observation.state",
        "observation.projected_gravity",
        "action.motion_token",
        "teleop.left_hand_joints",
        "teleop.right_hand_joints",
        "task_index",
    ]
    table = pq.read_table(path, columns=cols, memory_map=True)
    state43 = _list_col(table["observation.state"], 43, "observation.state")
    grav3 = _list_col(table["observation.projected_gravity"], 3, "observation.projected_gravity")
    state = np.concatenate([state43, grav3], axis=1)
    motion64 = _list_col(table["action.motion_token"], 64, "action.motion_token")
    left7 = _list_col(table["teleop.left_hand_joints"], 7, "teleop.left_hand_joints")
    right7 = _list_col(table["teleop.right_hand_joints"], 7, "teleop.right_hand_joints")
    action = np.concatenate([motion64, left7, right7], axis=1)
    task_indices = np.asarray(table["task_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
    return state, action, task_indices


class HumanoEpisodeHandler(DomainHandler):
    """Emit 46D G1+Dex3 proprio and 78D SONIC+Dex3 actions from HUMANO LeRobot v2.1."""

    def __init__(self, meta: dict, num_views: int) -> None:
        super().__init__(meta, num_views)
        self.spec = get_action_space_spec(meta["action_space"])
        if self.spec.name != ACTION_SPACE or self.spec.action_dim != ACTION_DIM or self.spec.proprio_dim != PROPRIO_DIM:
            raise ValueError(f"HumanoEpisodeHandler requires {ACTION_SPACE} (46D/78D), got {self.spec}.")
        self.root = Path(str(meta["root_path"]))
        self.task_map: dict[int, str] = {}
        tasks_file = self.root / "meta" / "tasks.jsonl"
        if tasks_file.is_file():
            for line in tasks_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.task_map[int(entry["task_index"])] = str(entry["task"]).strip()
        normalization_path = meta.get("normalization_path")
        normalization_contract = meta.get("normalization_contract")
        if (normalization_path is None) != (normalization_contract is None):
            raise ValueError("normalization_path and normalization_contract must be declared together.")
        self.normalizer = None
        if normalization_path is not None:
            path = Path(str(normalization_path))
            if not path.is_absolute():
                path = self.root / path
            self.normalizer = DatasetNormalizer(
                path,
                str(meta["dataset_name"]),
                expected_action_space=self.spec.name,
                expected_coordinate_contract=str(meta["coordinate_contract"]),
                expected_normalization_contract=str(normalization_contract),
                action_dim=self.spec.action_dim,
                proprio_dim=self.spec.proprio_dim,
            )

    def _load_episode(self, traj_idx: int):
        item = self.meta["datalist"][traj_idx]
        episode_index = int(item["episode_index"])
        chunk = episode_index // int(self.meta.get("chunks_size", 1000))
        parquet_path = self.root / self.meta["data_path"].format(
            episode_chunk=chunk,
            episode_index=episode_index,
        )
        video_path = self.root / self.meta["video_path"].format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key="observation.images.ego_view",
        )
        state, action, task_indices = load_humano_parquet(parquet_path)
        return item, video_path, state, action, task_indices

    def _instruction_at(
        self,
        item: dict,
        task_indices: np.ndarray,
        index: int,
        lang_aug_map: dict[str, list[str]] | None,
    ) -> str:
        tidx = int(task_indices[index])
        task = self.task_map.get(tidx)
        if not task:
            tasks = item.get("tasks")
            task = str(tasks[0]).strip() if tasks else "Perform the humanoid manipulation task."
        return (
            random.choice(lang_aug_map[task])
            if lang_aug_map and task in lang_aug_map
            else task
        )

    def candidate_timestep_count(
        self,
        episode_index: int,
        *,
        num_actions: int,
    ) -> int:
        if num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        length = int(self.meta["datalist"][episode_index]["length"])
        return max(0, length)

    def _build_sample(
        self,
        *,
        index: int,
        frame: np.ndarray,
        state: np.ndarray,
        action: np.ndarray,
        instruction: str,
        num_actions: int,
        image_aug,
    ) -> dict:
        frame_count = len(state)
        # HUMANO v1 predicts action offsets 0/fps .. (H-1)/fps starting at current observation.
        future_indices = np.minimum(
            np.arange(index, index + num_actions, dtype=np.int64),
            frame_count - 1,
        )
        image = image_aug(Image.fromarray(frame))
        views = [image] + [
            torch.zeros_like(image) for _ in range(max(0, self.num_views - 1))
        ]
        image_mask = torch.zeros(self.num_views, dtype=torch.bool)
        image_mask[0] = True
        proprio = state[index].copy()
        target_action = action[future_indices].copy()
        proprio_valid = np.ones(self.spec.proprio_dim, dtype=bool)
        target_valid = np.ones((num_actions, self.spec.action_dim), dtype=bool)
        if self.normalizer is not None:
            proprio = self.normalizer.normalize_proprio(proprio, proprio_valid)
            target_action = self.normalizer.normalize_action(target_action, target_valid)
        return {
            "language_instruction": instruction,
            "image_input": torch.stack(views),
            "image_mask": image_mask,
            "proprio": torch.from_numpy(proprio),
            "proprio_valid_mask": torch.from_numpy(proprio_valid),
            "action": torch.from_numpy(target_action),
            "action_valid_mask": torch.from_numpy(target_valid),
            "sample_index": index,
        }

    def sample_episode(
        self,
        episode_index: int,
        *,
        num_actions: int,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
        sample_index: int | None = None,
    ) -> dict | None:
        item, video_path, state, action, task_indices = self._load_episode(episode_index)
        if len(state) < 1:
            return None
        if sample_index is None:
            index = random.randrange(len(state))
        else:
            index = int(sample_index)
            if not 0 <= index < len(state):
                raise IndexError(f"Sample index {index} outside [0,{len(state) - 1}).")
        frame = decode(video_path, [index])[0]
        instruction = self._instruction_at(item, task_indices, index, lang_aug_map)
        return self._build_sample(
            index=index,
            frame=frame,
            state=state,
            action=action,
            instruction=instruction,
            num_actions=num_actions,
            image_aug=image_aug,
        )

    def iter_episode(
        self,
        traj_idx: int,
        *,
        num_actions: int,
        training: bool,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
        **kwargs,
    ):
        item, video_path, state, action, task_indices = self._load_episode(traj_idx)
        frame_count = len(state)
        if frame_count < 1:
            return
        container = av.open(str(video_path), options={"threads": "2"})
        decoded = 0
        try:
            for index, frame in enumerate(container.decode(video=0)):
                decoded = index + 1
                if index >= frame_count:
                    break
                instruction = self._instruction_at(item, task_indices, index, lang_aug_map)
                yield self._build_sample(
                    index=index,
                    frame=frame.to_ndarray(format="rgb24"),
                    state=state,
                    action=action,
                    instruction=instruction,
                    num_actions=num_actions,
                    image_aug=image_aug,
                )
        finally:
            container.close()
        if decoded < frame_count:
            raise ValueError(f"Video ended at frame {decoded}, expected {frame_count}: {video_path}")

    def iter_validation_episode(
        self,
        episode_index: int,
        *,
        num_actions: int,
        samples_per_episode: int,
        image_aug,
        lang_aug_map: dict[str, list[str]] | None,
    ):
        if samples_per_episode <= 0:
            raise ValueError("samples_per_episode must be positive.")
        item, video_path, state, action, task_indices = self._load_episode(episode_index)
        frame_count = len(state)
        if frame_count < 1:
            return
        sample_count = min(samples_per_episode, frame_count)
        offsets = np.minimum(
            ((np.arange(sample_count, dtype=np.float64) + 0.5) * frame_count / sample_count).astype(np.int64),
            frame_count - 1,
        )
        indices = [int(offset) for offset in offsets]
        frames = decode(video_path, indices)
        for index, frame in zip(indices, frames, strict=True):
            instruction = self._instruction_at(item, task_indices, index, None)
            yield self._build_sample(
                index=index,
                frame=frame,
                state=state,
                action=action,
                instruction=instruction,
                num_actions=num_actions,
                image_aug=image_aug,
            )


__all__ = ["HumanoEpisodeHandler", "load_humano_parquet"]
