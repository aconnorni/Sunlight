from typing import Any, List, Tuple
from torch.utils.data import DataLoader, Dataset

import glob
import os
import torch
import numpy as np
import torch.nn as nn

MOUSE_SCALE = 50.0

class FrameStackBCDataset(Dataset):
    """Builds 4-frame stacks strictly within individual episodes"""

    def __init__(self, npz_paths: List[str], stack_size: int = 4, mouse_scale: float = MOUSE_SCALE) -> None:
        self.stack_size = stack_size
        self.mouse_scale = mouse_scale
        self.episodes: List[dict] = []
        self.index: List[Tuple[int, int]] = []

        for ep_idx, path in enumerate(sorted(npz_paths)):
            data = np.load(path, allow_pickle=True)
            frames = data["frames"]
            actions = data["actions"]

            if "mouse_dx" in data and "mouse_dy" in data:
                dx = data["mouse_dx"].astype(np.float32)
                dy = data["mouse_dy"].astype(np.float32)
            else:
                dx = np.zeros(len(actions), dtype=np.float32)
                dy = np.zeros(len(actions), dtype=np.float32)

            if len(frames) < stack_size:
                continue

            self.episodes.append({
                "frames": frames,
                "actions": actions,
                "dx": dx,
                "dy": dy
            })
            for t in range(stack_size - 1, len(frames)):
                self.index.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]

        start = t - self.stack_size + 1
        stack = ep["frames"][start : t + 1].astype(np.float32) / 255.0
        action = int(ep["actions"][t])

        norm_dx = np.clip(ep["dx"][t] / self.mouse_scale, -1.0, 1.0)
        norm_dy = np.clip(ep["dy"][t] / self.mouse_scale, -1.0, 1.0)
        mouse_target = np.array([norm_dx, norm_dy], dtype=np.float32)

        return (
            torch.from_numpy(stack),
            torch.tensor(action, dtype=torch.long),
            torch.from_numpy(mouse_target),
        )