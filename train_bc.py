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

class MultiHeadGameCNN(nn.Module):
    """Nature-DQN style conv backbone with discrete action + continuous (dx, dy) heads."""

    def __init__(self, in_channels: int, num_actions: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        feat_dim = 64 * 7 * 7
        self.shared_fc = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(512, num_actions)
        self.mouse_head = nn.Linear(512, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared_fc(self.conv(x))
        action_logits = self.action_head(h)
        mouse_delta = self.mouse_head(h)
        return action_logits, mouse_delta


def train_bc(
    dataset_dir: str = "bc_dataset",
    num_actions: int = 7,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    mouse_loss_weight: float = 1.0,
    save_path: str = "bc_model.pt",
) -> None:
    paths = sorted(glob.glob(os.path.join(dataset_dir, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in '{dataset_dir}'.")

    split_idx = max(1, int(len(paths) * 0.8)) if len(paths) > 1 else len(paths)
    train_paths = paths[:split_idx]
    val_paths = paths[split_idx:] if len(paths) > 1 else paths

    train_ds = FrameStackBCDataset(train_paths, stack_size=4)
    val_ds = FrameStackBCDataset(val_paths, stack_size=4)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiHeadGameCNN(in_channels=4, num_actions=num_actions).to(device)

    action_criterion = nn.CrossEntropyLoss()
    mouse_criterion = nn.SmoothL1Loss(beta=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"Device: {device} | Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, act, m_target in train_loader:
            x = x.to(device)
            act = act.to(device)
            m_target = m_target.to(device)

            optimizer.zero_grad()
            logits, pred_mouse = model(x)
            loss_act = action_criterion(logits, act)
            loss_mouse = mouse_criterion(pred_mouse, m_target)
            loss = loss_act + mouse_loss_weight * loss_mouse

            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(act)

        tr_loss /= max(1, len(train_ds))

        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for x, act, m_target in val_loader:
                x = x.to(device)
                act = act.to(device)
                m_target = m_target.to(device)

                logits, pred_mouse = model(x)
                loss = action_criterion(logits, act) + mouse_loss_weight * mouse_criterion(pred_mouse, m_target)
                val_loss += loss.item() * len(act)
                correct += (logits.argmax(dim=1) == act).sum().item()

        val_loss /= max(1, len(val_ds))
        val_acc = 100.0 * correct / max(1, len(val_ds))
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Val Action Acc: {val_acc:.1f}%")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_actions": num_actions,
            "mouse_scale": MOUSE_SCALE,
        },
        save_path,
    )
    print(f"[Saved checkpoint] {save_path}")


if __name__ == "__main__":
    train_bc(
        dataset_dir="bc_dataset",
        num_actions=7,
        epochs=20,
        batch_size=32,
        lr=1e-4,
        mouse_loss_weight=1.0,
        save_path="bc_model.pt",
    )