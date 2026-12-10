from typing import Dict, List, Optional, Tuple
from collections import deque
from pynput import keyboard, mouse

import threading
import time
import cv2
import mss
import torch
import torch.nn as nn
import pygetwindow as gw
import numpy as np


class MultiHeadGameCNN(nn.Module):
    """Must match the architecture saved in bc_model.pt."""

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
        return self.action_head(h), self.mouse_head(h)


class MinecraftInputExecutor:
    """Executes discrete keys/clicks and relative mouse deltas with safe cleanup."""

    def __init__(self, action_labels: List[str]) -> None:
        self.action_labels = action_labels
        self.kb = keyboard.Controller()
        self.ms = mouse.Controller()
        self.held_key: Optional[str] = None
        self.mouse_left_held: bool = False

    @staticmethod
    def _to_pynput_key(token: str):
        if token == "space":
            return keyboard.Key.space
        if token == "shift":
            return keyboard.Key.shift
        if token == "ctrl":
            return keyboard.Key.ctrl
        return token

    def release_all(self) -> None:
        if self.held_key is not None:
            try:
                self.kb.release(self._to_pynput_key(self.held_key))
            except Exception:
                pass
            self.held_key = None

        if self.mouse_left_held:
            try:
                self.ms.release(mouse.Button.left)
            except Exception:
                pass
            self.mouse_left_held = False

    def apply_action(self, action_idx: int, dx_px: int, dy_px: int) -> None:
        label = self.action_labels[action_idx] if 0 <= action_idx < len(self.action_labels) else "noop"

        if label == "mouse_left":
            if self.held_key is not None:
                self.kb.release(self._to_pynput_key(self.held_key))
                self.held_key = None
            if not self.mouse_left_held:
                self.ms.press(mouse.Button.left)
                self.mouse_left_held = True
        else:
            if self.mouse_left_held:
                self.ms.release(mouse.Button.left)
                self.mouse_left_held = False

            desired_key = None if label == "noop" else label
            if desired_key != self.held_key:
                if self.held_key is not None:
                    self.kb.release(self._to_pynput_key(self.held_key))
                if desired_key is not None:
                    self.kb.press(self._to_pynput_key(desired_key))
                self.held_key = desired_key

        if dx_px != 0 or dy_px != 0:
            self.ms.move(dx_px, dy_px)


class KillSwitchState:
    """Thread-safe F8 toggle and Esc quit state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ai_enabled = False  # Always start paused for safety
        self.quit_requested = False

    def on_press(self, key) -> None:
        with self._lock:
            if key == keyboard.Key.f8:
                self.ai_enabled = not self.ai_enabled
                status = "ENABLED (AI controlling)" if self.ai_enabled else "PAUSED (Human control)"
                print(f"\n[Kill-Switch F8] AI {status}")
            elif key == keyboard.Key.esc:
                self.quit_requested = True
                self.ai_enabled = False
                print("\n[Kill-Switch Esc] Exiting...")

    def snapshot(self) -> Tuple[bool, bool]:
        with self._lock:
            return self.ai_enabled, self.quit_requested

    def force_pause(self, reason: str) -> None:
        with self._lock:
            if self.ai_enabled:
                self.ai_enabled = False
                print(f"\n[Safety Pause] {reason} -> AI paused.")


def get_target_window(substring: str = "Minecraft 26.3"):
    wins = [w for w in gw.getAllWindows() if substring.lower() in (w.title or "").lower() and w.width > 0 and w.height > 0]
    if not wins:
        raise RuntimeError(f"No visible window matching '{substring}' found.")
    return wins[0]


def is_target_window_focused(substring: str = "Minecraft 26.3") -> bool:
    try:
        active = gw.getActiveWindow()
        if active is None or not active.title:
            return False
        return substring.lower() in active.title.lower()
    except Exception:
        return False


def run_live_inference(
    checkpoint_path: str = "bc_model.pt",
    window_substring: str = "Minecraft 26.3",
    target_fps: int = 15,
    frame_size: Tuple[int, int] = (84, 84),
    action_labels: Optional[List[str]] = None,
    max_step_px: int = 120,
) -> None:
    if action_labels is None:
        action_labels = ["noop", "w", "a", "s", "d", "space", "mouse_left"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    num_actions = int(ckpt.get("num_actions", len(action_labels)))
    mouse_scale = float(ckpt.get("mouse_scale", 50.0))

    model = MultiHeadGameCNN(in_channels=4, num_actions=num_actions).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    win = get_target_window(window_substring)
    region: Dict[str, int] = {
        "top": int(win.top),
        "left": int(win.left),
        "width": int(win.width),
        "height": int(win.height),
    }

    kill_state = KillSwitchState()
    executor = MinecraftInputExecutor(action_labels)
    kb_listener = keyboard.Listener(on_press=kill_state.on_press)
    kb_listener.start()

    frame_stack: deque = deque(maxlen=4)
    out_w, out_h = frame_size
    tick_interval = 1.0 / target_fps

    print(f"Loaded '{checkpoint_path}' on {device} (mouse_scale={mouse_scale})")
    print(f"Target window: '{win.title}' -> {region}")
    print("Controls: [F8] Toggle AI ON/OFF (starts OFF) | [Esc] Quit & release inputs")

    try:
        with mss.mss() as sct:
            while True:
                t0 = time.perf_counter()
                ai_enabled, quit_requested = kill_state.snapshot()
                if quit_requested:
                    break

                try:
                    cur_win = get_target_window(window_substring)
                    region = {
                        "top": int(cur_win.top),
                        "left": int(cur_win.left),
                        "width": int(cur_win.width),
                        "height": int(cur_win.height),
                    }
                except RuntimeError:
                    executor.release_all()
                    kill_state.force_pause("Target window lost")
                    time.sleep(tick_interval)
                    continue

                raw = np.asarray(sct.grab(region), dtype=np.uint8)
                gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
                resized = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_AREA)
                frame_stack.append(resized.astype(np.float32) / 255.0)

                focused = is_target_window_focused(window_substring)
                if ai_enabled and not focused:
                    executor.release_all()
                    kill_state.force_pause("Minecraft lost focus")
                    ai_enabled = False

                if ai_enabled and len(frame_stack) == 4:
                    # Shape: (1, 4, H, W)
                    obs_np = np.stack(list(frame_stack), axis=0)[None, ...]
                    obs_t = torch.from_numpy(obs_np).to(device)

                    with torch.no_grad():
                        logits, pred_mouse = model(obs_t)
                        action_idx = int(logits.argmax(dim=1).item())
                        raw_dx = float(pred_mouse[0, 0].item()) * mouse_scale
                        raw_dy = float(pred_mouse[0, 1].item()) * mouse_scale

                    dx_px = int(np.clip(round(raw_dx), -max_step_px, max_step_px))
                    dy_px = int(np.clip(round(raw_dy), -max_step_px, max_step_px))
                    executor.apply_action(action_idx, dx_px, dy_px)
                else:
                    executor.release_all()

                elapsed = time.perf_counter() - t0
                if elapsed < tick_interval:
                    time.sleep(tick_interval - elapsed)
    finally:
        executor.release_all()
        kb_listener.stop()
        print("[Runner] All inputs released and shutdown complete.")


if __name__ == "__main__":
    run_live_inference(
        checkpoint_path="bc_model.pt",
        window_substring="Minecraft 26.3",
        target_fps=15,
        frame_size=(84, 84),
        action_labels=["noop", "w", "a", "s", "d", "space", "mouse_left"],
        max_step_px=120,
    )