from collections import deque
from pynput import keyboard, mouse
from typing import Dict, List, Set, Tuple

import os
import threading
import time
import cv2
import mss
import numpy as np

class InputTracker:
    """Thread-safe tracker for currently held keyboard keys and mouse buttons"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held_keys: Set[str] = set()
        self._held_mouse: Set[str] = set()
        self._recording = False
        self._discard_requested = False
        self._stop_requested = False

    @staticmethod
    def _normalize_key(key) -> str:
        try:
            if hasattr(key, "char") and key.char is not None:
                return key.char.lower()
        except AttributeError:
            pass
        return str(key).replace("Key.", "").lower()

    def on_press(self, key) -> None:
        name = self._normalize_key(key)
        with self._lock:
            if name == "f9":
                self._recording = not self._recording
                state = "STARTED" if self._recording else "PAUSED"
                print(f"\n[Sunlight::Recorder] Recording {state}")
                return
            if name == "f10":
                self._discard_requested = True
                print("\n[Sunlight::Recorder] Discarding last 5 seconds...")
                return
            if name == "esc":
                self._stop_requested = True
                print("\n[Sunlight::Recorder] Stop requested (Esc)...")
                return
            self._held_keys.add(name)

    def on_release(self, key) -> None:
        name = self._normalize_key(key)
        with self._lock:
            self._held_keys.discard(name)

    def on_click(self, x: int, y: int, button, pressed: bool) -> None:
        btn_name = f"mouse_{str(button).replace('Button', '').lower()}"
        with self._lock:
            if pressed:
                self._held_mouse.add(btn_name)
            else:
                self._held_mouse.discard(btn_name)

    def snapshot_inputs(self) -> Set[str]:
        with self._lock:
            return set(self._held_keys) | set(self._held_mouse)

    def poll_flags(self) -> Tuple[bool, bool, bool]:
        with self._lock:
            discard = self._discard_requested
            self._discard_requested = False
            return self._recording, discard, self._stop_requested

def encode_action(held: Set[str], action_map: List[str]) -> int:
    """
    Maps held inputs to a single discrete action index.
    Index 0 is reserved for 'noop' (no tracked action held).
    Priority order matches 'action_map' if multiple tracked inputs are held.
    """
    for idx, token in enumerate(action_map, start=1):
        if token in held:
            return idx
    return 0

def save_episode_chunk(
    frames: List[np.ndarray],
    actions: List[int],
    action_labels: List[str],
    output_dir: str,
    episode_idx: int,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    arr_frames = np.stack(frames, axis=0).astype(np.uint8)
    arr_actions = np.array(actions, dtype=np.int64)
    arr_labels = np.array(action_labels, dtype=object)

    path = os.path.join(output_dir, f"episode_{episode_idx:04d}.npz")
    np.savez_compressed(
        path,
        frames=arr_frames,
        actions=arr_actions,
        action_labels=arr_labels
    )
    print(f"[Saved] {path} -> frames={arr_frames.shape}, actions={arr_actions.shape}")
    return path