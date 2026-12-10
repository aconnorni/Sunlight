from collections import deque
from pynput import keyboard, mouse
from typing import Dict, List, Optional, Set, Tuple

import os
import threading
import time
import cv2
import mss
import numpy as np
import pygetwindow as gw

def select_window(preferred_substring: Optional[str] = None) -> Dict[str, int]:
    """List open windows with non-empty titles and return a region dict for mss"""
    titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()]
    unique_titles = list(dict.fromkeys(titles))

    if not unique_titles:
        raise RuntimeError("No titled windows found. Open your game window first.")

    if preferred_substring:
        matches = [t for t in unique_titles if preferred_substring.lower() in t.lower()]
        if len(matches) == 1:
            print(f"[Sunlight::Window] Auto-selected: '{matches[0]}'")
            return get_window_region(matches[0])
        if len(matches) > 1:
            unique_titles = matches

    print("\nAvailable Windows:")
    for idx, title in enumerate(unique_titles):
        print(f"  [{idx}] {title}")

    while True:
        choice = input("\nSelect window number (or press for Enter for [0]): ").strip()
        if choice == "":
            chosen_title = unique_titles[0]
            break
        if choice.isdigit() and 0 <= int(choice) < len(unique_titles):
            chosen_title = unique_titles[int(choice)]
            break
        print("Invalid selection. Enter a valid number")

    print(f"[Sunlight::Window] Selected: '{chosen_title}'")
    return get_window_region(chosen_title)

def get_window_region(window_title: str) -> Dict[str, int]:
    """Return current bounding box for a window title"""
    wins = [w for w in gw.getWindowsWithTitle(window_title) if w.width > 0 and w.height > 0]
    if not wins:
        raise RuntimeError(f"Window '{window_title}' is no longer available or is minimized")
    w = wins[0]
    return {
        "top": int(w.top),
        "left": int(w.left),
        "width": int(w.width),
        "height": int(w.height)
    }

class InputTracker:
    """Thread-safe tracker for currently held keyboard keys and mouse buttons"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held_keys: Set[str] = set()
        self._held_mouse: Set[str] = set()
        self._last_pos: Optional[Tuple[float, float]] = None
        self._dx: float = 0.0
        self._dy: float = 0.0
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
                self._last_pos = None
                self._dx = 0.0
                self._dy = 0.0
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

    def on_move(self, x: float, y: float) -> None:
        with self._lock:
            if self._last_pos is None:
                self._last_pos = (float(x), float(y))
                return
            dx = float(x) - self._last_pos[0]
            dy = float(y) - self._last_pos[1]
            self._last_pos = (float(x), float(y))

            if self._recording and abs(dx) < 500.0 and abs(dy) < 500.0 and self._recording:
                self._dx = dx
                self._dy = dy
            
    def snapshot_inputs(self) -> Set[str]:
        with self._lock:
            return set(self._held_keys) | set(self._held_mouse)

    def consume_mouse_delta(self) -> Tuple[float, float]:
        with self._lock:
            dx, dy = self._dx, self._dy
            self._dx = 0.0
            self._dy = 0.0
            return dx, dy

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
    dxs: List[float],
    dys: List[float],
    action_labels: List[str],
    output_dir: str,
    episode_idx: int,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    arr_frames = np.stack(frames, axis=0).astype(np.uint8)
    arr_actions = np.array(actions, dtype=np.int64)
    arr_dx = np.array(dxs, dtype=np.float32)
    arr_dy = np.array(dys, dtype=np.float32)
    arr_labels = np.array(action_labels, dtype=object)

    path = os.path.join(output_dir, f"episode_{episode_idx:04d}.npz")
    np.savez_compressed(
        path,
        frames=arr_frames,
        actions=arr_actions,
        mouse_dx=arr_dx,
        mouse_dy=arr_dy,
        action_labels=arr_labels
    )
    print(f"[Saved] {path} -> frames={arr_frames.shape}, actions={arr_actions.shape}")
    return path

def record_gameplay(
    window_title: Optional[str] = "Minecraft 26.3",
    target_fps: int = 15,
    frame_size: Tuple[int, int] = (84, 84),
    action_map: Optional[List[str]] = None,
    output_dir: str = "bc_dataset",
    max_chunk_frames: int = 1800,
) -> None:
    if action_map is None:
        action_map = ["w", "a", "s", "d", "space", "mouse_left"]

    action_labels = ["noop"] + action_map
    region = select_window(preferred_substring=window_title)
    
    tracker = InputTracker()

    kb_listener = keyboard.Listener(
        on_press=tracker.on_press,
        on_release=tracker.on_release,
    )
    mouse_listener = mouse.Listener(
        on_click=tracker.on_click,
        on_move=tracker.on_move
    )
    kb_listener.start()
    mouse_listener.start()

    tick_interval = 1.0 / target_fps
    out_w, out_h = frame_size

    buf_frames: List[np.ndarray] = []
    buf_actions: List[int] = []
    buf_dx: List[float] = []
    buf_dy: List[float] = []
    episode_idx = 0
    was_recording = False

    print("Controls: [F9] Pause/Resume recording | [F10] Discard last 5s | [Esc] Quit & Save")

    try:
        with mss.mss() as sct:
            while True:
                loop_start = time.perf_counter()

                recording, discard, stop = tracker.poll_flags()
                if stop:
                    break

                if was_recording and not recording and len(buf_frames) > 0:
                    save_episode_chunk(buf_frames, buf_actions, buf_dx, buf_dy, action_labels, output_dir, episode_idx)
                    episode_idx += 1
                    buf_frames.clear()
                    buf_actions.clear()
                    buf_dx.clear()
                    buf_dy.clear()
                was_recording = recording

                if discard and len(buf_frames) > 0:
                    drop_count = min(len(buf_frames), target_fps * 5)
                    del buf_frames[-drop_count:]
                    del buf_actions[-drop_count:]
                    del buf_dx[-drop_count:]
                    del buf_dy[-drop_count:]
                    print(f"[Sunlight::Recorder] Dropped {drop_count} frames. Remaining in buffer: {len(buf_frames)}")

                if recording:
                    dx, dy = tracker.consume_mouse_delta()
                    raw = np.asarray(sct.grab(region), dtype=np.uint8)
                    gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
                    resized = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    held = tracker.snapshot_inputs()
                    action_id = encode_action(held, action_map)

                    buf_frames.append(resized)
                    buf_actions.append(action_id)
                    buf_dx.append(dx)
                    buf_dy.append(dy)

                    if len(buf_frames) >= max_chunk_frames:
                        save_episode_chunk(buf_frames, buf_actions, buf_dx, buf_dy, action_labels, output_dir, episode_idx)
                        episode_idx += 1
                        buf_frames.clear()
                        buf_actions.clear()
                        buf_dx.clear()
                        buf_dy.clear()
                else:
                    tracker.consume_mouse_delta()

                elapsed = time.perf_counter() - loop_start
                sleep_for = tick_interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
    finally:
        if len(buf_frames) > 0:
            save_episode_chunk(buf_frames, buf_actions, buf_dx, buf_dy, action_labels, output_dir, episode_idx)
        kb_listener.stop()
        mouse_listener.stop()
        print("[Sunlight::Recorder] Clean shutdown complete.")

if __name__ == "__main__":
    GAME_REGION = {"top": 100, "left": 100, "width": 1280, "height": 720}
    record_gameplay(
        window_title="Minecraft 26.3",
        target_fps=15,
        frame_size=(84, 84),
        action_map=["w", "a", "s", "d", "space", "mouse_left"],
        output_dir="bc_dataset"
    )