"""Run scripts/rollout.py unchanged and record what happens in every counted episode.

All command-line flags go to scripts/rollout.py. The only addition is an observer around the
environment's reset and step. It writes to $ROLLOUT_RECORD_DIR (must not contain a recording yet):

    ep_000.mp4  front and wrist camera side by side, 30 fps, the images the policy receives
    ep_000.npz  one row per step, taken before the step is executed: cup positions, hand position
                (env-local, m), joint positions, and the action about to be applied

It only reads the observations and the scene state: nothing is written to the simulation and no
random numbers are drawn, so the rollout itself is the one scripts/rollout.py would run alone.

Usage (simulator shell, repository root):
    ROLLOUT_RECORD_DIR=outputs/rollout_record/act_it1 python cp_tools/rollout_record.py \
        --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=... \
        --device=cuda --enable_cameras --headless --eval_rounds=100 --seed=42
Set ROLLOUT_RECORD_VIDEO=0 to skip the videos.
"""
from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAMERAS = ("front", "wrist")
FRAME_STRIDE = 2  # 60 Hz control, cameras refresh at 30 Hz
HAND_BODY = "panda_hand"


def to_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class VideoWriter:
    """Pipes RGB frames to the system ffmpeg."""

    def __init__(self, path: Path, width: int, height: int, fps: int = 30):
        # Isaac Sim's library paths can break the system ffmpeg.
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE, env=env)

    def write(self, frame: np.ndarray) -> None:
        self._proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            print(f"[record] warning: ffmpeg exited with {self._proc.returncode}", flush=True)


class Episode:
    def __init__(self, index: int, out: Path, video: bool):
        self.index, self.out, self.video = index, out, video
        self.rows: dict[str, list[np.ndarray]] = {}
        self.writer: VideoWriter | None = None

    def add_state(self, state: dict[str, np.ndarray]) -> None:
        for key, value in state.items():
            self.rows.setdefault(key, []).append(value.copy())

    def add_frame(self, images: list[np.ndarray]) -> None:
        if not self.video:
            return
        frame = np.concatenate(images, axis=1)
        if self.writer is None:
            self.writer = VideoWriter(self.out / f"ep_{self.index:03d}.mp4", frame.shape[1], frame.shape[0])
        self.writer.write(frame)

    def finish(self, terminated: bool, truncated: bool) -> None:
        if self.writer is not None:
            self.writer.close()
        if not self.rows:  # reset again before the first step: nothing happened
            (self.out / f"ep_{self.index:03d}.mp4").unlink(missing_ok=True)
            return
        np.savez_compressed(self.out / f"ep_{self.index:03d}.npz", episode=self.index, terminated=terminated,
                            truncated=truncated, **{k: np.stack(v) for k, v in self.rows.items()})


class RolloutObserver:
    """Wraps reset, step and close of one ManagerBasedRLEnv instance."""

    def __init__(self, env, out: Path, video: bool = True):
        self.env, self.out, self.video = env, out, video
        self.episodes: dict[int, Episode] = {}  # env id -> running episode
        self.steps = 0
        self._reset, self._step, self._close = env.reset, env.step, env.close
        env.reset, env.step, env.close = self.reset, self.step, self.close

    def _state(self) -> dict[str, np.ndarray]:
        scene = self.env.scene
        origins = to_numpy(scene.env_origins)
        robot = scene["robot"]
        hand = robot.body_names.index(HAND_BODY)
        state = {name: to_numpy(scene[name].data.root_pos_w) - origins for name in self.env.cfg.tracked_object_names}
        state["hand"] = to_numpy(robot.data.body_pos_w[:, hand]) - origins
        state["joint_pos"] = to_numpy(robot.data.joint_pos)
        return state

    def _add_frames(self, obs: dict) -> None:
        if not self.video or not self.episodes:
            return
        images = [to_numpy(obs["policy"][cam]).astype(np.uint8) for cam in CAMERAS]
        for env_id, episode in self.episodes.items():
            episode.add_frame([img[env_id] for img in images])

    def episode_ids(self):
        """Index of the episode that each env has just started."""
        return getattr(self.env, "_rollout_episode_ids", range(self.env.num_envs))

    def reset(self, *args, **kwargs):
        # Episodes still open here were aborted (manual reset); keep what was recorded.
        self._finish_all()
        result = self._reset(*args, **kwargs)
        self.episodes = {env_id: Episode(int(index), self.out, self.video)
                         for env_id, index in enumerate(self.episode_ids())}
        self.steps = 0
        self._add_frames(result[0])
        return result

    def step(self, action):
        state = self._state() | {"action": to_numpy(action)}
        for env_id, episode in self.episodes.items():
            episode.add_state({k: v[env_id] for k, v in state.items()})
        result = self._step(action)
        self.steps += 1
        obs, _, terminated, truncated, _ = result
        # The environment has already reset a finished env, so its new observation is not part of the episode.
        for env_id in list(self.episodes):
            if bool(terminated[env_id]) or bool(truncated[env_id]):
                self.episodes.pop(env_id).finish(bool(terminated[env_id]), bool(truncated[env_id]))
        if self.steps % FRAME_STRIDE == 0:
            self._add_frames(obs)
        return result

    def _finish_all(self) -> None:
        for env_id in list(self.episodes):
            self.episodes.pop(env_id).finish(False, False)

    def close(self, *args, **kwargs):
        self._finish_all()
        return self._close(*args, **kwargs)


def main() -> None:
    out = os.environ.get("ROLLOUT_RECORD_DIR")
    if not out:
        sys.exit("set ROLLOUT_RECORD_DIR to the output folder")
    out_dir = Path(out).resolve()
    if any(out_dir.glob("ep_*")):
        sys.exit(f"{out_dir} already contains a recording")
    out_dir.mkdir(parents=True, exist_ok=True)
    video = os.environ.get("ROLLOUT_RECORD_VIDEO", "1") != "0"

    make = gym.make

    def make_observed(*args, **kwargs):
        env = make(*args, **kwargs)
        RolloutObserver(env.unwrapped, out_dir, video)  # rollout.py uses this same unwrapped instance
        print(f"[record] writing episodes to {out_dir}", flush=True)
        return env

    gym.make = make_observed
    script = ROOT / "scripts" / "rollout.py"
    sys.argv[0] = str(script)
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
