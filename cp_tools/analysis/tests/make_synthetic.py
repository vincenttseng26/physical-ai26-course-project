#!/usr/bin/env python3
"""Write small synthetic inputs for the analysis scripts into tests/data/ (deterministic).

  rollout_iter1.jsonl, rollout_iter2.jsonl  -- rollout logs in the docs/rollout.md format
  train_run1.log, train_run2.log            -- lerobot-train stdout in the LeRobot 0.4.4 format
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
NOMINAL = {"blue_cup": (8.90, 6.48), "pink_cup": (9.10, 6.48)}


def rollout_log(path: Path, n: int, seed: int, spread: float, base_rate: float) -> None:
    rng = random.Random(seed)
    lines = [{
        "type": "header", "version": 1, "eval_file": "eval/cup_stacking_eval.py", "eval_sha256": "synthetic",
        "task": "Public-CupStacking-Eval-v0", "seed": 42, "checkpoint": f"synthetic/{path.stem}",
        "num_envs": 1, "episode_length_s": 20,
        "robot_base": {"pos": [9.0, 6.0, 0.9], "rot": [0.707, 0.0, 0.0, 0.707]}, "fixed_objects": {},
    }]
    for ep in range(n):
        pos = {}
        while True:
            for name, (x, y) in NOMINAL.items():
                pos[name] = [round(x + rng.uniform(-spread, spread), 4), round(y + rng.uniform(-spread, spread), 4), 0.9]
            d = math.dist(pos["blue_cup"][:2], pos["pink_cup"][:2])
            if d >= 0.11:
                break
        intensity = round(rng.uniform(2500, 8000), 1)
        temperature = round(rng.uniform(3000, 6500), 1)
        color_form = rng.random() < 0.5
        instruction = ("pick up the blue object and place it on the pink object." if color_form
                       else "pick up the blue cup and place it on the pink cup.")
        # Lower success far from the nominal pose, in dim light, and for the color form.
        off = max(abs(pos["blue_cup"][0] - 8.90), abs(pos["blue_cup"][1] - 6.48))
        p = base_rate - 2.0 * max(0.0, off - 0.08) - (0.15 if intensity < 3500 else 0) - (0.1 if color_form else 0)
        status = "succeeded" if rng.random() < p else "failed"
        if ep in (5, 17):
            status = "aborted"
        lines.append({"type": "episode", "episode": ep, "status": status,
                      "factors": {"object_position": pos, "lighting": {"rect_light": [intensity, temperature]}},
                      "instruction": instruction})
    text = "\n".join(json.dumps(r) for r in lines) + "\n"
    if path.stem.endswith("iter1"):
        text += "{this line is truncated\n"  # a run stopped mid-write
    path.write_text(text)


def format_big_number(num, precision=0):
    for suffix in ["", "K", "M", "B", "T", "Q"]:
        if abs(num) < 1000.0:
            return f"{num:.{precision}f}{suffix}"
        num /= 1000.0
    return num


def train_log(path: Path, steps: int, log_freq: int, batch: int, frames: int, episodes: int,
              seed: int, floor: float) -> None:
    rng = random.Random(seed)
    out = [
        "INFO 2026-12-01 10:00:00 ot_train.py:197 {'batch_size': %d,\n 'log_freq': %d,\n 'steps': %d,\n"
        " 'policy': {'type': 'diffusion'}}" % (batch, log_freq, steps),
        f"INFO 2026-12-01 10:00:05 ot_train.py:332 cfg.steps={steps} ({format_big_number(steps)})",
        f"INFO 2026-12-01 10:00:05 ot_train.py:333 dataset.num_frames={frames} ({format_big_number(frames)})",
        "INFO 2026-12-01 10:00:06 ot_train.py:403 \x1b[1m\x1b[33mStart offline training\x1b[0m",
    ]
    for step in range(log_freq, steps + 1, log_freq):
        loss = floor + 0.9 * math.exp(-step / (steps / 6)) + rng.gauss(0, 0.01)
        smpl = step * batch
        line = (f"INFO 2026-12-01 10:{step // 1000 % 60:02d}:00 ot_train.py:435 step:{format_big_number(step)} "
                f"smpl:{format_big_number(smpl)} ep:{format_big_number(smpl * episodes / frames)} "
                f"epch:{smpl / frames:.2f} loss:{loss:.3f} grdn:{abs(rng.gauss(1, 0.2)):.3f} "
                f"lr:{1e-4:0.1e} updt_s:0.101 data_s:0.003")
        out.append(f"Training:  {100 * step // steps}%|###   | {step}/{steps} [00:10<00:20, 9.9step/s]\r" + line)
        if step % 5000 == 0:
            out.append(f"INFO 2026-12-01 10:00:00 ot_train.py:455 Checkpoint policy after step {step}")
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rollout_log(DATA / "rollout_iter1.jsonl", 50, seed=1, spread=0.12, base_rate=0.75)
    rollout_log(DATA / "rollout_iter2.jsonl", 50, seed=2, spread=0.10, base_rate=0.9)
    train_log(DATA / "train_run1.log", 20000, 200, 8, 9000, 60, seed=3, floor=0.05)
    train_log(DATA / "train_run2.log", 30000, 500, 16, 15000, 100, seed=4, floor=0.03)
    print(f"wrote synthetic inputs to {DATA}")


if __name__ == "__main__":
    main()
