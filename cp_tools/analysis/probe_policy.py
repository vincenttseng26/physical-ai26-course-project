#!/usr/bin/env python3
"""Two questions to a trained policy, asked on recorded demonstrations and without the simulator.

1. Is its prediction right? The policy gets the observation of a demonstration some steps before the grasp. The arm
   position that it predicts for the step of the grasp is compared with the demonstration's, as hand positions in cm.
   With --train, demonstrations whose start state is not in the training dataset are reported separately.
2. Where does it see the cup? The policy gets the joint state of demonstration A together with the images of
   demonstration B, whose cup stands 1 to 4 cm away. If it finds the cup in the images, its prediction moves all the
   way from A to B (100 %); if it infers the cup from its own joint angles, the prediction stays at A (0 %).
   Late in the approach the hand is above the cup in both demonstrations. A policy that only corrects what the wrist
   camera shows would then stay at A too, so late steps do not tell the two apart; probe_offsets.py does.

Usage (general environment, needs about 2 GB of GPU memory):
  python probe_policy.py --checkpoint outputs/train/act_it2/checkpoints/100000/pretrained_model \
      --datasets datasets/<user>/cupstack_it3 --train datasets/<user>/cupstack_it2 --out outputs/analysis/probe_it2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from franka import hand_position  # noqa: E402

SAME_START = 0.004  # m; two recordings of the same start state differ by less
PAIR_DISTANCE = (0.01, 0.04)  # m between the blue cups of A and B


def load_episodes(dataset: Path) -> list[dict]:
    columns = ["episode_index", "frame_index", "index", "action", "observation.state",
               "object_position.blue_cup", "object_position.pink_cup"]
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in sorted((dataset / "data").glob("*/*.parquet"))])
    out = []
    for _, ep in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        action = np.stack(ep["action"]).astype(float)
        out.append({"first": int(ep["index"].iloc[0]), "action": action, "state": np.stack(ep["observation.state"]).astype(np.float32),
                    "grasp": int((action[:, 7] < 0).argmax()),
                    "start": np.hstack([ep[c].iloc[0][:2] for c in columns[5:]]).astype(float)})
    return out


def is_seen(start: np.ndarray, training: np.ndarray) -> bool:
    return bool((np.abs(training - start).max(axis=1) < SAME_START).any())


def weight_of_images(full: np.ndarray, mixed: np.ndarray, rng=None) -> tuple[float, list[float]]:
    """Share of the way from A to B that the prediction goes when only the images change, with a bootstrap interval.

    full: prediction for B minus prediction for A; mixed: prediction for (state A, images B) minus prediction for A.
    """
    rng = rng or np.random.default_rng(0)
    share = lambda i: float((full[i] * mixed[i]).sum() / (full[i] ** 2).sum())  # noqa: E731
    boot = [share(rng.integers(len(full), size=len(full))) for _ in range(1000)]
    return share(np.arange(len(full))), np.percentile(boot, [2.5, 97.5]).tolist()


def prediction_error(predict, sources: list[dict], ahead: int) -> np.ndarray:
    """Horizontal error (cm) of the hand predicted for the grasp, `ahead` steps before it."""
    sources = [s for s in sources if s["grasp"] >= ahead]
    chunks = predict([s["state"][s["grasp"] - ahead] for s in sources], [(s["data"], s["first"] + s["grasp"] - ahead) for s in sources])
    predicted = hand_position(chunks[:, ahead, :7])
    wanted = hand_position(np.array([s["action"][s["grasp"], :7] for s in sources]))
    return 100 * np.linalg.norm((predicted - wanted)[:, :2], axis=1)


def cue_conflict(predict, sources: list[dict], step: int, pairs: int, rng) -> dict:
    usable = [s for s in sources if s["grasp"] > step]
    chosen = []
    for _ in range(200 * pairs):
        a, b = (usable[i] for i in rng.integers(len(usable), size=2))
        if PAIR_DISTANCE[0] < np.linalg.norm(a["start"][:2] - b["start"][:2]) < PAIR_DISTANCE[1]:
            chosen.append((a, b))
        if len(chosen) == pairs:
            break
    at = [min(99, a["grasp"] - step) for a, _ in chosen]  # the step of the grasp, or the end of the predicted chunk
    frame = lambda s: (s["data"], s["first"] + step)  # noqa: E731

    def hands(which_state: int, which_images: int) -> np.ndarray:
        chunks = predict([p[which_state]["state"][step] for p in chosen], [frame(p[which_images]) for p in chosen])
        return hand_position(chunks[np.arange(len(chosen)), at, :7])[:, :2]

    own_a, mixed, own_b = hands(0, 0), hands(0, 1), hands(1, 1)
    weight, ci = weight_of_images(own_b - own_a, mixed - own_a)
    return {"pairs": len(chosen), "images": weight, "ci": ci}


class Frames:
    """The camera images of the needed frames. They are decoded once, in parallel, and shared by all checkpoints."""

    CAMERAS = ("observation.images.front", "observation.images.wrist")

    def __init__(self, datasets: list, workers: int = 6):
        self.datasets, self.workers, self.keys, self.images = datasets, workers, [], {}

    def collect(self, states, frames):
        """Stands in for a predictor, to find out which frames the questions need."""
        self.keys += [f for f in frames if f not in self.images]
        return np.zeros((len(states), 100, 8)) + np.arange(len(states))[:, None, None] * 1e-3

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        import torch

        data, index = self.keys[i]
        sample = self.datasets[data][index]
        return [(sample[c] * 255).round().to(torch.uint8) for c in self.CAMERAS]

    def decode(self) -> None:
        import torch

        self.keys = sorted(set(self.keys))
        loader = torch.utils.data.DataLoader(self, batch_size=None, num_workers=self.workers)
        self.images = dict(zip(self.keys, loader))


def act_predictor(checkpoint: Path, frames_store: Frames):
    """predict(states, frames) -> (n, 100, 8) unnormalized actions; a frame is (number of the dataset, index)."""
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = ACTPolicy.from_pretrained(str(checkpoint), local_files_only=True).to("cuda").eval()
    before, after = make_pre_post_processors(
        policy.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": {}}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    def predict(states, frames):
        out = []
        with torch.inference_mode():
            for k in range(0, len(states), 16):
                views = [frames_store.images[f] for f in frames[k:k + 16]]
                batch = {"observation.state": torch.from_numpy(np.stack(states[k:k + 16])), "task": [""] * len(views),
                         **{c: torch.stack([v[i] for v in views]).to("cuda").float() / 255
                            for i, c in enumerate(frames_store.CAMERAS)}}
                out.append(after(policy.predict_action_chunk(before(batch))).float().cpu().numpy())
        return np.concatenate(out)

    return predict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", type=Path, required=True)
    ap.add_argument("--train", type=Path, help="training dataset of the checkpoints")
    ap.add_argument("--ahead", nargs="+", type=int, default=[75, 50, 25], help="question 1: steps before the grasp")
    ap.add_argument("--steps", nargs="+", type=int, default=[0, 100, 150, 200], help="question 2: steps of the episode")
    ap.add_argument("--pairs", type=int, default=160, help="question 2: pairs of demonstrations per step")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    torch.cuda.set_per_process_memory_fraction(0.15)  # leave the GPU to a simulator or a training run ...
    torch.set_num_threads(2)  # ... and the CPU too
    sources = [{**e, "data": i} for i, path in enumerate(args.datasets) for e in load_episodes(path)]
    frames = Frames([LeRobotDataset(f"local/{path.name}", root=path) for path in args.datasets])
    groups = {"all demonstrations": sources}
    if args.train:
        training = np.array([e["start"] for e in load_episodes(args.train)])
        groups = {"starts in the training data": [s for s in sources if is_seen(s["start"], training)],
                  "new starts": [s for s in sources if not is_seen(s["start"], training)]}

    def ask(predict) -> dict:
        r = {"error_cm": {}, "images": {}}
        for name, group in groups.items():
            for ahead in args.ahead if group else ():
                e = prediction_error(predict, group, ahead)
                r["error_cm"].setdefault(name, {})[ahead] = {"n": len(e), "median": float(np.median(e)),
                                                             "p90": float(np.percentile(e, 90)), "max": float(e.max())}
        for step in args.steps:
            r["images"][step] = cue_conflict(predict, sources, step, args.pairs, np.random.default_rng(step))
        return r

    ask(frames.collect)
    frames.decode()
    print(f"{len(frames)} frames decoded", flush=True)
    results = {}
    for checkpoint in args.checkpoint:
        r = results[str(checkpoint)] = ask(act_predictor(checkpoint, frames))
        print(checkpoint)
        for name, errors in r["error_cm"].items():
            for ahead, e in errors.items():
                print(f"  {ahead:3d} steps before the grasp, {name:<28} n {e['n']:3d}, error median {e['median']:.2f} cm, "
                      f"90 % below {e['p90']:.2f}, largest {e['max']:.2f}")
        for step, c in r["images"].items():
            print(f"  step {step:3d}: the images decide {100 * c['images']:4.0f} % of the predicted hand position "
                  f"[{100 * c['ci'][0]:.0f}, {100 * c['ci'][1]:.0f}], {c['pairs']} pairs", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
