#!/usr/bin/env python3
"""The same view for every policy: would it steer the hand back to the cup?

ACT predicts 100 steps at a time and executes all of them, so the grasp is decided at the last multiple of 100 steps
before the gripper closes. This script takes what the policy saw at that step in recorded rollouts (both images and the
joint state) and gives it to every policy. A policy's planned grasp is the hand position that it commands when it closes
the gripper. Reported per policy, over all views:

  distance  horizontal distance from the planned grasp to the cup
  kept      how much of the hand's present offset from the cup is still in the planned grasp (slope over the views, both
            relative to their means; 0 = the plan does not depend on where the hand is now, 1 = the offset is kept). An
            error that is the same in all views does not show here, but in the distance.

A plan that does not close the gripper within its 100 steps is no grasp: it is left out, and pairs of policies are compared
on the views for which both plan a grasp.

The views are the same for all policies, so differences between them do not come from the paths that they take. As a check,
"repeats" compares the plan of the policy that drove a rollout with the grasp that it commanded there. It is not exactly 0,
because the recorded images are compressed.

The figure shows, for every distance, in how many of all views there is a planned grasp at most that far from the cup.

Usage (general environment, needs about 2 GB of GPU memory):
  python probe_offsets.py --rollouts "Iteration 2" outputs/rollout_record/act_it2 \
      --rollouts "Iteration 3" outputs/rollout_record/act_it3 \
      --policy "Iteration 2" outputs/train/act_it2/checkpoints/100000/pretrained_model \
      --policy "Iteration 3" outputs/train/act_it3/checkpoints/100000/pretrained_model \
      --policy "Iteration 4" outputs/train/act_it4/checkpoints/100000/pretrained_model --out outputs/analysis
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from franka import hand_position  # noqa: E402
from plot_train_loss import RUN_COLORS  # noqa: E402
from rollout_frames import FRAME_STRIDE, grab, video_info  # noqa: E402
from summarize_rollout import COUNTED, load_log  # noqa: E402

CHUNK = 100  # steps that a policy predicts at once
DRAWS = 5000  # bootstrap samples


def planned_grasp(chunk: np.ndarray) -> np.ndarray:
    """Hand position commanded when the gripper closes; NaN if it does not close within these steps."""
    closed = np.flatnonzero(chunk[:, 7] < 0)
    return hand_position(chunk[closed[0], :7])[:2] if len(closed) else np.full(2, np.nan)


def load_views(label: str, folder: Path) -> list[dict]:
    """One view per finished rollout in which the gripper closes: the step at which that grasp was predicted."""
    _, df = load_log(folder / "rollout.jsonl")
    views = []
    for rec in df[df["status"].isin(COUNTED)].itertuples():
        stem = folder / f"ep_{int(rec.episode):03d}"
        with np.load(f"{stem}.npz") as t:
            action = t["action"].astype(float)
            closed = np.flatnonzero(action[:, 7] < 0)
            if not len(closed):
                continue
            step = int(closed[0]) // CHUNK * CHUNK
            views.append({"driver": label, "episode": int(rec.episode), "step": step, "video": Path(f"{stem}.mp4"),
                          "state": t["joint_pos"][step].astype(np.float32), "hand": t["hand"][step, :2].astype(float),
                          "cup": t["blue_cup"][step, :2].astype(float),
                          "commanded": planned_grasp(action[step: step + CHUNK])})
    return views


def kept(now: np.ndarray, then: np.ndarray) -> float:
    """Slope of the offsets at the planned grasp over the present ones; both (views, 2). NaN rows are no grasps."""
    valid = np.isfinite(then[:, 0])
    now, then = now[valid] - now[valid].mean(axis=0), then[valid] - then[valid].mean(axis=0)
    return float((now * then).sum() / (now**2).sum())


def sign_test(differences: np.ndarray) -> tuple[int, int, float]:
    """(negative differences, all except zeros, two-sided exact p)."""
    negative, n = int((differences < 0).sum()), int((differences != 0).sum())  # without NaN
    tail = sum(comb(n, i) for i in range(min(negative, n - negative) + 1))
    return negative, n, min(1.0, 2 * tail / 2**n)


def compare(views: list[dict], plans: dict[str, np.ndarray]) -> dict:
    """Numbers per policy and per pair of policies; plans: policy -> (views, 2) planned grasps in m."""
    hand, cup, commanded = (np.array([v[k] for v in views]) for k in ("hand", "cup", "commanded"))
    drivers = np.array([v["driver"] for v in views])
    draws = np.random.default_rng(0).integers(len(views), size=(DRAWS, len(views)))
    interval = lambda values: np.percentile(values, [2.5, 97.5]).tolist()  # noqa: E731
    now = np.linalg.norm(hand - cup, axis=1) * 100
    result = {"views": len(views), "offset_cm": {"median": float(np.median(now)), "p90": float(np.percentile(now, 90))},
              "policies": {}, "pairs": {}}
    distance = {p: np.linalg.norm(plan - cup, axis=1) * 100 for p, plan in plans.items()}
    slopes = {p: np.array([kept((hand - cup)[i], (plan - cup)[i]) for i in draws]) for p, plan in plans.items()}
    for p, plan in plans.items():
        own = drivers == p
        grasps = distance[p][np.isfinite(distance[p])]
        result["policies"][p] = {
            "grasps": len(grasps),
            "distance_cm": {"median": float(np.median(grasps)), "p90": float(np.percentile(grasps, 90)),
                            "views": [round(float(d), 3) if np.isfinite(d) else None for d in distance[p]]},
            "kept": kept(hand - cup, plan - cup), "kept_ci": interval(slopes[p]),
            "repeats_cm": float(np.nanmedian(np.linalg.norm(plan - commanded, axis=1)[own]) * 100) if own.any() else None}
    for a, b in itertools.combinations(plans, 2):
        d = distance[b] - distance[a]
        d = d[np.isfinite(d)]
        nearer, n, p_value = sign_test(d)
        medians = np.median(d[np.random.default_rng(0).integers(len(d), size=(DRAWS, len(d)))], axis=1)
        result["pairs"][f"{b} - {a}"] = {
            "distance_cm": float(np.median(d)), "distance_ci": interval(medians), "nearer": nearer, "of": n,
            "p": p_value, "kept": result["policies"][b]["kept"] - result["policies"][a]["kept"],
            "kept_ci": interval(slopes[b] - slopes[a])}
    return result


def describe(result: dict) -> str:
    span = lambda ci: f"[{ci[0]:.2f}, {ci[1]:.2f}]"  # noqa: E731
    lines = [f"{result['views']} views; the hand is {result['offset_cm']['median']:.2f} cm beside the cup (median), "
             f"90 % below {result['offset_cm']['p90']:.2f}"]
    for p, r in result["policies"].items():
        repeats = "" if r["repeats_cm"] is None else f"; repeats its own rollouts to {r['repeats_cm']:.2f} cm"
        lines.append(f"  {p}: plans {r['grasps']} grasps, {r['distance_cm']['median']:.2f} cm from the cup (median), 90 % below "
                     f"{r['distance_cm']['p90']:.2f}; keeps {r['kept']:.2f} {span(r['kept_ci'])} of the offset{repeats}")
    for pair, r in result["pairs"].items():
        lines.append(f"  {pair}: distance {r['distance_cm']:+.2f} cm {span(r['distance_ci'])}, nearer in {r['nearer']} of "
                     f"{r['of']} (sign test, p = {r['p']:.2g}); kept {r['kept']:+.2f} {span(r['kept_ci'])}")
    return "\n".join(lines)


def plot(distances: dict[str, list[float | None]], path: Path, limit: float = 3.0) -> None:
    """Share of all views that have a planned grasp at most x cm from the cup."""
    fig, ax = plt.subplots(figsize=(2.35, 2.7), layout="constrained")
    for k, (label, d) in enumerate(distances.items()):
        # the colour of an iteration is the same in every figure: "Iteration 2" is the second colour, whatever else is shown
        number = int(label.split()[-1]) if label.split()[-1].isdigit() else k + 1
        x = np.sort([v for v in d if v is not None])
        ax.step(np.r_[0, x, limit + 9], np.r_[0, np.arange(1, len(x) + 1), len(x)] * 100 / len(d), where="post",
                color=RUN_COLORS[(number - 1) % len(RUN_COLORS)], lw=1.8, label=label)
    ax.set(xlim=(0, limit), ylim=(0, 101))
    ax.set_xlabel("planned grasp to blue cup (cm)", fontsize=8)
    ax.set_ylabel("share of the views (%)", fontsize=8)
    ax.set_title("Same views for all policies", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, lw=0.3, color="0.88")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right", handlelength=1.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


class ViewImages:
    """The two camera images of every view, in the form that probe_policy.act_predictor expects."""

    CAMERAS = ("observation.images.front", "observation.images.wrist")

    def __init__(self, views: list[dict]):
        import torch

        def load(view: dict) -> list:
            image = grab(view["video"], view["step"] // FRAME_STRIDE, video_info(view["video"])[0])
            half = image.shape[1] // 2  # front | wrist
            return [torch.from_numpy(np.ascontiguousarray(part)).permute(2, 0, 1) for part in (image[:, :half], image[:, half:])]

        with ThreadPoolExecutor(4) as pool:
            self.images = dict(enumerate(pool.map(load, views)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", nargs=2, action="append", required=True, metavar=("LABEL", "FOLDER"),
                    help="where the views come from; the label of a policy below marks its own rollouts")
    ap.add_argument("--policy", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    args = ap.parse_args(argv)

    import torch
    from probe_policy import act_predictor

    torch.cuda.set_per_process_memory_fraction(0.15)  # leave the GPU to a simulator or a training run ...
    torch.set_num_threads(2)  # ... and the CPU too
    views = [v for label, folder in args.rollouts for v in load_views(label, Path(folder))]
    images = ViewImages(views)
    plans = {}
    for label, checkpoint in args.policy:
        chunks = act_predictor(Path(checkpoint), images)([v["state"] for v in views], list(range(len(views))))
        plans[label] = np.array([planned_grasp(chunk) for chunk in chunks])
    result = compare(views, plans)
    print(describe(result))
    plot({p: r["distance_cm"]["views"] for p, r in result["policies"].items()}, args.out / "probe_offsets.png")
    (args.out / "probe_offsets.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out / 'probe_offsets.json'} and probe_offsets.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
