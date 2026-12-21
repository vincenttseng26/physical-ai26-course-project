#!/usr/bin/env python3
"""Does the hand find its way to the cup? Rollouts next to the demonstrations that the policy was trained on.

The grasp is the first time the gripper closes. For every policy, this script reports

  spread     how much the hand position of the demonstrations varies at the same step for the same cup position
             (standard deviation around a quadratic fit over the start of the blue cup)
  delay      by how many steps the demonstrations have to be delayed to match the first second of the rollouts best
  deviation  how far the hand is from where the demonstrations have it at the same step for the same cup position
  grasp      horizontal distance between hand and cup at the grasp: where the policy sends the hand, and where it is
  survival   how much of the hand's offset from the cup 40 steps before the grasp is still there at the grasp
             (slope over the rollouts, both relative to the mean of the demonstrations; 0 = corrected, 1 = kept)

The figure shows the horizontal distance between hand and cup in the last 100 steps before the grasp.

Usage:
  python -I closed_loop.py --policy "Iteration 2" outputs/rollout_record/act_it2 datasets/<user>/cupstack_it2 \
      [--policy "Iteration 3" ...] --out outputs/analysis
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from franka import hand_position  # noqa: E402
from summarize_rollout import COLOR_FAILURE, COLOR_SUCCESS, COUNTED, load_log  # noqa: E402

WINDOW = 100  # steps before the grasp in the figure
BEFORE = 40  # steps; all policies have the hand above the cup by then, and have not reached it yet
CENTER = np.array([8.90, 6.48])  # only for the conditioning of the quadratic fit


@dataclass
class Approach:
    hand: np.ndarray  # (steps, 3) m
    commanded: np.ndarray  # (steps, 3) m, hand position of the commanded joint angles
    cup: np.ndarray  # (steps, 3) m, blue cup
    grasp: int  # first step with a closing command
    success: bool = True

    def offset(self, step: int, commanded: bool = False) -> np.ndarray:
        """Horizontal vector from the cup to the hand."""
        return ((self.commanded if commanded else self.hand)[step] - self.cup[step])[:2]


def load_rollouts(folder: Path) -> list[Approach]:
    """Finished episodes of a folder written by cp_tools/rollout_record.py in which the gripper closes."""
    _, df = load_log(folder / "rollout.jsonl")
    out = []
    for rec in df[df["status"].isin(COUNTED)].itertuples():
        with np.load(folder / f"ep_{int(rec.episode):03d}.npz") as t:
            action, hand, cup = t["action"].astype(float), t["hand"].astype(float), t["blue_cup"].astype(float)
        closed = action[:, 7] < 0
        if closed.any():
            out.append(Approach(hand, hand_position(action[:, :7]), cup, int(closed.argmax()), rec.status == "succeeded"))
    return out


def load_demonstrations(dataset: Path) -> list[Approach]:
    columns = ["episode_index", "frame_index", "action", "observation.state", "object_position.blue_cup"]
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in sorted((dataset / "data").glob("*/*.parquet"))])
    out = []
    for _, ep in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        action, state, cup = (np.stack(ep[c]).astype(float) for c in columns[2:])
        out.append(Approach(hand_position(state[:, :7]), hand_position(action[:, :7]), cup, int((action[:, 7] < 0).argmax())))
    return out


def quadratic(runs: list[Approach]) -> np.ndarray:
    x, y = (np.array([r.cup[0, :2] for r in runs]) - CENTER).T
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)


def at_step(demos: list[Approach], runs: list[Approach], step: int) -> tuple[np.ndarray, float]:
    """(hand of the runs minus fitted hand of the demonstrations, spread of the demonstrations) at one step; m."""
    demos, runs = ([r for r in rs if len(r.hand) > step] for rs in (demos, runs))
    P = np.array([d.hand[step] for d in demos])
    weights, *_ = np.linalg.lstsq(quadratic(demos), P, rcond=None)
    spread = float(np.sqrt(((P - quadratic(demos) @ weights) ** 2)[:, :2].sum(axis=1).mean()))
    return np.array([r.hand[step] for r in runs]) - quadratic(runs) @ weights, spread


def best_delay(demos: list[Approach], runs: list[Approach], most: int = 12, until: int = 60) -> int:
    """Delay of the demonstrations (steps) that brings them closest to the runs in the first second."""
    distance = []
    for delay in range(most + 1):
        error = []
        for step in range(most + 1, until):
            P = np.array([d.hand[step - delay] for d in demos])
            weights, *_ = np.linalg.lstsq(quadratic(demos), P, rcond=None)
            error.append(np.linalg.norm(np.array([r.hand[step] for r in runs]) - quadratic(runs) @ weights, axis=1).mean())
        distance.append(np.mean(error))
    return int(np.argmin(distance))


def offsets(demos: list[Approach], runs: list[Approach], before: int = BEFORE) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal offsets of the runs from the mean offset of the demonstrations, `before` steps before the grasp and at it; m."""
    demos, runs = ([r for r in rs if r.grasp >= before] for rs in (demos, runs))
    early, late = (np.array([r.offset(r.grasp - k) for r in runs]) - np.mean([d.offset(d.grasp - k) for d in demos], axis=0)
                   for k in (before, 0))
    return early, late


def survival(demos: list[Approach], runs: list[Approach], before: int = BEFORE) -> tuple[float, tuple[float, float]]:
    """Slope of the offset at the grasp over the offset `before` steps earlier, with a bootstrap interval."""
    early, late = offsets(demos, runs, before)
    runs = [r for r in runs if r.grasp >= before]
    slope = lambda i: float((early[i] * late[i]).sum() / (early[i] ** 2).sum())  # noqa: E731
    rng = np.random.default_rng(0)
    boot = [slope(rng.integers(len(runs), size=len(runs))) for _ in range(2000)]
    return slope(np.arange(len(runs))), tuple(np.percentile(boot, [2.5, 97.5]).tolist())


def distances(runs: list[Approach]) -> np.ndarray:
    """(runs, WINDOW + 1) horizontal distance in cm from WINDOW steps before the grasp to the grasp."""
    return np.array([[100 * np.linalg.norm(r.offset(r.grasp - k)) if r.grasp >= k else np.nan for k in range(WINDOW, -1, -1)]
                     for r in runs])


def analyse(demos: list[Approach], runs: list[Approach]) -> dict:
    groups = {"demonstrations": demos, "succeeded": [r for r in runs if r.success], "failed": [r for r in runs if not r.success]}
    result = {"rollouts": len(runs), "succeeded": len(groups["succeeded"]), "demonstrations": len(demos),
              "delay_steps": best_delay(demos, runs), "spread_cm": {}, "deviation_cm": {}, "grasp_cm": {}}
    for step in (25, 100, 200):
        deviation, spread = at_step(demos, runs, step)
        result["spread_cm"][step] = 100 * spread
        result["deviation_cm"][step] = 100 * float(np.median(np.linalg.norm(deviation[:, :2], axis=1)))
    for name, group in groups.items():
        if group:
            commanded, actual = ([100 * np.linalg.norm(r.offset(r.grasp, c)) for r in group] for c in (True, False))
            result["grasp_cm"][name] = {"commanded_median": float(np.median(commanded)), "median": float(np.median(actual)),
                                        "p90": float(np.percentile(actual, 90)), "step_median": float(np.median([r.grasp for r in group]))}
    early, late = offsets(demos, runs)
    result["offset_cm"] = {"before": 100 * float(np.median(np.linalg.norm(early, axis=1))),
                           "grasp": 100 * float(np.median(np.linalg.norm(late, axis=1)))}
    result["survival"], result["survival_ci"] = survival(demos, runs)
    return result


def describe(label: str, r: dict) -> str:
    cm = lambda d: ", ".join(f"{v:.2f} at step {k}" for k, v in d.items())  # noqa: E731
    lines = [f"{label}: {r['rollouts']} rollouts ({r['succeeded']} succeeded), {r['demonstrations']} demonstrations",
             f"  spread of the demonstrations (cm): {cm(r['spread_cm'])}",
             f"  the rollouts start {r['delay_steps']} steps behind the demonstrations",
             f"  median deviation of the rollouts (cm): {cm(r['deviation_cm'])}"]
    for name, g in r["grasp_cm"].items():
        lines.append(f"  hand to cup at the grasp, {name:<14} median {g['median']:.2f} cm (commanded {g['commanded_median']:.2f}), "
                     f"90 % below {g['p90']:.2f} cm, at step {g['step_median']:.0f}")
    lines.append(f"  offset from the demonstrations, median: {r['offset_cm']['before']:.2f} cm {BEFORE} steps before the grasp, "
                 f"{r['offset_cm']['grasp']:.2f} cm at the grasp")
    lines.append(f"  share of the offset {BEFORE} steps before the grasp that is left at the grasp: {r['survival']:.2f} "
                 f"[{r['survival_ci'][0]:.2f}, {r['survival_ci'][1]:.2f}]")
    return "\n".join(lines)


def plot(data: dict[str, tuple[list[Approach], list[Approach]]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(3.3 * len(data), 2.7), sharey=True, squeeze=False, layout="constrained")
    steps = np.arange(-WINDOW, 1)
    for ax, (label, (demos, runs)) in zip(axes[0], data.items()):
        groups = [("demonstrations", demos, "0.35"), ("succeeded", [r for r in runs if r.success], COLOR_SUCCESS),
                  ("failed", [r for r in runs if not r.success], COLOR_FAILURE)]
        for name, group, color in groups:
            if group:
                low, middle, high = np.nanpercentile(distances(group), [10, 50, 90], axis=0)
                ax.fill_between(steps, low, high, color=color, alpha=0.15, lw=0)
                ax.plot(steps, middle, color=color, lw=1.8, label=f"{name} ({len(group)})")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("steps before the gripper closes", fontsize=8)
        ax.set_xlim(-WINDOW, 0)
        ax.set_ylim(0, 8)
        ax.tick_params(labelsize=8)
        ax.grid(True, lw=0.3, color="0.88")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper right", handlelength=1.2)
    axes[0, 0].set_ylabel("horizontal distance\nhand to blue cup (cm)", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", nargs=3, action="append", required=True, metavar=("LABEL", "ROLLOUTS", "DATASET"))
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    args = ap.parse_args(argv)
    data, results = {}, {}
    for label, rollouts, dataset in args.policy:
        data[label] = load_demonstrations(Path(dataset)), load_rollouts(Path(rollouts))
        results[label] = analyse(*data[label])
        print(describe(label, results[label]))
    plot(data, args.out / "closed_loop.png")
    (args.out / "closed_loop.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out / 'closed_loop.json'} and closed_loop.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
