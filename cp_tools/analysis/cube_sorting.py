#!/usr/bin/env python3
"""Cube Sorting: success per combination (color of the cube, slot of its platform), how the other episodes ended, and the
check of the expectations and of the rule in cp_tools/CUBE_SORTING.md.

A combination counts as recorded when the Goal Assignment check of the dataset's store finds enough episodes of it, so
"recorded" is what the verification said before the training, not what the recording was meant to hold.

All policies, also those of different datasets, must have run the same episodes: same number, positions, colors and light.
Otherwise the script stops. It also says what is missing until the rollouts are those of the protocol.

How an episode ended is read from the trace of cp_tools/rollout_record.py. A release is a step at which both fingers open
after the cube was lifted; the first release above a platform decides, because a policy may pick the cube up again.
  success         the success term of the task held (status in the rollout log)
  wrong platform  released above the platform of another color, or on it at the end
  own platform    the same with its own platform, but the success term never held (too far from the center, or knocked off)
  dropped         lifted, but never released above a platform, and not on one at the end
  held            still lifted in the closed gripper at the end
  not grasped     never lifted

Three results were added to the plan before the first evaluation (see "Analysis" in CUBE_SORTING.md):
  right platform  among the cubes that reached a platform, the share on the right one, next to what a policy without a look at
                  the platforms would reach
  arrangements    success on the missing combinations, separately for arrangements of the three platforms that the dataset shows
                  and those it never shows
  same episodes   two datasets compared on the combinations that both recorded, and on those that only one of them recorded

Usage (general environment), one --policy per rollout folder:
  python cube_sorting.py --out outputs/analysis/cube_sorting \\
      --store D1 stores/cubesort_d1 --policy D1 outputs/rollout_record/sort_d1_s1000 --policy D1 outputs/rollout_record/sort_d1_s1001 ...
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_rollout import wilson  # noqa: E402

COLORS = ("red", "green", "blue")
SLOTS = ("left", "middle", "right")
MODES = ("success", "wrong platform", "own platform", "dropped", "held", "not grasped")
MODE_COLORS = ("#2a78d6", "#d9480f", "#f2a65a", "#8d6cab", "#5c5c5c", "#bdbdbd")
LIFT = 0.03  # m above the table: three times the height of a platform
OPEN = 0.03  # m, both fingers, as in the success term
HALF_PLATFORM = 0.05  # m
POLICIES, EPISODES = 3, 180  # per dataset and per policy, the protocol of CUBE_SORTING.md


# ---- One episode ------------------------------------------------------------------


def combination(factors: dict) -> tuple[int, int]:
    """(color of the cube, slot of the platform of that color), from the start of a run."""
    color = int(np.argmax(factors["object_color"]["cube"]))
    x = [factors["object_position"][f"{c}_platform"][0] for c in COLORS]
    return color, int(np.argsort(np.argsort(x))[color])


def arrangement(positions: dict) -> tuple[int, ...]:
    """The slots of the red, green and blue platform, from the start positions of the objects."""
    return tuple(int(s) for s in np.argsort(np.argsort([float(positions[f"{c}_platform"][0]) for c in COLORS])))


def cube_height(trace) -> np.ndarray:
    """Height of the cube above its start; the hand is still far away in the first 0.5 s."""
    height = np.asarray(trace["cube"], dtype=float)[:, 2]
    return height - float(np.median(height[:30]))


def ending(trace, color: int) -> dict:
    """How an episode without success ended, and the slot of the platform the cube was released above or lies on."""
    cube, hand, fingers = (np.asarray(trace[k], dtype=float) for k in ("cube", "hand", "joint_pos"))
    platforms = [np.asarray(trace[f"{c}_platform"], dtype=float)[0] for c in COLORS]
    closed = np.asarray(trace["action"])[:, 7] < 0
    first_close = int(np.argmax(closed)) if closed.any() else None
    result = {
        "mode": "not grasped", "chosen_slot": None, "release_step": None,
        "grasp_error_cm": None if first_close is None else 100 * float(np.linalg.norm(hand[first_close, :2] - cube[first_close, :2])),
    }
    height = cube_height(trace)
    if not (height >= LIFT).any():
        return result
    is_open = fingers[:, 7:9].min(axis=1) >= OPEN
    opened = np.flatnonzero(is_open & ~np.r_[True, is_open[:-1]])
    order = np.argsort(np.argsort([p[0] for p in platforms]))

    def above(step: int) -> dict | None:
        for c, platform in enumerate(platforms):
            if np.abs(cube[step, :2] - platform[:2]).max() <= HALF_PLATFORM:
                return {**result, "mode": "own platform" if c == color else "wrong platform", "chosen_slot": int(order[c])}
        return None

    for step in opened[opened > np.argmax(height >= LIFT)]:
        if found := above(step):
            return {**found, "release_step": int(step)}
    if height[-1] >= LIFT and not is_open[-1]:
        return {**result, "mode": "held"}
    return above(-1) or {**result, "mode": "dropped"}


def load_policy(folder: Path) -> tuple[pd.DataFrame, dict[int, dict]]:
    """One row per finished episode of a rollout folder (rollout.jsonl and ep_XXX.npz), and the start of each of them."""
    rows, starts = [], {}
    for line in (folder / "rollout.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["type"] != "episode" or record["status"] == "aborted":
            continue
        starts[record["episode"]] = record["factors"]
        color, slot = combination(record["factors"])
        with np.load(folder / f"ep_{record['episode']:03d}.npz") as trace:
            row = {"episode": record["episode"], "color": color, "slot": slot, "arrangement": arrangement(record["factors"]["object_position"]), "success": record["status"] == "succeeded", **ending(trace, color)}
        if row["success"]:
            row |= {"mode": "success", "chosen_slot": slot}
        rows.append(row)
    return pd.DataFrame(rows).set_index("episode"), starts


def different_start(a: dict[int, dict], b: dict[int, dict], tolerance: float = 1e-3) -> str | None:
    """Why two rollouts cannot be compared: the first difference in their episodes, positions (1 mm), colors or light (0.1 %), or None."""
    if set(a) != set(b):
        return f"episodes {sorted(set(a) ^ set(b))[:5]} are finished in one of them only"
    for episode in sorted(a):
        for factor in sorted(set(a[episode]) | set(b[episode])):
            x, y = a[episode].get(factor, {}), b[episode].get(factor, {})
            for name in sorted(set(x) | set(y)):
                if name not in x or name not in y or not np.allclose(x[name], y[name], **{"rtol" if factor == "lighting" else "atol": tolerance, "atol" if factor == "lighting" else "rtol": 0}):
                    return f"episode {episode}: {factor} of {name} is {x.get(name)} and {y.get(name)}"
    return None


def protocol_gaps(policies: dict[str, dict[str, pd.DataFrame]], datasets: tuple[str, ...] = ("D1", "D2", "D3")) -> list[str]:
    """What is missing until the rollouts are those of the protocol: three policies per dataset, each with 20 finished episodes per combination."""
    gaps = [f"{d} has {len(policies.get(d, {}))} of {POLICIES} policies" for d in datasets if len(policies.get(d, {})) != POLICIES]
    for name, runs in ((n, r) for p in policies.values() for n, r in p.items()):
        n = success_table(runs)[1]
        if (n != EPISODES // 9).any():
            gaps.append(f"{name} has {n.sum()} of {EPISODES} finished episodes, {n.min()} to {n.max()} per combination")
    return gaps


# ---- Policies and datasets ---------------------------------------------------------


def recorded_combinations(store_path: Path, spec: str = "goal_assignment") -> tuple[np.ndarray, int]:
    """Episodes per combination in the dataset (3 x 3, color x slot) and the minimum, from the store of the dataset."""
    from data_verification import open_store
    from data_verification.verify import check_spec

    store = open_store(store_path)
    if spec not in store.spec_names():
        raise SystemExit(f"error: {store_path} has no {spec} spec; run store.py verify with all specs of my_specs/cube_sorting in one call")
    report, _ = check_spec(store, spec)
    if report.errors:
        raise SystemExit(f"error: {store_path}: {'; '.join(report.errors)}")
    (table,) = report.axes[0].coverage
    counts = np.array([[table.count((f"{c}_platform", s)) for s in SLOTS] for c in COLORS])
    return counts, table.req.min_episodes


def recorded_arrangements(store_path: Path) -> Counter:
    """Episodes per arrangement of the three platforms in the dataset."""
    from data_verification import open_store
    from data_verification.axes.goal_assignment.coverage import episode_scenes

    store = open_store(store_path)
    return Counter(arrangement(scene.start) for scene in episode_scenes(store.load(store.dataset_file), store.dataset).values())


def success_table(runs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Successes and runs per combination, 3 x 3."""
    wins, n = np.zeros((3, 3), int), np.zeros((3, 3), int)
    np.add.at(n, (runs["color"], runs["slot"]), 1)
    np.add.at(wins, (runs["color"], runs["slot"]), runs["success"].astype(int))
    return wins, n


def share(wins: int, n: int) -> dict:
    low, high = wilson(wins, n)
    return {"successes": int(wins), "runs": int(n), "rate": wins / n if n else None, "low": low, "high": high}


def describe(runs: pd.DataFrame, recorded: np.ndarray, shown: Counter | None = None) -> dict:
    """Success on all, the recorded and the missing combinations, and the endings, of one or several policies. With ``shown``, the
    arrangements in the dataset, also the missing combinations in arrangements that it shows and in those that it never shows."""
    known = recorded[runs["color"], runs["slot"]]
    parts = {"all": runs, "recorded": runs[known], "missing": runs[~known]}
    if shown is not None:
        seen = parts["missing"]["arrangement"].map(lambda a: shown[a] > 0).astype(bool)
        parts |= {"missing, arrangement shown": parts["missing"][seen], "missing, arrangement never shown": parts["missing"][~seen]}
    result = {name: {**share(part["success"].sum(), len(part)), "modes": {m: int((part["mode"] == m).sum()) for m in MODES}} for name, part in parts.items()}
    for entry in result.values():  # success counts as the right platform: the success term asks for it
        right = entry["modes"]["success"] + entry["modes"]["own platform"]
        entry["right_platform"] = {"right": right, "reached": right + entry["modes"]["wrong platform"]}
    wrong = parts["missing"][parts["missing"]["mode"] == "wrong platform"]
    in_recorded_slot = [bool(recorded[c, int(s)]) for c, s in zip(wrong["color"], wrong["chosen_slot"])]
    result["missing"]["wrong_platform_in_a_recorded_slot_of_the_color"] = int(sum(in_recorded_slot))
    return result


def better(a: list[float], b: list[float]) -> bool:
    """The rule: every policy of dataset a succeeds in more episodes than every policy of dataset b."""
    return min(a) > max(b)


def same_episodes(runs: dict[str, dict[str, pd.DataFrame]], recorded: dict[str, np.ndarray]) -> list[dict]:
    """The rule on fixed parts of the test, for every two datasets: the combinations that both recorded, and those that only one did."""
    rows = []
    for a, b in itertools.combinations(runs, 2):
        for text, mask in ((f"recorded in {a} and {b}", recorded[a] & recorded[b]), (f"recorded in {a}, missing in {b}", recorded[a] & ~recorded[b]),
                           (f"recorded in {b}, missing in {a}", recorded[b] & ~recorded[a])):
            if mask.any():
                wins = {d: [int(success_table(p)[0][mask].sum()) for p in runs[d].values()] for d in (a, b)}
                episodes = max(int(success_table(p)[1][mask].sum()) for d in (a, b) for p in runs[d].values())
                best = a if better(wins[a], wins[b]) else b if better(wins[b], wins[a]) else None
                rows.append({"part": text, "combinations": int(mask.sum()), "episodes": episodes, "successes": wins, "better": best})
    return rows


def without_looking(recorded: np.ndarray) -> float | None:
    """Share on the right platform, over the recorded combinations, of a policy that puts every color into one of its recorded slots
    without a look at the platforms: 1 / (recorded slots of the color). On missing combinations it is always 0, by chance 1 in 3."""
    slots = recorded.sum(axis=1)
    return float((slots > 0).sum() / slots.sum()) if slots.any() else None


def chance(n_a: int, n_b: int) -> float:
    """How often the rule holds for a given one of two equally good datasets, with n_a and n_b policies."""
    orders = list(itertools.combinations(range(n_a + n_b), n_a))
    return 1 / len(orders)


def expectations(policies: dict[str, list[dict]]) -> list[dict]:
    """The first three expectations of CUBE_SORTING.md, each for every policy of the dataset."""
    rows = []

    def add(number, dataset, text, values, ok):
        rows.append({"number": number, "dataset": dataset, "text": text, "values": [round(100 * v, 1) for v in values], "met": bool(all(map(ok, values)))})

    if d1 := policies.get("D1"):
        add(1, "D1", "at least 80 % on the recorded combinations", [p["recorded"]["rate"] for p in d1], lambda v: v >= 0.80)
        add(1, "D1", "at most 10 % on the missing combinations", [p["missing"]["rate"] for p in d1], lambda v: v <= 0.10)
        failures = [p["missing"]["runs"] - p["missing"]["successes"] for p in d1]
        add(1, "D1", "more than half of the failures there end on a wrong platform",
            [p["missing"]["modes"]["wrong platform"] / max(1, f) for p, f in zip(d1, failures)], lambda v: v > 0.5)
    if d2 := policies.get("D2"):
        add(2, "D2", "at least 20 points worse on the missing than on the recorded combinations",
            [p["recorded"]["rate"] - p["missing"]["rate"] for p in d2], lambda v: v >= 0.20 - 1e-9)  # 0.95 - 0.75 is just below 0.20 in floating point
    if d3 := policies.get("D3"):
        add(3, "D3", "at least 80 % over all combinations", [p["all"]["rate"] for p in d3], lambda v: v >= 0.80)
    return rows


# ---- Output ------------------------------------------------------------------------


def _cells(ax, values: np.ndarray, texts, colors, text_colors, recorded: np.ndarray, small=None) -> None:
    """``small`` gives a second, smaller line for every cell."""
    for c in range(3):
        for s in range(3):
            ax.add_patch(Rectangle((s, 2 - c), 1, 1, facecolor=colors(values[c, s], c, s), edgecolor="white", lw=2))
            ax.text(s + 0.5, (2.62 if small else 2.5) - c, texts(c, s), ha="center", va="center", fontsize=8, color=text_colors(values[c, s]))
            if small:
                ax.text(s + 0.5, 2.27 - c, small(c, s), ha="center", va="center", fontsize=6, color=text_colors(values[c, s]))
            if recorded[c, s]:
                ax.add_patch(Rectangle((s + 0.04, 2.04 - c), 0.92, 0.92, fill=False, edgecolor="black", lw=1.3))
    ax.set(xlim=(0, 3), ylim=(0, 3), xticks=[0.5, 1.5, 2.5], yticks=[2.5, 1.5, 0.5], aspect="equal")
    ax.set_xticklabels(SLOTS)
    ax.set_yticklabels(COLORS)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_combinations(datasets: list[str], counts: dict, minimum: int, runs: dict[str, pd.DataFrame], path: Path) -> None:
    """Top: episodes per combination in the dataset. Bottom: success of all its policies per combination."""
    from data_verification.figures import BELOW, _count_color

    fig, axes = plt.subplots(2, len(datasets), figsize=(2.05 * len(datasets) + 0.6, 4.3), squeeze=False)
    top = max(int(counts[d].max()) for d in datasets)
    for column, d in enumerate(datasets):
        recorded = counts[d] >= minimum
        _cells(axes[0][column], counts[d], lambda c, s: str(counts[d][c, s]), lambda v, c, s: BELOW if v < minimum else _count_color(int(v), minimum, top),
               lambda v: "white" if v > (minimum + top) / 2 else "black", recorded)
        _success_map(axes[1][column], runs[d], recorded)
        axes[0][column].set_title(d, fontsize=10)
    axes[0][0].set_ylabel("Episodes in the dataset\ncolor of the cube", fontsize=8)
    axes[1][0].set_ylabel("Success of the policies\ncolor of the cube", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("slot of its platform", fontsize=8)
    for ax in axes.flat:
        ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _success_map(ax, runs: pd.DataFrame, recorded: np.ndarray, unit: str = " %", counts: np.ndarray | None = None) -> None:
    ramp = matplotlib.colormaps["Blues"]
    wins, n = success_table(runs)
    rate = wins / np.maximum(n, 1)
    _cells(ax, rate, lambda c, s: f"{100 * rate[c, s]:.0f}{unit}", lambda v, c, s: ramp(0.06 + 0.84 * v), lambda v: "white" if v > 0.55 else "black", recorded,
           None if counts is None else lambda c, s: f"n={counts[c, s]}")


def _ending_bars(ax, datasets: list[str], results: dict, least: float = 6) -> list[tuple[str, dict]]:
    """One stacked bar for the recorded and one for the missing combinations of every dataset; shares below ``least`` % have no number."""
    bars = [(f"{d}, {part}", results[d]["together"][part]) for d in datasets for part in ("recorded", "missing") if results[d]["together"][part]["runs"]]
    for y, (_, entry) in enumerate(bars):
        left = 0.0
        for mode, color in zip(MODES, MODE_COLORS):
            width = 100 * entry["modes"][mode] / entry["runs"]
            ax.barh(y, width, left=left, height=0.68, color=color, edgecolor="white", lw=1.0)
            if width >= least:
                ax.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", fontsize=7.5, color="black" if mode in ("own platform", "not grasped") else "white")
            left += width
    ax.set(xlim=(0, 100), ylim=(len(bars) - 0.5, -0.5), xlabel="episodes (%)")
    ax.tick_params(labelsize=8, length=0)
    ax.xaxis.label.set_size(8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return bars


def plot_endings(datasets: list[str], results: dict, path: Path) -> None:
    """How the episodes ended, separately for recorded and missing combinations of every dataset."""
    parts = sum(bool(results[d]["together"][part]["runs"]) for d in datasets for part in ("recorded", "missing"))
    fig, ax = plt.subplots(figsize=(6.6, 0.34 * parts + 0.95))
    bars = _ending_bars(ax, datasets, results)
    policies = {d: len(results[d]["policies"]) for d in datasets}
    ax.set_yticks(range(len(bars)), [f"{name} ({policies[name.split(',')[0]]} x {entry['runs'] // policies[name.split(',')[0]]} episodes)" for name, entry in bars])
    handles = [Rectangle((0, 0), 1, 1, color=color) for color in MODE_COLORS]
    ax.legend(handles, MODES, ncols=len(MODES), loc="lower center", bbox_to_anchor=(0.36, 1.0), frameon=False, fontsize=7.5, handlelength=1, columnspacing=1.0)
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_overview(datasets: list[str], counts: dict, minimum: int, runs: dict[str, pd.DataFrame], results: dict, path: Path) -> None:
    """The figure of the report: success per combination, with n recorded episodes (recorded ones outlined), and the endings, side by side."""
    many = len(datasets) > 3
    width, height, bottom, side, gap, left = 7.4, 1.86 if many else 2.12, 0.42, 1.04 if many else 1.26, 0.1 if many else 0.14, 0.58  # inches
    fig = plt.figure(figsize=(width, height))

    def area(x: float, w: float):
        return fig.add_axes((x / width, bottom / height, w / width, side / height))

    for i, d in enumerate(datasets):
        ax = area(left + i * (side + gap), side)
        _success_map(ax, runs[d], counts[d] >= minimum, unit="", counts=counts[d])
        ax.set_title(d if many else f"{d}: success (%)", fontsize=8, pad=3)
        ax.set_xlabel("slot of its platform", fontsize=8, labelpad=2)
        ax.tick_params(labelsize=7 if many else 7.5, pad=2)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("color of the cube", fontsize=8, labelpad=2)
    start = left + len(datasets) * (side + gap) + 0.72
    ax = area(start, width - 0.12 - start)
    bars = _ending_bars(ax, datasets, results, least=9)
    ax.set_yticks(range(len(bars)), [name.replace(", ", " ") for name, _ in bars])
    ax.tick_params(labelsize=7.5, pad=2)
    ax.xaxis.labelpad = 2
    handles = [Rectangle((0, 0), 1, 1, color=color) for color in MODE_COLORS]
    style = dict(frameon=False, fontsize=7, handlelength=0.9, handletextpad=0.4)
    if many:  # one row above everything
        fig.legend(handles, MODES, ncols=len(MODES), loc="upper right", bbox_to_anchor=(0.995, 1.0), columnspacing=1.6, borderaxespad=0.1, **style)
    else:
        ax.legend(handles, MODES, ncols=3, loc="lower right", bbox_to_anchor=(1.03, 0.98), columnspacing=0.9, labelspacing=0.25, **style)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _pct(entry: dict, policies: list[dict] | None = None) -> str:
    """Successes with the Wilson interval of one policy, or for several policies with the range of their rates: they ran the same episodes, so
    their runs are not independent."""
    if not entry["runs"]:
        return "-"
    low, high = (entry["low"], entry["high"]) if policies is None else (min(p["rate"] for p in policies), max(p["rate"] for p in policies))
    return f"{entry['successes']}/{entry['runs']} = {100 * entry['rate']:.1f} % " + (f"[{100 * low:.0f}, {100 * high:.0f}]" if policies is None else f"({100 * low:.0f} to {100 * high:.0f})")


def _right(entry: dict) -> str:
    return "{right}/{reached}".format(**entry["right_platform"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs=2, action="append", required=True, metavar=("DATASET", "STORE"))
    ap.add_argument("--policy", nargs=2, action="append", required=True, metavar=("DATASET", "ROLLOUT_FOLDER"))
    ap.add_argument("--out", type=Path, default=Path("cube_sorting"))
    args = ap.parse_args(argv)
    stores = dict(args.store)
    if unknown := sorted({d for d, _ in args.policy} - set(stores)):
        ap.error(f"--policy without a --store: {', '.join(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)

    results, counts, runs, loaded, starts, minimum = {}, {}, {}, {}, {}, 0
    datasets = [d for d in stores if any(d == p for p, _ in args.policy)]
    for d in datasets:
        counts[d], minimum = recorded_combinations(Path(stores[d]))
        recorded, shown = counts[d] >= minimum, recorded_arrangements(Path(stores[d]))
        policies = loaded[d] = {}
        for folder in (Path(f) for dataset, f in args.policy if dataset == d):
            if (name := folder.name) in starts:
                raise SystemExit(f"error: two --policy folders are called {name}")
            policies[name], starts[name] = load_policy(folder)
            first = next(iter(starts))
            if problem := different_start(starts[first], starts[name]):
                raise SystemExit(f"error: {first} and {name} were not evaluated on the same episodes: {problem}")
        runs[d] = pd.concat(policies.values())
        wins, n = success_table(runs[d])
        results[d] = {
            "episodes_per_combination": counts[d].tolist(), "minimum": minimum,
            "episodes_per_arrangement": {" ".join(map(str, a)): shown[a] for a in itertools.permutations(range(3))},
            "policies": {name: describe(p, recorded, shown) | {"successes_per_combination": success_table(p)[0].tolist()} for name, p in policies.items()},
            "together": describe(runs[d], recorded, shown), "right_platform_without_looking": without_looking(recorded),
            "successes_per_combination": wins.tolist(), "runs_per_combination": n.tolist(),
        }
        for entry in results[d]["together"].values():
            del entry["low"], entry["high"]  # the policies ran the same episodes, so an interval over all their runs would be too narrow

    for d in datasets:
        r = results[d]
        each = list(r["policies"].values())
        print(f"\n{d}: {int((counts[d] >= minimum).sum())} of 9 combinations recorded (>= {minimum} episodes), "
              f"{sum(n > 0 for n in r['episodes_per_arrangement'].values())} of 6 arrangements of the platforms")
        for name, p in r["policies"].items():
            print(f"  {name:16s} " + " | ".join(f"{part} {_pct(p[part])}" for part in ("all", "recorded", "missing")))
        print(f"  {'together':16s} " + " | ".join(f"{part} {_pct(r['together'][part], [p[part] for p in each])}" for part in ("all", "recorded", "missing")))
        for part in ("recorded", "missing"):
            modes = r["together"][part]["modes"]
            print(f"  ended, {part:8s}: " + ", ".join(f"{m} {modes[m]}" for m in MODES))
        wrong = r["together"]["missing"]
        if wrong["modes"]["wrong platform"] and ((counts[d] >= minimum).sum(axis=1) == 1).all():
            print(f"  missing combinations, wrong platform: {wrong['wrong_platform_in_a_recorded_slot_of_the_color']} of {wrong['modes']['wrong platform']} "
                  "in the one slot that the dataset has for this color (by chance 1 in 2)")
        print(f"  on the right platform, of the cubes that reached one: recorded {', '.join(_right(p['recorded']) for p in each)} "
              f"(without a look at the platforms {100 * (r['right_platform_without_looking'] or 0):.0f} %)"
              + (f"; missing {', '.join(_right(p['missing']) for p in each)} (0 %; a random platform 33 %)" if wrong["runs"] else ""))
        for part in ("missing, arrangement shown", "missing, arrangement never shown"):
            if r["together"][part]["runs"]:
                print(f"  {part}: {_pct(r['together'][part], [p[part] for p in each])}")

    gaps = protocol_gaps(loaded)
    print("\nProtocol: " + ("complete, all policies ran the same 180 episodes" if not gaps else "NOT complete, the lines below are preliminary: " + "; ".join(gaps)))
    checks = expectations({d: list(results[d]["policies"].values()) for d in datasets})
    print("\nExpectations (every policy)")
    for row in checks:
        print(f"  {row['number']}. {row['dataset']}: {row['text']}: {', '.join(f'{v:g}' for v in row['values'])} -> {'met' if row['met'] else 'NOT met'}")
    rates = {d: [p["all"]["successes"] for p in results[d]["policies"].values()] for d in datasets}
    ranking = [
        {"better": a, "than": b, "successes": [rates[a], rates[b]], "holds": better(rates[a], rates[b]), "by_chance": chance(len(rates[a]), len(rates[b]))}
        for a, b in itertools.permutations(datasets, 2)
    ]
    print("Rule (each policy of one dataset beats each of the other)")
    for row in ranking:
        if row["holds"]:
            print(f"  {row['better']} is better than {row['than']} ({row['successes'][0]} vs {row['successes'][1]}; by chance 1 in {1 / row['by_chance']:.0f})")
    if not any(row["holds"] for row in ranking):
        print("  no dataset is better than another")

    parts = same_episodes(loaded, {d: counts[d] >= minimum for d in datasets})
    if parts:
        print("Same episodes, two datasets (successes per policy; better by the rule)")
    for row in parts:
        wins = " vs ".join(f"{d} {w}" for d, w in row["successes"].items())
        print(f"  {row['combinations']} combination(s) {row['part']}, {row['episodes']} episodes: {wins} -> {row['better'] or 'neither'}")

    summary = {"protocol_gaps": gaps, "datasets": results, "expectations": checks, "rule": ranking, "same_episodes": parts}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    plot_combinations(datasets, counts, minimum, runs, args.out / "combinations.png")
    plot_endings(datasets, results, args.out / "endings.png")
    plot_overview(datasets, counts, minimum, runs, results, args.out / "overview.png")
    print(f"\nWrote {args.out}/summary.json, combinations.png, endings.png and overview.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
