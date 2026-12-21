#!/usr/bin/env python3
"""What the training loss hides: loss (left) and planned grasps of the saved checkpoints (right) over the training steps.

The right panel takes the file of probe_offsets.py, run with one --policy per checkpoint and labels "<run>@<step>". It
shows the median distance between the planned grasp and the cup on the same recorded views for every checkpoint. The
number at the end of a line is the success rate of the last checkpoint in a rollout. A run given with --again is a further
training on the data of the run with the same label, in the order given: same colour, dashed for the second training and
dash-dotted for the third.

Usage (general environment):
  python plot_training_runs.py --plans outputs/analysis/probe_offsets_steps/probe_offsets.json \
      --run "Iteration 3" it3 <train_it3.log> outputs/rollout_record/act_it3/rollout.jsonl \
      --again "Iteration 3" it3_s1001 <train_it3_s1001.log> outputs/rollout_record/act_it3_s1001/rollout.jsonl \
      --out outputs/analysis/training_runs.png

Use "-" for a log or a rollout that does not exist (the run is then missing in that panel, or has no number).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_train_loss import RUN_COLORS, parse_log  # noqa: E402
from summarize_rollout import COUNTED, load_log  # noqa: E402

LIMIT_CM = 1.25  # a first grasp within this distance nearly always succeeds (plot_grasp_error.py --near)
SMOOTH = 1000  # steps
LINES = {1: "-", 2: (0, (4, 1.6)), 3: (0, (6, 1.5, 1.2, 1.5))}  # line style of the first, second and third training
ORDINAL = {2: "second", 3: "third"}


def checkpoints(plans: dict, key: str) -> tuple[list[int], list[float]]:
    """Steps of the run's checkpoints and the median distance of their planned grasps (cm)."""
    found = {}
    for label, policy in plans["policies"].items():
        run, _, step = label.rpartition("@")
        if run == key:
            found[int(step)] = policy["distance_cm"]["median"]
    if not found:
        raise SystemExit(f"error: no '{key}@<step>' in the file of probe_offsets.py")
    steps = sorted(found)
    return steps, [found[s] for s in steps]


def success_rate(log: str) -> float | None:
    if log == "-":
        return None
    status = load_log(Path(log))[1]["status"]
    counted = status[status.isin(COUNTED)]
    return float((counted == "succeeded").mean()) if len(counted) else None


def spread(values: list[float], gap: float) -> list[float]:
    """Move label positions apart until neighbours are at least `gap` apart, keeping their order and their centre."""
    order = sorted(range(len(values)), key=values.__getitem__)
    groups = [[[i], values[i]] for i in order]  # members, centre
    merged = True
    while merged:
        merged = False
        for a, b in zip(groups, groups[1:]):
            if b[1] - a[1] < gap * (len(a[0]) + len(b[0])) / 2:
                n, m = len(a[0]), len(b[0])
                a[1], a[0] = (a[1] * n + b[1] * m) / (n + m), a[0] + b[0]
                groups.remove(b)
                merged = True
                break
    out = [0.0] * len(values)
    for members, centre in groups:
        for k, i in enumerate(members):
            out[i] = centre + gap * (k - (len(members) - 1) / 2)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", type=Path, required=True)
    for flag in ("--run", "--again"):
        ap.add_argument(flag, nargs=4, action="append", default=[], metavar=("LABEL", "KEY", "TRAIN_LOG", "ROLLOUT"))
    ap.add_argument("--out", type=Path, default=Path("training_runs.png"))
    args = ap.parse_args(argv)
    if not args.run:
        ap.error("give at least one --run")
    plans, first = json.loads(args.plans.read_text()), [r[0] for r in args.run]
    unknown = [r[0] for r in args.again if r[0] not in first]
    if unknown:
        ap.error(f"--again without a --run of the same label: {', '.join(unknown)}")
    if any([r[0] for r in args.again].count(label) > len(LINES) - 1 for label in first):
        ap.error(f"at most {len(LINES) - 1} --again per label")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    fig, (loss_ax, plan_ax) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ends, summary, trainings = [], [], {}
    for again, (label, key, log, rollout) in [(False, r) for r in args.run] + [(True, r) for r in args.again]:
        training = trainings[label] = trainings.get(label, 1) + 1 if again else 1
        number = int(m.group()) if (m := re.search(r"\d+", label)) else first.index(label) + 1
        style = {"color": RUN_COLORS[(number - 1) % len(RUN_COLORS)], "ls": LINES[training]}
        entry = {"label": label, "key": key, "again": again, "training": training, "success_rate": success_rate(rollout)}
        if log != "-":
            df, freq = parse_log(Path(log))
            if df.empty:
                raise SystemExit(f"error: no training loss in {log}")
            loss = df["loss"].rolling(max(1, SMOOTH // (freq or SMOOTH)), min_periods=1).mean()
            loss_ax.plot(df["step"] / 1000, loss, lw=1.2, label=None if again else label, **style)
            entry["mean_loss_last_10pct"] = float(df["loss"].tail(max(1, len(df) // 10)).mean())
        if key != "-":
            steps, medians = checkpoints(plans, key)
            plan_ax.plot([s / 1000 for s in steps], medians, lw=1.6, marker="o", ms=3.5, label=label, **style)
            entry |= {"steps": steps, "median_cm": medians}
            if entry["success_rate"] is not None:
                ends.append((medians[-1], entry["success_rate"]))
        summary.append(entry)

    loss_ax.set_yscale("log")
    loss_ax.set(title="(a) Training loss", xlabel="training steps (thousands)", ylabel="loss")
    for training in sorted({e["training"] for e in summary} - {1}):
        loss_ax.plot([], [], color="0.3", lw=1.2, ls=LINES[training], label=f"{ORDINAL[training]} training")
    loss_ax.legend(frameon=False, fontsize=7)
    plan_ax.set(title="(b) Planned grasps of the checkpoints", xlabel="training steps (thousands)",
                ylabel="distance to the cup (cm)")
    top = max(m for e in summary for m in e.get("median_cm", [0]))
    plan_ax.set_ylim(0, 1.12 * max(top, LIMIT_CM))
    low, high = plan_ax.get_xlim()
    right = max((e["steps"][-1] / 1000 for e in summary if "steps" in e), default=high)
    plan_ax.plot([low, right], [LIMIT_CM] * 2, color="0.35", lw=0.9, ls=":", zorder=1)
    labels = [(y, f"{100 * rate:.0f} %", 8, "0.15") for y, rate in ends] + [(LIMIT_CM, f"{LIMIT_CM:g} cm", 7, "0.35")]
    for (_, text, size, color), y in zip(labels, spread([label[0] for label in labels], 0.075 * plan_ax.get_ylim()[1])):
        plan_ax.text(right + 0.035 * (high - low), y, text, va="center", fontsize=size, color=color)
    plan_ax.set_xlim(low, high + 0.16 * (high - low))
    if ends:
        plan_ax.text(1.0, 1.0, "success", transform=plan_ax.transAxes, ha="right", va="top", fontsize=7, color="0.35")
    for ax in (loss_ax, plan_ax):
        ax.grid(True, lw=0.3, color="0.88")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=250)
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    for e in summary:
        repeat = f" ({ORDINAL[e['training']]} training)" if e["again"] else ""
        print(f"{e['label']}{repeat}: "
              + (f"loss {e['mean_loss_last_10pct']:.4f}; " if "mean_loss_last_10pct" in e else "")
              + ("planned grasps " + ", ".join(f"{s // 1000}k {m:.2f}" for s, m in zip(e["steps"], e["median_cm"])) + " cm; " if "steps" in e else "")
              + (f"success {100 * e['success_rate']:.0f} %" if e["success_rate"] is not None else "no rollout"))
    print(f"wrote {args.out} and {args.out.with_suffix('.json').name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
