#!/usr/bin/env python3
"""Summarize one or more rollout logs written by scripts/rollout.py.

Each log is outputs/rollout/<timestamp>.jsonl: one header line, then one
{"type": "episode", ...} line per episode (docs/rollout.md section 3).

For every log this reports
  * counts by status (succeeded / failed / aborted; aborted is excluded),
  * success rate with a 95% Wilson score interval,
  * success rate per instruction form (name form "blue cup" vs color form
    "blue object"; an instruction containing the word "object" is the color form),
  * optionally, success inside vs outside the rectangles / ranges of the specs
    (--pose-spec, --light-spec).  This is only the spec region, not the
    dataset's per-cell coverage; use `store.py compare` for the latter.
and writes
  * <out>/summary.json and <out>/summary.csv (one row per log),
  * <out>/positions_<label>.png  (initial xy of blue_cup and pink_cup, colored by success),
  * <out>/lighting_<label>.png   (intensity vs color temperature, colored by success).

Usage:
  python -I summarize_rollout.py iter1.jsonl iter2.jsonl --labels iter1 iter2 --out out/ \
      [--pose-spec object_pose.ttl] [--light-spec image_augmentation.ttl]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OBJECTS = ("blue_cup", "pink_cup")
LIGHT = "rect_light"
COUNTED = ("succeeded", "failed")
COLOR_SUCCESS = "#2a78d6"  # blue and red stay apart for colour-blind readers, green and red do not
COLOR_FAILURE = "#dc3c3d"


# ---------------------------------------------------------------- statistics
def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(successes: int, n: int) -> dict:
    lo, hi = wilson(successes, n)
    return {
        "n": n,
        "successes": successes,
        "success_rate": successes / n if n else None,
        "ci95_low": None if math.isnan(lo) else lo,
        "ci95_high": None if math.isnan(hi) else hi,
    }


# ---------------------------------------------------------------- parsing
def instruction_form(text: str | None) -> str:
    """'color' if the text refers to objects as '<color> object', 'name' otherwise.

    One episode uses one form for both objects; an instruction mixing the two
    (e.g. 'blue cup ... pink object') is reported as 'mixed'.
    """
    if not text:
        return "unknown"
    words = re.findall(r"[a-z]+", text.lower())
    has_object = "object" in words or "objects" in words
    has_cup = "cup" in words or "cups" in words
    if has_object and has_cup:
        return "mixed"
    return "color" if has_object else "name"


def load_log(path: Path) -> tuple[dict, pd.DataFrame]:
    header: dict = {}
    rows: dict[int, dict] = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(f"warning: {path}:{lineno}: not JSON, skipped", file=sys.stderr)
            continue
        if rec.get("type") == "header":
            header = rec
            continue
        if rec.get("type") != "episode":
            continue
        factors = rec.get("factors") or {}
        pos = factors.get("object_position") or {}
        light = (factors.get("lighting") or {}).get(LIGHT)
        row = {
            "episode": rec.get("episode", lineno),
            "status": rec.get("status"),
            "instruction": rec.get("instruction"),
            "form": instruction_form(rec.get("instruction")),
            "intensity": light[0] if light else float("nan"),
            "color_temperature": light[1] if light else float("nan"),
        }
        for obj in OBJECTS:
            xyz = pos.get(obj)
            row[f"{obj}_x"] = xyz[0] if xyz else float("nan")
            row[f"{obj}_y"] = xyz[1] if xyz else float("nan")
        if row["episode"] in rows:
            print(f"warning: {path}: episode {row['episode']} repeated, keeping the last", file=sys.stderr)
        rows[row["episode"]] = row
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["episode"]))
    if df.empty:
        df = pd.DataFrame(columns=["episode", "status", "instruction", "form"])
    return header, df


# ---------------------------------------------------------------- specs (optional)
def _num(text: str, key: str) -> float | None:
    m = re.search(rf"cp:{key}\s+(-?[0-9.]+)", text)
    return float(m.group(1)) if m else None


def parse_pose_spec(path: Path) -> dict[str, tuple[float, float, float, float]]:
    """Area rectangle (xmin, xmax, ymin, ymax) per object from an object_pose.ttl copy."""
    text = re.sub(r"#.*", "", path.read_text())
    areas = {}
    for m in re.finditer(r"spec:(\w+)_area\s+a\s+cp:AreaConfiguration\s*;(.*?)\s\.\s", text, re.S):
        body = m.group(2)
        vals = [_num(body, k) for k in ("areaXMin", "areaXMax", "areaYMin", "areaYMax")]
        if all(v is not None for v in vals):
            areas[m.group(1)] = tuple(vals)  # type: ignore[assignment]
    return areas


def parse_light_spec(path: Path) -> tuple[float, float, float, float] | None:
    """(intensity min, max, color temperature min, max) from an image_augmentation.ttl copy."""
    text = re.sub(r"#.*", "", path.read_text())
    vals = [_num(text, k) for k in ("intensityMin", "intensityMax", "colorTemperatureMin", "colorTemperatureMax")]
    return tuple(vals) if all(v is not None for v in vals) else None  # type: ignore[return-value]


def inside_mask(df: pd.DataFrame, areas: dict, light: tuple | None) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for obj, (x0, x1, y0, y1) in areas.items():
        if f"{obj}_x" in df:
            mask &= df[f"{obj}_x"].between(x0, x1) & df[f"{obj}_y"].between(y0, y1)
    if light is not None and "intensity" in df:
        i0, i1, t0, t1 = light
        mask &= df["intensity"].between(i0, i1) & df["color_temperature"].between(t0, t1)
    return mask


# ---------------------------------------------------------------- figures
def _scatter(ax, df, x, y, marker, label_prefix):
    for ok, color, name in ((True, COLOR_SUCCESS, "success"), (False, COLOR_FAILURE, "failure")):
        sub = df[df["succeeded"] == ok]
        ax.scatter(sub[x], sub[y], c=color, marker=marker, s=28, alpha=0.85,
                   edgecolors="white", linewidths=0.4, label=f"{label_prefix} {name} ({len(sub)})")


def plot_positions(df: pd.DataFrame, label: str, out: Path, areas: dict) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for obj, marker in zip(OBJECTS, ("o", "^")):
        if f"{obj}_x" in df:
            _scatter(ax, df, f"{obj}_x", f"{obj}_y", marker, obj)
        if obj in areas:
            x0, x1, y0, y1 = areas[obj]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.0,
                                       ec="0.4"))
            ax.text(x0, y1, f" {obj} spec area", fontsize=7, va="bottom", color="0.35")
    ax.set_xlabel("x (m, env-local)")
    ax.set_ylabel("y (m, env-local)")
    ax.set_title(f"Initial cup positions vs. outcome ({label})", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(fontsize=7, loc="best", frameon=False)
    fig.tight_layout()
    path = out / f"positions_{label}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_lighting(df: pd.DataFrame, label: str, out: Path, light: tuple | None) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    _scatter(ax, df, "intensity", "color_temperature", "o", LIGHT)
    if light is not None:
        i0, i1, t0, t1 = light
        ax.add_patch(plt.Rectangle((i0, t0), i1 - i0, t1 - t0, fill=False, ls="--", lw=1.0, ec="0.4"))
    ax.set_xlabel("intensity")
    ax.set_ylabel("color temperature (K)")
    ax.set_title(f"Lighting vs. outcome ({label})", fontsize=10)
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(fontsize=7, loc="best", frameon=False)
    fig.tight_layout()
    path = out / f"lighting_{label}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- main
def summarize(path: Path, label: str, out: Path, areas: dict, light: tuple | None, figures: bool) -> dict:
    header, df = load_log(path)
    status_counts = {s: int((df["status"] == s).sum()) for s in ("succeeded", "failed", "aborted")}
    other = int((~df["status"].isin(["succeeded", "failed", "aborted"])).sum()) if len(df) else 0
    if other:
        status_counts["other"] = other
    counted = df[df["status"].isin(COUNTED)].copy()
    counted["succeeded"] = counted["status"] == "succeeded"

    result = {
        "label": label,
        "log": str(path),
        "header": {k: header.get(k) for k in ("task", "eval_file", "seed", "checkpoint", "num_envs",
                                               "episode_length_s")},
        "status_counts": status_counts,
        "overall": rate(int(counted["succeeded"].sum()), len(counted)),
        "by_instruction_form": {
            form: rate(int(g["succeeded"].sum()), len(g)) for form, g in counted.groupby("form")
        },
    }
    if areas or light is not None:
        mask = inside_mask(counted, areas, light)
        result["spec_region"] = {
            "inside": rate(int(counted[mask]["succeeded"].sum()), int(mask.sum())),
            "outside": rate(int(counted[~mask]["succeeded"].sum()), int((~mask).sum())),
        }
    if figures and len(counted):
        result["figures"] = [str(plot_positions(counted, label, out, areas)),
                             str(plot_lighting(counted, label, out, light))]
    counted.to_csv(out / f"episodes_{label}.csv", index=False)
    return result


def fmt_rate(r: dict) -> str:
    if not r["n"]:
        return "n/a (0)"
    return f"{100 * r['success_rate']:.1f}% [{100 * r['ci95_low']:.1f}, {100 * r['ci95_high']:.1f}] ({r['successes']}/{r['n']})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path, help="rollout .jsonl logs")
    ap.add_argument("--labels", nargs="+", help="one label per log (default: file stem)")
    ap.add_argument("--out", type=Path, default=Path("analysis_out"), help="output directory")
    ap.add_argument("--pose-spec", type=Path, help="object_pose.ttl: draw areas, split inside/outside")
    ap.add_argument("--light-spec", type=Path, help="image_augmentation.ttl: draw range, split inside/outside")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    labels = args.labels or [p.stem for p in args.logs]
    if len(labels) != len(args.logs):
        ap.error("--labels needs one label per log")
    if len(set(labels)) != len(labels):
        ap.error("labels must be unique")
    args.out.mkdir(parents=True, exist_ok=True)
    areas = parse_pose_spec(args.pose_spec) if args.pose_spec else {}
    light = parse_light_spec(args.light_spec) if args.light_spec else None

    results = [summarize(p, lab, args.out, areas, light, not args.no_figures) for p, lab in zip(args.logs, labels)]

    table = []
    for r in results:
        row = {"label": r["label"], **{f"n_{k}": v for k, v in r["status_counts"].items()}}
        for key, val in r["overall"].items():
            row[f"overall_{key}"] = val
        for form, fr in r["by_instruction_form"].items():
            row[f"{form}_n"] = fr["n"]
            row[f"{form}_success_rate"] = fr["success_rate"]
        if "spec_region" in r:
            for side, sr in r["spec_region"].items():
                row[f"{side}_n"] = sr["n"]
                row[f"{side}_success_rate"] = sr["success_rate"]
        table.append(row)
    pd.DataFrame(table).to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2))

    print(f"{'label':<12} {'succ':>5} {'fail':>5} {'abrt':>5}  success rate [95% Wilson CI]")
    for r in results:
        c = r["status_counts"]
        print(f"{r['label']:<12} {c['succeeded']:>5} {c['failed']:>5} {c['aborted']:>5}  {fmt_rate(r['overall'])}")
        for form, fr in sorted(r["by_instruction_form"].items()):
            print(f"{'':<12}   form={form:<7} {fmt_rate(fr)}")
        for side, sr in r.get("spec_region", {}).items():
            print(f"{'':<12}   spec {side:<7} {fmt_rate(sr)}")
    print(f"wrote {args.out / 'summary.json'} and {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
