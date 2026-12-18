#!/usr/bin/env python3
"""Episode-by-episode comparison of two rollouts that used the same evaluation seed.

scripts/rollout.py derives the cup positions, lighting and wording of episode i only from
(seed, factor, i), so two policies evaluated with the same seed and eval file start episode i from
the same state.  The outcomes are therefore paired, and this script
  * checks the pairing (same eval file hash, seed and episode length; same factors per episode),
  * prints the 2x2 table of outcomes,
  * tests the difference with the exact two-sided McNemar test,
  * gives the success-rate difference B - A with a 95% interval for paired proportions
    (Newcombe 1998, method 10),
  * repeats this for the episodes of each instruction form, and for those in which the pink cup stands
    more than 5 cm nearer the robot than the blue cup (the starts that the recording of iteration 2 lost),
  * optionally (--events, the CSV files of failure_modes.py) tests how often the blue cup is lifted,
  * optionally (--coverage-dataset with --spec) splits the pairs by whether the start state lies in a
    spec cell that the given dataset fills, to show where a change of data helped.  Cells, minimum
    counts and the treatment of cell edges are those of the course's store.py.

Usage (general environment):
  python -I paired_compare.py it1.jsonl it2.jsonl --labels it1 it2 --out out/ \
      [--events failure_modes_it1.csv failure_modes_it2.csv] \
      [--coverage-dataset datasets/<user>/cupstack_it1 --spec object_pose.ttl image_augmentation.ttl]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_rollout import COUNTED, OBJECTS, load_log, rate, wilson  # noqa: E402

FACTORS = [f"{o}_{a}" for o in OBJECTS for a in ("x", "y")] + ["intensity", "color_temperature"]
CP = "http://taica.course/cp/ontology#"
NEARER = 0.05  # m, y_blue - y_pink; the robot stands at small y


# ---------------------------------------------------------------- statistics
def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)


def paired_difference_ci(both: int, only_a: int, only_b: int, neither: int) -> tuple[float, float, float]:
    """p_B - p_A and its 95% interval: Newcombe (1998) method 10 for paired proportions."""
    n = both + only_a + only_b + neither
    if n == 0:
        return (float("nan"),) * 3
    s_b, s_a = both + only_b, both + only_a
    p_b, p_a = s_b / n, s_a / n
    l_b, u_b = wilson(s_b, n)
    l_a, u_a = wilson(s_a, n)
    num = both * neither - only_a * only_b
    if num > n / 2:
        num -= n / 2
    elif num >= 0:
        num = 0.0
    den = math.sqrt(s_b * (n - s_b) * s_a * (n - s_a))
    phi = num / den if den else 0.0
    d = p_b - p_a
    low = d - math.sqrt(max(0.0, (p_b - l_b) ** 2 - 2 * phi * (p_b - l_b) * (u_a - p_a) + (u_a - p_a) ** 2))
    high = d + math.sqrt(max(0.0, (u_b - p_b) ** 2 - 2 * phi * (u_b - p_b) * (p_a - l_a) + (p_a - l_a) ** 2))
    return d, max(-1.0, low), min(1.0, high)


def paired_summary(ok_a: pd.Series, ok_b: pd.Series) -> dict:
    both = int((ok_a & ok_b).sum())
    only_a = int((ok_a & ~ok_b).sum())
    only_b = int((~ok_a & ok_b).sum())
    neither = int((~ok_a & ~ok_b).sum())
    d, low, high = paired_difference_ci(both, only_a, only_b, neither)
    n = both + only_a + only_b + neither
    return {
        "n_pairs": n, "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
        "a": rate(both + only_a, n), "b": rate(both + only_b, n),
        "difference_b_minus_a": None if n == 0 else d,
        "ci95_low": None if n == 0 else low, "ci95_high": None if n == 0 else high,
        "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
    }


# ---------------------------------------------------------------- pairing
def pair_logs(path_a: Path, path_b: Path, tol: float = 1e-4) -> pd.DataFrame:
    head_a, a = load_log(path_a)
    head_b, b = load_log(path_b)
    for key in ("eval_sha256", "seed", "episode_length_s", "task"):
        if head_a.get(key) != head_b.get(key):
            raise SystemExit(f"not comparable: header field {key!r} differs ({head_a.get(key)!r} vs {head_b.get(key)!r})")
    for path, df in ((path_a, a), (path_b, b)):
        unknown = set(df["status"]) - {*COUNTED, "aborted"}
        if unknown:
            raise SystemExit(f"{path}: unknown episode status {sorted(map(str, unknown))}")
        if not np.isfinite(df[FACTORS].to_numpy(float)).all():
            raise SystemExit(f"{path}: an episode lacks a cup position or a lighting value")
    a = a[a["status"].isin(COUNTED)]
    b = b[b["status"].isin(COUNTED)]
    m = a.merge(b, on="episode", suffixes=("_a", "_b"), validate="one_to_one")
    dropped = len(a) + len(b) - 2 * len(m)
    if dropped:
        print(f"warning: {dropped} counted episode(s) without a partner were ignored", file=sys.stderr)
    for f in FACTORS:
        scale = 1.0 if f.startswith(OBJECTS) else 1e3  # lighting values are in the thousands
        diff = (m[f"{f}_a"] - m[f"{f}_b"]).abs().max()
        if len(m) and not diff <= tol * scale:
            raise SystemExit(f"not paired: {f} differs by up to {diff} between the logs")
    if len(m) and (m["instruction_a"] != m["instruction_b"]).any():
        raise SystemExit("not paired: the instructions differ between the logs")
    m = m.rename(columns={f"{f}_a": f for f in FACTORS + ["instruction", "form"]})
    m["ok_a"] = m["status_a"] == "succeeded"
    m["ok_b"] = m["status_b"] == "succeeded"
    return m[["episode", "instruction", "form", *FACTORS, "ok_a", "ok_b"]]


def lifted(m: pd.DataFrame, path: Path) -> pd.Series:
    """Whether the blue cup was lifted in each of the paired episodes, from a CSV file of failure_modes.py."""
    events = pd.read_csv(path).set_index("episode")
    found = events.reindex(m["episode"])
    if found["lifted"].isna().any() or not np.allclose(found[FACTORS[:4]], m[FACTORS[:4]], atol=1e-4):
        raise SystemExit(f"{path} does not belong to these rollouts")
    return found["lifted"].astype(bool).set_axis(m.index)


# ---------------------------------------------------------------- dataset coverage
def spec_grids(paths: list[Path]) -> dict[str, dict]:
    """Grid of every position and lighting requirement: columns, ranges, cell counts, minimum."""
    from data_verification.grid import dec
    from rdflib import RDF, Graph, Namespace

    cp = Namespace(CP)
    graph = Graph()
    for path in paths:
        graph.parse(path, format="turtle")

    def get(node, *keys):
        return [graph.value(node, cp[k]) for k in keys]

    grids = {}
    for req in graph.subjects(RDF.type, cp.ObjectPositionRequirement):
        name = str(graph.value(graph.value(req, cp.hasTaskObject), cp.name))
        area = graph.value(req, cp.hasAreaConfiguration)
        x0, x1, y0, y1 = map(dec, get(area, "areaXMin", "areaXMax", "areaYMin", "areaYMax"))
        nx, ny = map(int, get(graph.value(area, cp.hasCoverageGrid), "numCellW", "numCellH"))
        grids[name] = {"columns": (f"{name}_x", f"{name}_y"), "x": (x0, x1, nx), "y": (y0, y1, ny),
                       "min": int(graph.value(req, cp.minEpisodesPerCell))}
    for req in graph.subjects(RDF.type, cp.LightingRequirement):
        i0, i1, t0, t1 = map(dec, get(req, "intensityMin", "intensityMax", "colorTemperatureMin", "colorTemperatureMax"))
        ni, nt = map(int, get(req, "numBinsIntensity", "numBinsColorTemperature"))
        grids["lighting"] = {"columns": ("intensity", "color_temperature"), "x": (i0, i1, ni), "y": (t0, t1, nt),
                             "min": int(graph.value(req, cp.minEpisodesPerCell))}
    if not grids:
        raise SystemExit("no position or lighting requirement found in the given specs")
    return grids


def cells(df: pd.DataFrame, grid: dict) -> list[tuple[int, int] | None]:
    """Spec cell of every row, None outside the spec range."""
    from data_verification.grid import lattice_index

    def index(value: float, lo: Decimal, hi: Decimal, n: int) -> int | None:
        v = Decimal(str(round(float(value), 6)))  # as the store records it (data_verification/graph.py)
        return lattice_index(v, lo, hi, n) if lo <= v <= hi else None

    cx, cy = grid["columns"]
    out = []
    for vx, vy in zip(df[cx], df[cy]):
        i, j = index(vx, *grid["x"]), index(vy, *grid["y"])
        out.append(None if i is None or j is None else (i, j))
    return out


def dataset_starts(root: Path) -> pd.DataFrame:
    """First frame of every episode: cup xy and lighting."""
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    cols = ["episode_index", "frame_index", "lighting.rect_light", *(f"object_position.{o}" for o in OBJECTS)]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"]).groupby("episode_index").first()
    out = pd.DataFrame(index=df.index)
    for o in OBJECTS:
        xyz = np.stack(df[f"object_position.{o}"].to_numpy())
        out[f"{o}_x"], out[f"{o}_y"] = xyz[:, 0], xyz[:, 1]
    light = np.stack(df["lighting.rect_light"].to_numpy())
    out["intensity"], out["color_temperature"] = light[:, 0], light[:, 1]
    return out


def covered(df: pd.DataFrame, data: pd.DataFrame, grids: dict[str, dict]) -> dict[str, pd.Series]:
    """Per requirement: does each row start in a cell that the dataset fills to the spec's minimum?"""
    result: dict[str, pd.Series] = {}
    for name, grid in grids.items():
        counts = Counter(c for c in cells(data, grid) if c is not None)
        result[name] = pd.Series([c is not None and counts[c] >= grid["min"] for c in cells(df, grid)],
                                 index=df.index, dtype=bool)
    cups = [result[o] for o in OBJECTS if o in result]
    if len(cups) > 1:
        result["both cups"] = cups[0] & cups[1]
        if "lighting" in result:
            result["cups and lighting"] = result["both cups"] & result["lighting"]
    return result


# ---------------------------------------------------------------- main
def describe(name: str, s: dict, la: str, lb: str) -> str:
    if not s["n_pairs"]:
        return f"{name:<34} n=  0"
    return (f"{name:<34} n={s['n_pairs']:>3}  {la} {100 * s['a']['success_rate']:5.1f}%  {lb} {100 * s['b']['success_rate']:5.1f}%  "
            f"diff {100 * s['difference_b_minus_a']:+6.1f} [{100 * s['ci95_low']:+.1f}, {100 * s['ci95_high']:+.1f}] pp  "
            f"both/{la} only/{lb} only/neither {s['both']}/{s['only_a']}/{s['only_b']}/{s['neither']}  p={s['mcnemar_exact_p']:.2g}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_a", type=Path)
    ap.add_argument("log_b", type=Path)
    ap.add_argument("--labels", nargs=2, default=("A", "B"))
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    ap.add_argument("--coverage-dataset", type=Path, help="dataset whose filled cells split the pairs (usually A's)")
    ap.add_argument("--spec", nargs="+", type=Path, help="object_pose.ttl and/or image_augmentation.ttl")
    ap.add_argument("--events", nargs=2, type=Path, metavar=("CSV_A", "CSV_B"), help="failure_modes_<label>.csv of both rollouts")
    args = ap.parse_args(argv)
    la, lb = args.labels
    args.out.mkdir(parents=True, exist_ok=True)

    m = pair_logs(args.log_a, args.log_b)
    result = {"labels": [la, lb], "logs": [str(args.log_a), str(args.log_b)],
              "overall": paired_summary(m["ok_a"], m["ok_b"]), "splits": {}}
    print(describe("all episodes", result["overall"], la, lb))
    for form, g in m.groupby("form"):
        result["splits"][f"form={form}"] = paired_summary(g["ok_a"], g["ok_b"])
        print(describe(f"form={form}", result["splits"][f"form={form}"], la, lb))
    nearer = m["blue_cup_y"] - m["pink_cup_y"] > NEARER
    for name, sel in ((f"pink cup > {100 * NEARER:.0f} cm nearer", nearer), ("other positions", ~nearer)):
        result["splits"][name] = paired_summary(m.loc[sel, "ok_a"], m.loc[sel, "ok_b"])
        print(describe(name, result["splits"][name], la, lb))
    if args.events:
        result["blue_cup_lifted"] = paired_summary(*(lifted(m, path) for path in args.events))
        print(describe("blue cup lifted", result["blue_cup_lifted"], la, lb))

    if args.coverage_dataset:
        if not args.spec:
            ap.error("--coverage-dataset needs --spec")
        for axis, mask in covered(m, dataset_starts(args.coverage_dataset), spec_grids(args.spec)).items():
            m[f"covered:{axis}"] = mask
            for side, sel in (("covered", mask), ("not covered", ~mask)):
                s = paired_summary(m.loc[sel, "ok_a"], m.loc[sel, "ok_b"])
                result["splits"][f"{axis}: {side}"] = s
                print(describe(f"{axis}: {side}", s, la, lb))

    m.to_csv(args.out / f"paired_{la}_{lb}.csv", index=False)
    (args.out / f"paired_{la}_{lb}.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out / f'paired_{la}_{lb}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
