#!/usr/bin/env python3
"""Plan a recording before making it: how many episodes does it need, and which seed fills the missing cells first?

The start positions of a recording follow from its seed (analysis/attempt_starts.py), so its coverage can be computed
without the simulator. For every candidate seed, this script adds the replayed starts, one attempt after the other, to
the episodes that already exist, and reports after how many attempts every cell of the given specs has its minimum.

It checks the two kinds of requirement that depend on the cup positions (object position and relative position).
Lighting and wording are drawn independently and are checked after the recording. It assumes that every attempt is
saved, so leave a margin for the attempts the controller fails. Ranking seeds needs an NVIDIA GPU, as attempt_starts.py does.

--chance needs no GPU. It simulates many recordings with random starts and gives the share of them that fill every
cell, i.e. the probability that a recording of this size meets the requirements when its seed is not chosen.

Usage:
  python cp_tools/plan_recording.py --specs my_specs/cup_stacking/{object_pose,relative_position}.ttl \
      --existing datasets/<user>/cupstack_it2 --seeds 5-60 --attempts 200 [--offset 0.16]
  python cp_tools/plan_recording.py --specs my_specs/cup_stacking/object_pose.ttl --chance 135,200 [--offset 0.10]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from attempt_starts import COLUMNS, env_constants, replay_starts  # noqa: E402
from paired_compare import dataset_starts  # noqa: E402

CUPS = {"blue_cup": slice(0, 2), "pink_cup": slice(2, 4)}  # columns of a start: blue x, y, pink x, y


@dataclass
class Grid:
    """One requirement: a grid over the position of a cup, or over the offset between the two cups."""

    name: str
    object: str
    reference: str | None
    x: tuple[float, float]
    y: tuple[float, float]
    bins: tuple[int, int]
    minimum: int
    separation: float = 0.0

    def cells(self, starts: np.ndarray) -> np.ndarray:
        """Cell index (j * columns + i) of every start, -1 outside the grid. Same edge rule as the verifier."""
        v = starts[:, CUPS[self.object]]
        if self.reference:
            v = v - starts[:, CUPS[self.reference]]
        index = []
        for k, (lo, hi) in enumerate((self.x, self.y)):
            edges = np.linspace(lo, hi, self.bins[k] + 1)
            i = np.searchsorted(edges, v[:, k], side="right") - 1
            i[v[:, k] == hi] = self.bins[k] - 1
            i[(v[:, k] < lo) | (v[:, k] > hi)] = -1
            index.append(i)
        return np.where((index[0] < 0) | (index[1] < 0), -1, index[1] * self.bins[0] + index[0])

    def required(self) -> np.ndarray:
        """Cells that must reach the minimum: all, except those whose centre is closer to the reference than allowed."""
        cx, cy = (lo + (np.arange(n) + 0.5) * (hi - lo) / n for (lo, hi), n in zip((self.x, self.y), self.bins))
        far = np.hypot(cx[None], cy[:, None]) >= self.separation - 1e-9
        return np.flatnonzero(far.ravel()) if self.reference else np.arange(self.bins[0] * self.bins[1])


def read_grids(specs: list[Path]) -> list[Grid]:
    from rdflib import RDF, Graph, Namespace

    cp = Namespace("http://taica.course/cp/ontology#")
    grids = []
    for path in specs:
        g = Graph().parse(path, format="turtle")

        def numbers(node, *names, g=g):
            return tuple(float(g.value(node, cp[n])) for n in names)

        for req in g.subjects(RDF.type, cp.ObjectPositionRequirement):
            area = g.value(req, cp.hasAreaConfiguration)
            cup, grid = str(g.value(g.value(req, cp.hasTaskObject), cp.name)), g.value(area, cp.hasCoverageGrid)
            grids.append(Grid(cup, cup, None, numbers(area, "areaXMin", "areaXMax"), numbers(area, "areaYMin", "areaYMax"),
                              tuple(map(int, numbers(grid, "numCellW", "numCellH"))), int(g.value(req, cp.minEpisodesPerCell))))
        for req in g.subjects(RDF.type, cp.RelativePositionRequirement):
            cup, reference = str(g.value(req, cp.objectName)), str(g.value(req, cp.referenceObjectName))
            separation = g.value(req, cp.minSeparation)
            grids.append(Grid(f"{cup} from {reference}", cup, reference, numbers(req, "offsetXMin", "offsetXMax"),
                              numbers(req, "offsetYMin", "offsetYMax"), tuple(map(int, numbers(req, "numBinsOffsetX", "numBinsOffsetY"))),
                              int(g.value(req, cp.minEpisodesPerCell)), float(separation) if separation is not None else 0.0))
    if not grids:
        raise ValueError("the specs contain no requirement on cup positions")
    return sorted(grids, key=lambda g: g.name)


def counts(grid: Grid, starts: np.ndarray) -> np.ndarray:
    cells = grid.cells(starts)
    return np.bincount(cells[cells >= 0], minlength=grid.bins[0] * grid.bins[1])


def missing(grid: Grid, starts: np.ndarray) -> int:
    """Required cells below the minimum."""
    return int((counts(grid, starts)[grid.required()] < grid.minimum).sum())


def attempts_needed(grids: list[Grid], existing: np.ndarray, starts: np.ndarray) -> float:
    """How many of ``starts``, in order, complete every requirement together with ``existing``; inf if all are too few."""
    needed = 0
    for grid in grids:
        have, cells = counts(grid, existing), grid.cells(starts)
        for k in grid.required():
            lack = grid.minimum - have[k]
            if lack > 0:
                hits = np.flatnonzero(cells == k)
                if len(hits) < lack:
                    return math.inf
                needed = max(needed, int(hits[lack - 1]) + 1)
    return needed


def random_starts(rng: np.random.Generator, n: int, cfg: dict) -> np.ndarray:
    """(n, 4) starts with the distribution of replay_starts, but not those of a certain recording: cups that are too
    close are drawn again until they are not (the task gives up after 5 times, which happens once in a million starts)."""
    nominal = np.array([*cfg["BLUE_CUP_NOMINAL_POS"][:2], *cfg["PINK_CUP_NOMINAL_POS"][:2]])
    starts = np.empty((0, 4))
    while len(starts) < n:
        drawn = nominal + rng.uniform(*cfg["CUP_XY_OFFSET_RANGE"], (n, 4))
        apart = np.hypot(*(drawn[:, :2] - drawn[:, 2:]).T) >= cfg["CUP_MIN_DISTANCE"]
        starts = np.concatenate([starts, drawn[apart]])
    return starts[:n]


def chance_to_fill(grids: list[Grid], existing: np.ndarray, n: int, cfg: dict, repeats: int = 10_000) -> float:
    """Probability that n random episodes complete every requirement together with ``existing``."""
    starts = random_starts(np.random.default_rng(0), n * repeats, cfg)
    recording = np.repeat(np.arange(repeats), n)
    complete = np.ones(repeats, bool)
    for grid in grids:
        size, cells = grid.bins[0] * grid.bins[1], grid.cells(starts)
        inside = cells >= 0
        new = np.bincount(recording[inside] * size + cells[inside], minlength=repeats * size).reshape(repeats, size)
        complete &= ((new + counts(grid, existing))[:, grid.required()] >= grid.minimum).all(axis=1)
    return float(complete.mean())


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds += range(int(lo), int(hi or lo) + 1)
    return seeds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="+", type=Path, required=True)
    ap.add_argument("--existing", nargs="*", type=Path, default=[], help="datasets the recording will be merged with")
    ap.add_argument("--seeds", help="candidates to rank, e.g. 5-60 or 5,9,12")
    ap.add_argument("--attempts", type=int, default=200, help="most attempts to consider per seed")
    ap.add_argument("--chance", help="numbers of random episodes, e.g. 135,200: how likely does each fill every cell?")
    ap.add_argument("--offset", type=float, help="cup offset of the recording task in m (default: that of v1 and v2)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if not (args.seeds or args.chance):
        ap.error("give --seeds, --chance or both")
    cfg = env_constants()
    if args.offset:
        cfg["CUP_XY_OFFSET_RANGE"] = (-args.offset, args.offset)
    grids = read_grids(args.specs)
    existing = np.concatenate([np.empty((0, 4)), *(dataset_starts(d)[COLUMNS].to_numpy(float) for d in args.existing)])
    print(f"{len(existing)} existing episodes; cup offsets +-{100 * cfg['CUP_XY_OFFSET_RANGE'][1]:.0f} cm")
    sample = random_starts(np.random.default_rng(0), 200_000, cfg)
    for grid in grids:
        print(f"  {grid.name}: {missing(grid, existing)} of {len(grid.required())} cells below {grid.minimum} episodes; "
              f"{(grid.cells(sample) >= 0).mean():.0%} of the random starts lie in its range")
    for n in map(int, args.chance.split(",") if args.chance else []):
        print(f"  {n} random episodes fill every cell with a probability of {chance_to_fill(grids, existing, n, cfg):.0%}")
    if not args.seeds:
        return 0
    rows = []
    for seed in parse_seeds(args.seeds):
        starts = replay_starts(seed, args.attempts, cfg)
        rows.append({"seed": seed, "attempts_needed": attempts_needed(grids, existing, starts),
                     "cells_missing_after_all": sum(missing(g, np.concatenate([existing, starts])) for g in grids)})
    rows.sort(key=lambda r: (r["attempts_needed"], r["cells_missing_after_all"], r["seed"]))
    done = [r for r in rows if math.isfinite(r["attempts_needed"])]
    print(f"{len(done)} of {len(rows)} seeds meet every requirement within {args.attempts} attempts")
    for r in rows[:5]:
        n = r["attempts_needed"]
        print(f"  seed {r['seed']}: " + (f"{n:.0f} attempts" if math.isfinite(n) else f"{r['cells_missing_after_all']} cells still short"))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps([{**r, "attempts_needed": r["attempts_needed"] if math.isfinite(r["attempts_needed"]) else None}
                                         for r in rows], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
