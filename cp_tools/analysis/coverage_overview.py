#!/usr/bin/env python3
"""Coverage of several datasets in one figure: one row per dataset, one column per grid requirement, the number of
episodes in every cell.

The counts come from the stores that `scripts/store.py verify` wrote (dataset.ttl and the specs of the last verify), and
nothing in the stores is changed. The colours are those of its heatmaps: pink = fewer episodes than the requirement asks
for, green = enough, grey = too few, but the cell is optional.

Usage (in .venv):
  python coverage_overview.py --out outputs/analysis/coverage.png \\
      --store "Iteration 1" stores/cupstack_it1 --store "Iteration 3" stores/cupstack_it3
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from data_verification import open_store  # noqa: E402
from data_verification.axes.image_augmentation.coverage import LightingCheck  # noqa: E402
from data_verification.axes.object_pose.coverage import ObjectPositionCheck  # noqa: E402
from data_verification.axes.relative_position.coverage import RelativePositionCheck  # noqa: E402
from data_verification.figures import UNSAMPLED, _count_color  # noqa: E402
from data_verification.verify import check_spec  # noqa: E402


@dataclass
class Grid:
    """Episodes per cell of one requirement; counts[j][i] belongs to column i (first axis) and row j (second axis)."""

    title: str
    labels: tuple[str, str]
    extent: tuple[float, float, float, float]
    minimum: int
    counts: list[list[int]]
    required: list[list[bool]]

    @property
    def met(self) -> tuple[int, int]:
        cells = [(n, need) for row, needs in zip(self.counts, self.required) for n, need in zip(row, needs)]
        return sum(need and n >= self.minimum for n, need in cells), sum(need for _, need in cells)


def _all_required(counts: list[list[int]]) -> list[list[bool]]:
    return [[True] * len(row) for row in counts]


def grids(store_root: Path) -> tuple[int, list[Grid]]:
    """Number of episodes of a store and the grids of all its specs (requirements without a grid are left out)."""
    store = open_store(store_root)
    episodes, found = 0, []
    for name in store.spec_names():
        report, _ = check_spec(store, name)
        if report.errors:
            raise SystemExit(f"{store_root}, spec {name}: " + "; ".join(report.errors))
        episodes = report.num_episodes
        for axis in report.axes:
            if isinstance(axis, ObjectPositionCheck):
                found += [Grid(f"{t.object_name.replace('_', ' ').capitalize()} position", ("x (m)", "y (m)"), (*t.x_range, *t.y_range),
                               t.min_episodes_per_cell, t.counts, _all_required(t.counts)) for t in axis.coverage]
            elif isinstance(axis, LightingCheck):
                found += [Grid("Lighting", ("intensity", "temperature (K)"), tuple(map(float, (t.req.i0, t.req.i1, t.req.t0, t.req.t1))),
                               t.req.min_episodes, t.counts, _all_required(t.counts)) for t in axis.coverage]
            elif isinstance(axis, RelativePositionCheck):
                found += [Grid("Relative position", ("Δx (m)", "Δy (m)"),
                               tuple(map(float, (t.req.x0, t.req.x1, t.req.y0, t.req.y1))), t.req.min_episodes, t.counts, t.required)
                          for t in axis.coverage]
    order = {"Lighting": 1, "Relative position": 2}  # after the positions of the single objects
    return episodes, sorted(found, key=lambda g: order.get(g.title, 0))


def _ink(color) -> str:
    """Black or white, whichever is easier to read on the colour (WCAG contrast)."""
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color[:3] if not isinstance(color, str) else color))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


def draw(ax, grid: Grid, top: int) -> None:
    x0, x1, y0, y1 = grid.extent
    nj, ni = len(grid.counts), len(grid.counts[0])
    dx, dy = (x1 - x0) / ni, (y1 - y0) / nj
    for j, (row, needs) in enumerate(zip(grid.counts, grid.required)):
        for i, (n, need) in enumerate(zip(row, needs)):
            color = UNSAMPLED if n < grid.minimum and not need else _count_color(n, grid.minimum, top)
            ax.add_patch(Rectangle((x0 + i * dx, y0 + j * dy), dx, dy, facecolor=color, edgecolor="white", linewidth=1))
            ax.text(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy, str(n), ha="center", va="center", fontsize=6.5, color=_ink(color))
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=(x0, (x0 + x1) / 2, x1), yticks=(y0, (y0 + y1) / 2, y1))
    digits = 0 if x1 > 100 else 2
    ax.set_xticklabels([f"{v:.{digits}f}" for v in (x0, (x0 + x1) / 2, x1)])
    ax.set_yticklabels([f"{v:.{digits}f}" for v in (y0, (y0 + y1) / 2, y1)])
    ax.tick_params(labelsize=6, length=0, pad=2)
    # the outer labels stay inside the panel, so that those of the two axes do not touch at the corner
    for labels, setter, sides in ((ax.get_xticklabels(), "set_ha", ("left", "center", "right")), (ax.get_yticklabels(), "set_va", ("bottom", "center", "top"))):
        for text, side in zip(labels, sides):
            getattr(text, setter)(side)
    ax.spines[:].set_visible(False)


def plot(rows: list[tuple[str, int, list[Grid]]], path: Path) -> None:
    columns = [g.title for g in rows[0][2]]
    for label, _, found in rows:
        if [(g.title, g.extent, g.minimum) for g in found] != [(g.title, g.extent, g.minimum) for g in rows[0][2]]:
            raise SystemExit(f"{label} was verified against other requirements than {rows[0][0]}; verify both with the same specs first")
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(1.72 * len(columns), 1.12 * len(rows) + 0.35), squeeze=False, layout="constrained")
    for r, (label, episodes, found) in enumerate(rows):
        for c, grid in enumerate(found):
            ax = axes[r, c]
            # one scale per column, so that the same green means the same number in every row
            draw(ax, grid, max(max(map(max, other[c].counts)) for _, _, other in rows))
            met, needed = grid.met
            ax.set_title((f"{grid.title}\n" if r == 0 else "") + f"{met} of {needed} cells with ≥ {grid.minimum}", fontsize=7, pad=3)
            if r == len(rows) - 1:
                ax.set_xlabel(grid.labels[0], fontsize=6.5, labelpad=1)
            else:
                ax.set_xticklabels([])
            ax.set_ylabel((f"{label}\n({episodes} episodes)\n" if c == 0 else "") + grid.labels[1], fontsize=6.5, labelpad=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", nargs=2, action="append", required=True, metavar=("LABEL", "FOLDER"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    with ProcessPoolExecutor(max_workers=min(4, len(args.store))) as pool:  # reading one store takes about 10 s
        rows = [(label, *found) for (label, _), found in zip(args.store, pool.map(grids, [Path(folder) for _, folder in args.store]))]
    for label, episodes, found in rows:
        print(f"{label}: {episodes} episodes; " + "; ".join(
            f"{g.title} {g.met[0]}/{g.met[1]} (fewest {min(n for row, needs in zip(g.counts, g.required) for n, need in zip(row, needs) if need)})"
            for g in found))
    plot(rows, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
