#!/usr/bin/env python3
"""Tests of coverage_overview.py on small stores made from synthetic datasets (no simulator, no video)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "cp_tools/analysis"), str(REPO / "tests")]

from data_verification import ingest_dataset, verify_store  # noqa: E402
from test_object_position_coverage import write_dataset  # noqa: E402

from coverage_overview import _ink, grids, main, plot  # noqa: E402
from data_verification.figures import BELOW, _count_color  # noqa: E402

SPEC = REPO / "my_specs/cup_stacking"
BLUE, PINK = (8.90, 6.48), (9.10, 6.48)


def store(folder: Path, name: str, starts: list[tuple[tuple[float, float], tuple[float, float]]], specs=("object_pose", "relative_position")) -> Path:
    dataset = write_dataset(folder / name, {i: {"blue_cup": [blue], "pink_cup": [pink]} for i, (blue, pink) in enumerate(starts)})
    s, _ = ingest_dataset(dataset, folder / "stores", name=name)
    verify_store(s, [SPEC / f"{spec}.ttl" for spec in specs])
    return Path(s.root)


class Overview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = Path(cls.tmp.name)
        # four starts in one blue-cup cell; the pink cup stands in two different cells
        cls.four = store(folder, "four", [(BLUE, PINK)] * 3 + [(BLUE, (9.16, 6.40))])
        cls.one = store(folder, "one", [(BLUE, PINK)])
        cls.other = store(folder, "other", [(BLUE, PINK)], specs=("object_pose",))
        cls.out = folder / "out.png"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_and_order(self):
        before = {f: f.read_bytes() for f in self.four.rglob("*") if f.is_file()}
        episodes, found = grids(self.four)
        self.assertEqual(episodes, 4)
        self.assertEqual([g.title for g in found], ["Blue cup position", "Pink cup position", "Relative position"])
        blue, pink, relative = found
        self.assertEqual([sum(map(sum, g.counts)) for g in found], [4, 4, 4])
        self.assertEqual(blue.counts[2][2], 4)  # x 8.90-8.95, y 6.48-6.53
        self.assertEqual((pink.counts[2][2], pink.counts[0][3]), (3, 1))
        self.assertEqual((blue.met, pink.met, relative.met), ((1, 16), (1, 16), (0, 14)))
        self.assertEqual(before, {f: f.read_bytes() for f in self.four.rglob("*") if f.is_file()}, "the store was changed")

    def test_figure_is_written(self):
        self.assertEqual(main(["--store", "A", str(self.four), "--store", "B", str(self.one), "--out", str(self.out)]), 0)
        self.assertGreater(self.out.stat().st_size, 10_000)

    def test_different_requirements_are_refused(self):
        with self.assertRaises(SystemExit):
            plot([("A", *grids(self.four)), ("B", *grids(self.other))], self.out)

    def test_ink_is_readable(self):
        self.assertEqual(_ink(BELOW), "black")
        self.assertEqual(_ink(_count_color(3, 3, 20)), "black")
        self.assertEqual(_ink("#005020"), "white")


if __name__ == "__main__":
    unittest.main()
