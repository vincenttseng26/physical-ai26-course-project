#!/usr/bin/env python3
"""Tests of one_axis.py with synthetic logs.

  .venv/bin/python -I cp_tools/analysis/tests/test_one_axis.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import one_axis  # noqa: E402

INSIDE, OUTSIDE = ([8.95, 6.52], [9.10, 6.46]), ([8.82, 6.40], [9.18, 6.55])  # blue, pink
LIT, OTHER = [5000.0, 5500.0], [7000.0, 3200.0]


def episode(number, cups, light, ok):
    return {"type": "episode", "episode": number, "status": "succeeded" if ok else "failed",
            "instruction": "pick up the blue cup and place it on the pink cup.",
            "factors": {"object_position": {c: [*xy, 1.0] for c, xy in zip(("blue_cup", "pink_cup"), cups)},
                        "lighting": {"rect_light": light}}}


def logs():
    head = {"type": "header", "seed": 42, "checkpoint": "p", "episode_length_s": 20, "num_envs": 1}
    return {"neither": [head, *(episode(i, INSIDE, LIT, True) for i in range(3))],
            "lighting": [head, episode(0, INSIDE, OTHER, True), episode(1, INSIDE, OTHER, False),
                         episode(2, INSIDE, OTHER, True),  # must not count: the other test lacks it
                         episode(3, INSIDE, OTHER, False) | {"status": "aborted"}],  # must not count either
            "positions": [head, episode(0, OUTSIDE, LIT, False), episode(1, OUTSIDE, LIT, False)],
            "both": [head, *(episode(i, OUTSIDE, OTHER, i == 2) for i in range(4))]}


class TestOneAxis(unittest.TestCase):
    def run_tool(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--out", tmp]
            for name, lines in data.items():
                path = Path(tmp) / f"{name}.jsonl"
                path.write_text("\n".join(map(json.dumps, lines)))
                args += [f"--{name}", str(path)]
            self.assertEqual(one_axis.main(args), 0)
            report = json.loads((Path(tmp) / "one_axis.json").read_text())
            return {name: (r["successes"], r["n"]) for name, r in report.items()}

    def test_counts(self):
        self.assertEqual(self.run_tool(logs()), {"neither": (3, 3), "lighting": (1, 2), "positions": (0, 2),
                                                 "both": (1, 4), "both, shared episodes": (0, 2)})

    def test_wrong_logs_are_refused(self):
        def change(name, index, edit):
            data = {k: copy.deepcopy(v) for k, v in logs().items()}  # one by one: the four share their header
            edit(data[name][index])
            return data

        light = lambda value: lambda e: e["factors"]["lighting"].update(rect_light=value)  # noqa: E731
        cup = lambda value: lambda e: e["factors"]["object_position"].update(pink_cup=value)  # noqa: E731
        for message, data in {
            "checkpoint differs": change("positions", 0, lambda h: h.update(checkpoint="other")),
            "seed differs": change("lighting", 0, lambda h: h.update(seed=7)),
            "positions: color_temperature leaves": change("positions", 1, light([5000.0, 6100.0])),
            "lighting: pink_cup_x leaves": change("lighting", 2, cup([9.13, 6.46, 1.0])),
            "neither: intensity leaves": change("neither", 1, light([4400.0, 5500.0])),
            "lighting: intensity, color_temperature differ": change("lighting", 1, light([7001.0, 3200.0])),
            "positions: blue_cup_x, .*pink_cup_y differ": change("positions", 1, cup([9.18, 6.56, 1.0])),
            "lighting: has episodes": change("lighting", 2, lambda e: e.update(episode=9)),
            "positions: the wording differs": change("positions", 2, lambda e: e.update(instruction="blue object")),
            "no episode in common": {**logs(), "positions": [logs()["positions"][0], episode(3, OUTSIDE, LIT, False)]},
            "no counted episodes": {**logs(), "lighting": logs()["lighting"][:1]},
        }.items():
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                self.run_tool(data)

    def test_ranges_are_those_of_the_recording_task(self):
        """The task file repeats the ranges of the provided recording task; compare with its source."""
        source = (Path(__file__).resolve().parents[3] / "packages/simulator/src/simulator/tasks/cup_stacking"
                  / "cup_stacking_env_cfg.py").read_text()
        ranges = one_axis.recorded_ranges()
        self.assertEqual(len(ranges), 6)
        self.assertIn(f"intensity_range={ranges['intensity']}", source)
        self.assertIn(f"color_temperature_range={ranges['color_temperature']}", source)
        nominal, offsets = {}, {}
        for cup in ("blue_cup", "pink_cup"):
            block = source.split(f"{cup}: RigidObjectCfg", 1)[1].split("pos=(", 1)[1].split(")", 1)[0]
            nominal[cup] = [float(v) for v in block.split(",")]
            block = source.split(f'"{cup}": {{\n', 1)[1].split("}", 1)[0]
            text = {axis: block.split(f'"{axis}": (', 1)[1].split(")", 1)[0] for axis in "xy"}
            offsets[cup] = {axis: [float(v) for v in text[axis].split(",")] for axis in "xy"}
            for i, axis in enumerate("xy"):
                for limit, offset in zip(ranges[f"{cup}_{axis}"], offsets[cup][axis]):
                    self.assertAlmostEqual(limit, nominal[cup][i] + offset, places=6)


if __name__ == "__main__":
    unittest.main()
