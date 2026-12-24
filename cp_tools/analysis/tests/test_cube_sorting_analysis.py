#!/usr/bin/env python3
"""Tests of cube_sorting.py with synthetic traces, logs and stores.

  .venv/bin/python -I cp_tools/analysis/tests/test_cube_sorting_analysis.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cube_sorting as cs  # noqa: E402
from data_verification import ingest_dataset, open_store, verify_store  # noqa: E402

SPEC = Path(__file__).resolve().parents[3] / "my_specs" / "cube_sorting" / "goal_assignment.ttl"
RGB = {"red": (0.80, 0.03, 0.03), "green": (0.03, 0.45, 0.06), "blue": (0.03, 0.10, 0.80)}
X, Y, TABLE, START = (8.83, 9.00, 9.17), 6.60, 0.8975, (9.0, 6.42)
DIAGONAL = np.eye(3, dtype=bool)
T = 200


def slots_of(color, slot):
    """Slot of the red, green and blue platform when the platform of ``color`` stands in ``slot``."""
    free = [s for s in range(3) if s != slot]
    return [slot if c == color else free.pop(0) for c in range(3)]


def trace(color, slot, *path):
    """A trace of T steps from (first step, xy, height above the table, fingers open) entries; the hand follows the cube."""
    cube, fingers = np.zeros((T, 3)), np.full((T, 9), 0.04)
    for (start, xy, height, is_open), end in zip(path, [*(p[0] for p in path[1:]), T]):
        cube[start:end] = (*xy, TABLE + height)
        fingers[start:end, 7:9] = 0.04 if is_open else 0.02
    data = {"cube": cube, "hand": cube + [0.003, 0.004, 0.1], "joint_pos": fingers,
            "action": np.column_stack([np.zeros((T, 7)), np.where(fingers[:, 7] < 0.03, -1.0, 1.0)])}
    return data | {f"{c}_platform": np.tile([X[s], Y, 0.88], (T, 1)) for c, s in zip(cs.COLORS, slots_of(color, slot))}


def place(color, slot, target):
    """Carry the cube to the slot ``target``."""
    return trace(color, slot, (0, START, 0, True), (50, START, 0, False), (60, START, 0.12, False), (120, (X[target], Y), 0.01, False), (130, (X[target], Y), 0.01, True))


def record(episode, color, slot, status):
    slots = slots_of(color, slot)
    positions = {"cube": [*START, TABLE]} | {f"{c}_platform": [X[s], Y, 0.88] for c, s in zip(cs.COLORS, slots)}
    colors = {"cube": list(RGB[cs.COLORS[color]])} | {f"{c}_platform": list(RGB[c]) for c in cs.COLORS}
    return {"type": "episode", "episode": episode, "status": status, "factors": {"object_position": positions, "object_color": colors}}


def write_rollout(folder, episodes):
    """episodes: (color, slot, slot the cube is put in, or None for no grasp); success when it is the right slot."""
    folder.mkdir(parents=True)
    lines = [{"type": "header", "version": 1, "seed": 42}]
    for i, (color, slot, target) in enumerate(episodes):
        data = trace(color, slot, (0, START, 0, True)) if target is None else place(color, slot, target)
        np.savez(folder / f"ep_{i:03d}.npz", **data)
        lines.append(record(i, color, slot, "succeeded" if target == slot else "failed"))
    (folder / "rollout.jsonl").write_text("\n".join(map(json.dumps, lines)))
    return folder


def write_store(root, combinations, each=15):
    """The store of a dataset with ``each`` episodes per combination, verified with the spec of this project."""
    names = ("cube", *(f"{c}_platform" for c in cs.COLORS))
    vector = {"dtype": "float32", "shape": [3]}
    features = {f"{kind}.{n}": {**vector, "names": list(axes)} for kind, axes in (("object_position", "xyz"), ("object_color", "rgb")) for n in names}
    rows = []
    for episode, (color, slot) in enumerate(c for c in combinations for _ in range(each)):
        factors = record(0, color, slot, "succeeded")["factors"]
        for frame, cube in enumerate(([*START, TABLE], [X[slot], Y, TABLE + 0.01])):
            row = {"episode_index": episode, "frame_index": frame}
            row |= {f"object_position.{n}": cube if n == "cube" else factors["object_position"][n] for n in names}
            rows.append(row | {f"object_color.{n}": factors["object_color"][n] for n in names})
    data = root / "dataset"
    (data / "meta").mkdir(parents=True)
    (data / "data" / "chunk-000").mkdir(parents=True)
    (data / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "features": features}))
    pq.write_table(pa.Table.from_pylist(rows), data / "data" / "chunk-000" / "file-000.parquet")
    store, _ = ingest_dataset(data, root / "stores")
    verify_store(store, [SPEC])
    return store.root


class TestEnding(unittest.TestCase):
    def mode(self, data, color=0):
        result = cs.ending(data, color)
        return result["mode"], result["chosen_slot"]

    def test_released_above_a_platform(self):
        self.assertEqual(self.mode(place(0, 0, 2)), ("wrong platform", 2))
        self.assertEqual(self.mode(place(0, 1, 1)), ("own platform", 1))
        result = cs.ending(place(0, 0, 2), 0)
        self.assertEqual(result["release_step"], 130)
        self.assertAlmostEqual(result["grasp_error_cm"], 0.5)

    def test_not_grasped_held_and_dropped(self):
        beside = (8.915, 6.60)  # between two platforms
        self.assertEqual(self.mode(trace(0, 0, (0, START, 0, True), (50, START, 0, False), (60, START, 0, True))), ("not grasped", None))
        self.assertEqual(self.mode(trace(0, 0, (0, START, 0, True), (50, START, 0, False), (60, START, 0.12, False))), ("held", None))
        self.assertEqual(self.mode(trace(0, 0, (0, START, 0, True), (50, START, 0.12, False), (90, beside, 0, True))), ("dropped", None))
        lost = trace(0, 0, (0, START, 0, True), (50, START, 0.12, False), (90, beside, 0, False))  # slips out of the closed gripper
        self.assertEqual(self.mode(lost), ("dropped", None))

    def test_at_rest_on_a_platform_without_a_release_above_it(self):
        slipped = trace(0, 0, (0, START, 0, True), (50, START, 0.12, False), (90, (X[1] + 0.04, Y), 0.01, False))  # slips out of the closed gripper
        self.assertEqual(self.mode(slipped), ("wrong platform", 1))
        rolled = trace(0, 0, (0, START, 0, True), (50, START, 0.12, False), (90, (8.915, Y), 0.05, True), (100, (X[0], Y), 0.01, True))
        self.assertEqual(self.mode(rolled), ("own platform", 0))

    def test_the_first_release_above_a_platform_decides(self):
        again = trace(0, 0, (0, START, 0, True), (30, START, 0.05, False), (50, START, 0, True), (80, START, 0.12, False),
                      (120, (X[1], Y), 0.01, True), (150, (X[1], Y), 0.12, False), (180, (X[2], Y), 0.01, True))
        self.assertEqual(self.mode(again), ("wrong platform", 1))

    def test_never_closed(self):
        self.assertIsNone(cs.ending(trace(0, 0, (0, START, 0, True)), 0)["grasp_error_cm"])


class TestSummary(unittest.TestCase):
    def test_combination_of_a_run(self):
        for color in range(3):
            for slot in range(3):
                self.assertEqual(cs.combination(record(0, color, slot, "failed")["factors"]), (color, slot))

    def test_recorded_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            episodes = [(0, 0, 0), (1, 1, 1), (2, 2, None), (0, 1, 0), (0, 1, 2), (1, 0, 0)]
            runs, starts = cs.load_policy(write_rollout(Path(tmp) / "run", episodes))
        self.assertEqual(list(starts), list(range(6)))
        result = cs.describe(runs, DIAGONAL)
        self.assertEqual([(result[k]["successes"], result[k]["runs"]) for k in ("all", "recorded", "missing")], [(3, 6), (2, 3), (1, 3)])
        self.assertEqual(result["recorded"]["modes"]["not grasped"], 1)
        self.assertEqual(result["missing"]["modes"]["wrong platform"], 2)
        self.assertEqual(result["missing"]["wrong_platform_in_a_recorded_slot_of_the_color"], 1)  # red in the left slot
        self.assertEqual(result["recorded"]["right_platform"], {"right": 2, "reached": 2})
        self.assertEqual(result["missing"]["right_platform"], {"right": 1, "reached": 3})
        self.assertNotIn("missing, arrangement shown", result)
        wins, n = cs.success_table(runs)
        self.assertEqual((wins.sum(), n.sum(), n[0, 1], wins[1, 0]), (3, 6, 2, 1))

    def test_missing_combinations_by_arrangement(self):
        with tempfile.TemporaryDirectory() as tmp:  # red right stands in the arrangement (2, 0, 1), red middle and green left in (1, 0, 2)
            runs, _ = cs.load_policy(write_rollout(Path(tmp) / "run", [(0, 0, 0), (0, 2, 2), (0, 1, 0), (1, 0, 1)]))
        result = cs.describe(runs, DIAGONAL, Counter({(0, 1, 2): 60, (2, 0, 1): 3}))
        self.assertEqual([(result[f"missing, arrangement {k}"]["successes"], result[f"missing, arrangement {k}"]["runs"]) for k in ("shown", "never shown")], [(1, 1), (0, 2)])

    def test_an_aborted_run_does_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = write_rollout(Path(tmp) / "run", [(0, 0, 0), (1, 1, 1)])
            path = folder / "rollout.jsonl"
            path.write_text(path.read_text() + "\n" + json.dumps(record(2, 0, 0, "aborted")))
            self.assertEqual([len(x) for x in cs.load_policy(folder)], [2, 2])


class TestExpectations(unittest.TestCase):
    @staticmethod
    def policy(recorded, missing, wrong=1.0, everything=0.0):
        failures = round(100 * (1 - missing))
        modes = dict.fromkeys(cs.MODES, 0) | {"wrong platform": round(wrong * failures)}
        return {"all": {"rate": everything}, "recorded": {"rate": recorded, "runs": 100, "successes": round(100 * recorded)},
                "missing": {"rate": missing, "runs": 100, "successes": round(100 * missing), "modes": modes}}

    def met(self, **policies):
        return [row["met"] for row in cs.expectations(policies)]

    def test_every_policy_has_to_meet_them(self):
        good = self.policy(0.8, 0.1)
        self.assertEqual(self.met(D1=[good, good]), [True, True, True])
        self.assertEqual(self.met(D1=[good, self.policy(0.79, 0.11, 0.5)]), [False, False, False])
        self.assertEqual(self.met(D2=[self.policy(0.9, 0.6)]), [True])
        self.assertEqual(self.met(D2=[self.policy(0.9, 0.6), self.policy(0.9, 0.75)]), [False])
        self.assertEqual(self.met(D3=[self.policy(0, 0, everything=0.8)]), [True])
        self.assertEqual(self.met(D3=[self.policy(0, 0, everything=0.79)]), [False])

    def test_exactly_20_points(self):
        for recorded, missing in ((114 / 120, 45 / 60), (108 / 120, 42 / 60), (120 / 120, 48 / 60)):
            self.assertEqual(self.met(D2=[self.policy(recorded, missing)]), [True])
        self.assertEqual(self.met(D2=[self.policy(113 / 120, 45 / 60)]), [False])

    def test_without_looking(self):
        two = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], bool)
        self.assertEqual([round(cs.without_looking(r), 3) for r in (DIAGONAL, two, np.ones((3, 3), bool))], [1.0, 0.5, 0.333])

    def test_same_episodes(self):
        def runs(solved):
            return pd.DataFrame([{"color": c, "slot": s, "success": (c, s) in solved} for c in range(3) for s in range(3)])

        diagonal, everything = {(c, c) for c in range(3)}, {(c, s) for c in range(3) for s in range(3)}
        rows = cs.same_episodes({"D1": {f"a{i}": runs(diagonal) for i in range(3)}, "D3": {f"b{i}": runs(everything - {(0, 0)}) for i in range(3)}},
                                {"D1": DIAGONAL, "D3": np.ones((3, 3), bool)})
        self.assertEqual([(r["part"], r["combinations"], r["episodes"], r["better"]) for r in rows],
                         [("recorded in D1 and D3", 3, 3, "D1"), ("recorded in D3, missing in D1", 6, 6, "D3")])
        self.assertEqual(rows[0]["successes"], {"D1": [3, 3, 3], "D3": [2, 2, 2]})

    def test_rule(self):
        self.assertTrue(cs.better([60, 70, 80], [59, 10, 20]))
        self.assertFalse(cs.better([60, 70, 80], [60, 10, 20]))
        self.assertEqual(cs.chance(3, 3), 1 / 20)


class TestProtocol(unittest.TestCase):
    def test_complete(self):
        runs = pd.DataFrame([{"color": e % 9 // 3, "slot": e % 9 % 3, "success": True} for e in range(180)])
        policies = {d: {f"{d}_{i}": runs for i in range(3)} for d in ("D1", "D2", "D3")}
        self.assertEqual(cs.protocol_gaps(policies), [])
        policies["D2"] = {"D2_0": runs, "D2_1": runs.iloc[:-1]}
        self.assertEqual(cs.protocol_gaps(policies), ["D2 has 2 of 3 policies", "D2_1 has 179 of 180 finished episodes, 19 to 20 per combination"])

    def test_different_start(self):
        start = {0: {"object_position": {"cube": [9.0, 6.4, 0.9]}, "lighting": {"rect_light": [5000.0, 4000.0]}}}
        self.assertIsNone(cs.different_start(start, json.loads(json.dumps(start), object_hook=lambda d: {int(k) if k == "0" else k: v for k, v in d.items()})))
        self.assertIn("lighting of rect_light", cs.different_start(start, {0: start[0] | {"lighting": {"rect_light": [5020.0, 4000.0]}}}))
        self.assertIn("lighting of rect_light", cs.different_start(start, {0: {"object_position": start[0]["object_position"]}}))
        self.assertIn("episodes [1]", cs.different_start(start, start | {1: start[0]}))


class TestMain(unittest.TestCase):
    def run_tool(self, tmp, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cs.main([*args, "--out", str(tmp / "out")]), 0)
        return out.getvalue(), json.loads((tmp / "out" / "summary.json").read_text())

    def test_whole_tool(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            everything = [(c, s) for c in range(3) for s in range(3)]
            memory = [(c, s, c) for c, s in everything]  # always the slot the color had in the recording
            args = ["--store", "D1", str(write_store(tmp / "d1", [(c, c) for c in range(3)])), "--store", "D3", str(write_store(tmp / "d3", everything))]
            for i in range(3):
                args += ["--policy", "D1", str(write_rollout(tmp / f"d1_{i}", memory)), "--policy", "D3", str(write_rollout(tmp / f"d3_{i}", [(c, s, s) for c, s in everything]))]
            text, result = self.run_tool(tmp, *args)
            d1 = result["datasets"]["D1"]
            self.assertEqual((d1["minimum"], d1["episodes_per_combination"]), (15, [[15, 0, 0], [0, 15, 0], [0, 0, 15]]))
            self.assertEqual((d1["together"]["recorded"]["successes"], d1["together"]["missing"]["successes"]), (9, 0))
            self.assertEqual(d1["together"]["missing"]["wrong_platform_in_a_recorded_slot_of_the_color"], 18)
            self.assertEqual([r["met"] for r in result["expectations"]], [True] * 4)
            self.assertEqual([(r["better"], r["than"]) for r in result["rule"] if r["holds"]], [("D3", "D1")])
            self.assertIn("D3 is better than D1 ([9, 9, 9] vs [3, 3, 3]; by chance 1 in 20)", text)
            self.assertIn("together         all 9/27 = 33.3 % (33 to 33) | recorded 9/9 = 100.0 % (100 to 100) | missing 0/18", text)
            self.assertIn("18 of 18 in the one slot that the dataset has for this color (by chance 1 in 2)", text)
            self.assertIn("recorded 3/3, 3/3, 3/3 (without a look at the platforms 100 %); missing 0/6, 0/6, 0/6 (0 %; a random platform 33 %)", text)
            self.assertIn("recorded 9/9, 9/9, 9/9 (without a look at the platforms 33 %)", text)
            self.assertIn("6 combination(s) recorded in D3, missing in D1, 6 episodes: D1 [0, 0, 0] vs D3 [6, 6, 6] -> D3", text)
            self.assertIn("3 combination(s) recorded in D1 and D3, 3 episodes: D1 [3, 3, 3] vs D3 [3, 3, 3] -> neither", text)
            self.assertEqual(d1["episodes_per_arrangement"], {"0 1 2": 45, "0 2 1": 0, "1 0 2": 0, "1 2 0": 0, "2 0 1": 0, "2 1 0": 0})
            self.assertEqual(d1["policies"]["d1_0"]["successes_per_combination"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.assertIn("Protocol: NOT complete", text)
            self.assertEqual(result["protocol_gaps"][0], "D2 has 0 of 3 policies")
            self.assertEqual(result["protocol_gaps"][1], "d1_0 has 9 of 180 finished episodes, 1 to 1 per combination")
            for figure in ("combinations.png", "endings.png", "overview.png"):
                self.assertGreater((tmp / "out" / figure).stat().st_size, 5000)

    def test_refused(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            store = str(write_store(tmp / "s", [(0, 0)]))
            a, b = write_rollout(tmp / "a", [(0, 0, 0)]), write_rollout(tmp / "b", [(0, 1, 0)])
            with self.assertRaises(SystemExit) as error:
                self.run_tool(tmp, "--store", "D1", store, "--policy", "D1", str(a), "--policy", "D1", str(b))
            self.assertIn("a and b were not evaluated on the same episodes: episode 0: object_position of green_platform", str(error.exception))
            # the same combinations, but the cube of another dataset's policy starts 1 cm beside
            other = write_rollout(tmp / "c", [(0, 0, 0)])
            log = other / "rollout.jsonl"
            log.write_text(log.read_text().replace(json.dumps([*START, TABLE]), json.dumps([START[0] + 0.01, START[1], TABLE])))
            with self.assertRaises(SystemExit) as error:
                self.run_tool(tmp, "--store", "D1", store, "--store", "D3", store, "--policy", "D1", str(a), "--policy", "D3", str(other))
            self.assertIn("a and c were not evaluated on the same episodes: episode 0: object_position of cube", str(error.exception))
            # a store keeps only the specs of its last verify
            verify_store(open_store(store), [SPEC.with_name("relative_position.ttl")])
            with self.assertRaises(SystemExit) as error:
                self.run_tool(tmp, "--store", "D1", store, "--policy", "D1", str(a))
            self.assertIn("has no goal_assignment spec", str(error.exception))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_tool(tmp, "--store", "D1", store, "--policy", "D2", str(a))


if __name__ == "__main__":
    unittest.main()
