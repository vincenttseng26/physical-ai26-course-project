"""Audit of recorded Cup Stacking episodes (cp_tools/audit_cup_stacking.py) on synthetic recordings (no simulator)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "cp_tools" / "audit_cup_stacking.py"
_SPEC = importlib.util.spec_from_file_location("audit_cup_stacking", _PATH)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)

PINK = np.array([9.1, 6.5, 0.97])
STACKED = 0.092


def episode(hold: int, *, drift: float = 0.0, final_dx: float = 0.0, rest: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Blue cup positions and gripper command: gripped on the table, carried, held for `hold` frames, stacked, released."""
    start, above, stacked = PINK - [0.2, 0.0, 0.0], PINK + [0.0, 0.0, 0.17], PINK + [final_dx, 0.0, STACKED]
    line = lambda a, b, n: np.linspace(a, b, n + 1)[1:]  # noqa: E731
    held = above + np.arange(1, hold + 1)[:, None] * [0.0, drift, 0.0]
    last = held[-1] if hold else above
    blue = np.concatenate([np.repeat(start[None], 60, 0), line(start, above, 80), held, line(last, stacked, 30), np.repeat(stacked[None], rest, 0)])
    closed = np.zeros(len(blue), bool)
    closed[10 : len(blue) - rest] = True  # the gripper holds the cup on the table for 50 frames before it lifts it
    return blue, closed


def write(root: Path, episodes: list[tuple[np.ndarray, np.ndarray]]) -> Path:
    frames = []
    for i, (blue, closed) in enumerate(episodes):
        action = np.zeros((len(blue), 8))
        action[:, 7] = np.where(closed, -1.0, 1.0)
        frames.append(pd.DataFrame({
            "episode_index": i, "frame_index": range(len(blue)), "action": list(action),
            "object_position.blue_cup": list(blue), "object_position.pink_cup": list(np.repeat(PINK[None], len(blue), 0)),
        }))
    path = root / "data" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    pd.concat(frames).to_parquet(path)
    return root


def run(root: Path, *flags: str) -> dict:
    out = root / "audit.json"
    audit.main([str(root), "--json", str(out), *flags])
    return json.loads(out.read_text())


@pytest.mark.parametrize("hold", [0, 1, 40])
def test_longest_stop_ignores_the_cup_on_the_table_and_after_the_release(hold):
    assert audit.longest_stop(*episode(hold)) == hold  # the cup also rests for 60 frames before and 200 frames after


def test_two_stops_are_not_added_up():
    (blue, closed), middle = episode(40), 60 + 80 + 20
    blue[middle:, 1] += 0.01  # the cup jumps once in the middle of the stop
    assert audit.longest_stop(blue, closed) == 20


@pytest.mark.parametrize(("drift", "counted"), [(0.0002, 40), (0.0004, 0)])
def test_a_stop_is_a_cup_slower_than_the_limit(drift, counted):
    assert audit.longest_stop(*episode(40, drift=drift)) == counted


def test_a_cup_that_falls_over_later_does_not_count_as_lifted_before():
    blue, closed = episode(5)
    blue[-50:, 2] = blue[0, 2] - 0.07  # the root of a cup is its rim, which is lower when the cup lies on its side
    assert audit.longest_stop(blue, closed) == 5


def test_positions_that_are_not_numbers_are_reported(tmp_path):
    blue, closed = episode(5)
    blue[100, 2] = np.nan
    with pytest.raises(SystemExit, match="episode 1 has cup positions"):
        run(write(tmp_path, [episode(5), (blue, closed)]))


def test_max_stop_rejects_longer_stops_only(tmp_path):
    result = run(write(tmp_path, [episode(5), episode(30), episode(31)]), "--max-stop", "30")
    assert [e["longest_stop"] for e in result["episodes"]] == [5, 30, 31]
    assert (result["failing"], result["stopped"], result["n_pass"]) == ([2], [2], 3)


def test_without_max_stop_only_the_graded_term_counts(tmp_path):
    result = run(write(tmp_path, [episode(150), episode(5, final_dx=0.03)]))
    assert (result["failing"], result["stopped"], result["max_stop"]) == ([1], [], None)


def test_both_rules_together(tmp_path):
    episodes = [episode(5), episode(150), episode(5, final_dx=0.03), episode(150, final_dx=0.03)]
    assert run(write(tmp_path, episodes), "--max-stop", "30")["failing"] == [1, 2, 3]
