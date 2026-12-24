"""Cube Sorting without the simulator: what an episode draws, and the audit of a recording."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout = _load("cube_sorting_layout", "packages/simulator/src/simulator/tasks/cube_sorting/layout.py")
audit = _load("audit_cube_sorting", "cp_tools/audit_cube_sorting.py")


def draw(n, combinations=layout.ALL_COMBINATIONS, seed=42):
    return [layout.draw_layout(seed, i, combinations, (0.08, 0.04), 0.01) for i in range(n)]


@pytest.mark.parametrize(("combinations", "each"), [(layout.D1_COMBINATIONS, 60), (layout.D2_COMBINATIONS, 30), (layout.ALL_COMBINATIONS, 20)])
def test_180_episodes_are_exactly_balanced(combinations, each):
    counts = Counter((e.color, e.target_slot) for e in draw(180, combinations))
    assert counts == {combination: each for combination in combinations}


def test_d2_gives_every_color_two_slots_and_every_slot_two_colors():
    assert Counter(c for c, _ in layout.D2_COMBINATIONS) == Counter(s for _, s in layout.D2_COMBINATIONS) == {0: 2, 1: 2, 2: 2}
    assert set(layout.D1_COMBINATIONS) < set(layout.D2_COMBINATIONS)
    assert set(layout.D2_MISSING) == set(layout.ALL_COMBINATIONS) - set(layout.D2_COMBINATIONS) and len(layout.D2_MISSING) == 3


def test_layouts_are_valid_reproducible_and_depend_on_the_seed():
    episodes = draw(180)
    assert episodes == draw(180) and episodes != draw(180, seed=43)
    assert episodes[100] == layout.draw_layout(42, 100, layout.ALL_COMBINATIONS, (0.08, 0.04), 0.01)  # no other episode needed
    for e in episodes:
        assert sorted(e.slots) == [0, 1, 2]
        assert abs(e.cube_offset[0]) <= 0.08 and abs(e.cube_offset[1]) <= 0.04
    assert len({(e.color, e.slots) for e in episodes}) == 18  # both orders of the other two platforms occur


def recording(color=0, slots=(2, 0, 1), end=(0.0, 0.0, 0.0275), still=0):
    n = 60
    rgb = [0.03, 0.03, 0.03]
    rgb[color] = 0.8
    where = {f"object_position.{c}_platform": np.array([8.83 + 0.17 * s, 6.6, 0.88]) for c, s in zip(audit.COLORS, slots)}
    cube = np.array([9.0, 6.4, 0.8975])
    goal = where[f"object_position.{audit.COLORS[color]}_platform"] + np.array(end)
    steps = np.maximum(np.arange(n) - still, 0)
    return pd.DataFrame([{**where, "object_color.cube": np.array(rgb), "object_position.cube": goal if i == n - 1 else cube,
                          "observation.state": np.full(9, 0.01 * steps[i])} for i in range(n)])


def test_audit_reads_the_combination_and_accepts_a_solved_episode():
    assert audit.audit_episode(recording(), 45) == ((0, 2), 0, [])
    assert audit.audit_episode(recording(color=1), 45)[0] == (1, 0)


def test_audit_rejects_unsolved_and_standing_episodes():
    assert "from its platform" in audit.audit_episode(recording(end=(0.17, 0, 0.0275)), 45)[2][0]
    assert "stands still" in audit.audit_episode(recording(still=50), 45)[2][0]


def test_audit_counts_standstills_with_the_unsaved_attempts():
    def accepted(total, wrong=0, standing=0):
        return audit.accepted(total, wrong, standing, episodes=180, missing=6)

    assert accepted(180) and accepted(174) and accepted(180, standing=6) and accepted(177, standing=3)
    assert not accepted(173) and not accepted(180, standing=7) and not accepted(177, standing=4)
    assert not accepted(180, wrong=1) and not accepted(181)
