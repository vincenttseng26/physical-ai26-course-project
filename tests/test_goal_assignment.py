"""Goal Assignment axis (which goal in which region) through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_verification import StoreError, compare_store, format_check, format_comparison, ingest_dataset, load_spec, verify_store
from data_verification.dataset import OBJECT_COLOR_KEY_PREFIX, OBJECT_COLOR_NAMES, OBJECT_POSITION_KEY_PREFIX, OBJECT_POSITION_NAMES
from data_verification.figures import save_figures
from data_verification.graph import CP
from data_verification.rollout_log import OBJECT_COLOR_FACTOR, OBJECT_POSITION_FACTOR, ROLLOUT_LOG_VERSION, RolloutLogError, read_rollout_log

ROOT = Path(__file__).resolve().parents[1]
RED, BLUE, WHITE = (0.8, 0.0, 0.0), (0.0, 0.1, 0.8), (0.9, 0.9, 0.9)
CUBE_START = (0.5, 0.2)
SLOTS = {"left": (0.1, 0.6), "right": (0.9, 0.6)}

# Goals a (red) and b (blue), regions left and right: 4 combinations.
SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:GoalAssignmentAxis ; cp:hasRequirement spec:req .
spec:req a cp:GoalAssignmentRequirement ;
    cp:objectName "cube" ; cp:goalObjectName "a" , "b" ;
    cp:hasGoalRegion spec:left , spec:right ;
    cp:colorTolerance 0.05 ; cp:maxFinalDistance 0.04 ;
    cp:minEpisodesPerCombination 1 .
spec:left a cp:GoalRegion ; cp:name "left" ; cp:regionXMin 0.0 ; cp:regionXMax 0.2 ; cp:regionYMin 0.5 ; cp:regionYMax 0.7 .
spec:right a cp:GoalRegion ; cp:name "right" ; cp:regionXMin 0.8 ; cp:regionXMax 1.0 ; cp:regionYMin 0.5 ; cp:regionYMax 0.7 .
"""


def scene(color=RED, slot="left", end: str | tuple[float, float] = "goal", a: tuple[float, float] | None = None) -> dict:
    """The cube's color, the slot of goal a (or its position; b stands in the other slot) and where the cube ends: "goal", "wrong" or a position."""
    start = {"cube": CUBE_START, "a": a or SLOTS[slot], "b": SLOTS["right" if slot == "left" else "left"]}
    goal, wrong = ("a", "b") if color == RED else ("b", "a")
    last = {**start, "cube": start[goal] if end == "goal" else start[wrong] if end == "wrong" else end}
    return {"colors": {"cube": color, "a": RED, "b": BLUE}, "start": start, "end": last}


ALL = [scene(color, slot) for color in (RED, BLUE) for slot in ("left", "right")]


def write_dataset(root: Path, episodes: list[dict], colors: bool = True, names: tuple[str, ...] = ("cube", "a", "b")) -> Path:
    vector = {"dtype": "float32", "shape": [3]}
    features = {"observation.state": {"dtype": "float32", "shape": [9], "names": None}}
    features |= {f"{OBJECT_POSITION_KEY_PREFIX}{n}": {**vector, "names": OBJECT_POSITION_NAMES} for n in names}
    if colors:
        features |= {f"{OBJECT_COLOR_KEY_PREFIX}{n}": {**vector, "names": OBJECT_COLOR_NAMES} for n in names}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    rows = []
    for index, episode in enumerate(episodes):
        for frame, where in enumerate((episode["start"], {**episode["start"], "cube": (0.3, 0.4)}, episode["end"])):
            row = {"episode_index": index, "frame_index": frame}
            row |= {f"{OBJECT_POSITION_KEY_PREFIX}{n}": [*where[n], 0.9] for n in names}
            if colors:
                row |= {f"{OBJECT_COLOR_KEY_PREFIX}{n}": list(episode["colors"][n]) for n in names}
            rows.append(row)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def check(tmp_path: Path, episodes: list[dict], spec_text: str = SPEC):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", episodes), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(spec_text)
    result = verify_store(store, [spec])
    return store, result, result.checks[0]


def write_log(path: Path, runs: list[tuple[dict, str]], colors: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x_eval.py", "eval_sha256": "0" * 64, "seed": 1}]
    for index, (run, status) in enumerate(runs):
        factors = {OBJECT_POSITION_FACTOR: {n: [*xy, 0.9] for n, xy in run["start"].items()}}
        if colors:
            factors[OBJECT_COLOR_FACTOR] = {n: list(rgb) for n, rgb in run["colors"].items()}
        lines.append({"type": "episode", "episode": index, "status": status, "factors": factors})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def compare(tmp_path: Path, episodes: list[dict], runs: list[tuple[dict, str]], spec_text: str = SPEC, colors: bool = True):
    store, _, _ = check(tmp_path, episodes, spec_text)
    result = compare_store(store, [tmp_path / "spec.ttl"], [write_log(tmp_path / "rollout" / "run.jsonl", runs, colors)])
    return store, result, result.comparisons[0]


# ---- Dataset check --------------------------------------------------------------------


def test_every_combination_recorded_passes(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, ALL)
    assert report.passed, format_check(report)
    (table,) = report.axes[0].coverage
    assert table.episodes == {("a", "left"): [0], ("a", "right"): [1], ("b", "right"): [2], ("b", "left"): [3]}
    assert "4/4 episodes end with 'cube' at its goal (within 0.04 m)" in format_check(report)


def test_every_color_and_every_slot_but_not_every_combination(tmp_path: Path) -> None:
    """Both colors occur, and both goals stand in both slots. Only the combinations show the gap."""
    _, _, report = check(tmp_path, [scene(RED, "left"), scene(BLUE, "right"), scene(RED, "left")])  # the goal is always on the left
    assert not report.passed
    assert sorted(v.message for v in report.violations) == [
        "'cube' with goal 'a' in region 'right': 0 episode(s); needs at least 1",
        "'cube' with goal 'b' in region 'right': 0 episode(s); needs at least 1",
    ]
    assert report.axes[0].coverage[0].combinations_covered == 2


def test_combinations_are_stored_with_their_episodes(tmp_path: Path) -> None:
    store, _, _ = check(tmp_path, [*ALL, scene(RED, "left")])
    stored = store.graph()
    counts = {}
    for node in stored.subjects(None, CP.GoalCombination):
        region = str(stored.value(stored.value(node, CP.inGoalRegion), CP.name))
        episodes = sorted(int(stored.value(e, CP["index"])) for e in stored.objects(node, CP.combinationEpisode))
        counts[str(stored.value(node, CP.goalObjectName)), region] = episodes
        assert int(stored.value(node, CP.episodeCount)) == len(episodes)
    assert counts == {("a", "left"): [0, 4], ("a", "right"): [1], ("b", "right"): [2], ("b", "left"): [3]}


@pytest.mark.parametrize("end", ["wrong", (0.5, 0.6), (0.141, 0.6)])
def test_an_episode_that_ends_elsewhere_is_a_violation_and_does_not_count(tmp_path: Path, end) -> None:
    _, _, report = check(tmp_path, [*ALL, scene(RED, "left", end=end)])
    (violation,) = report.violations
    assert "1 episode(s) do not end with it at its goal (within 0.04 m)" in violation.message and violation.focus_nodes[0].endswith("/episode/4")
    assert report.axes[0].coverage[0].count(("a", "left")) == 1
    assert "4/5 episodes end with 'cube' at its goal" in format_check(report)


def test_the_end_is_checked_only_with_a_distance(tmp_path: Path) -> None:
    text = SPEC.replace("cp:maxFinalDistance 0.04 ;", "")
    _, _, report = check(tmp_path, [*ALL, scene(RED, "left", end="wrong"), scene(RED, "left", end=(0.13, 0.62))], text)
    assert report.passed, format_check(report)
    assert "at its goal" not in format_check(report) and "the end of the episodes is not checked" in format_check(report)


def test_a_store_without_final_positions_is_an_error_and_not_a_violation(tmp_path: Path) -> None:
    """A store made before this axis existed: no episode may be called wrong because its end is unknown."""
    store, _, _ = check(tmp_path, ALL)
    lines = store.dataset_file.read_text()
    graph = store.load(store.dataset_file)
    for node in list(graph.subjects(None, CP.FinalPosition)):
        graph.remove((None, None, node))
        graph.remove((node, None, None))
    assert "FinalPosition" in lines and len(graph)
    graph.serialize(store.dataset_file, format="turtle")
    (report,) = verify_store(store, [tmp_path / "spec.ttl"]).checks
    assert not report.violations and report.errors[0].startswith("The store has no final position of 'a'") and len(report.errors) == 3
    (report,) = compare_store(store, [tmp_path / "spec.ttl"], [write_log(tmp_path / "rollout" / "run.jsonl", [(scene(), "failed")])]).comparisons
    assert not report.passed and "run ingest again" in report.errors[0]


def test_an_object_without_a_goal_of_its_color_is_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [*ALL, scene(WHITE)])
    (violation,) = report.violations
    assert "1 episode(s) have no goal object of its color" in violation.message


def test_the_tolerance_decides_what_the_same_color_is(tmp_path: Path) -> None:
    almost = scene((0.76, 0.04, 0.0), end=SLOTS["left"])
    _, _, report = check(tmp_path / "near", [*ALL, almost])
    assert report.passed, format_check(report)
    _, _, report = check(tmp_path / "strict", [*ALL, almost], SPEC.replace("cp:colorTolerance 0.05", "cp:colorTolerance 0.03"))
    assert any("no goal object of its color" in v.message for v in report.violations)
    _, _, report = check(tmp_path / "loose", ALL, SPEC.replace("cp:colorTolerance 0.05", "cp:colorTolerance 0.9"))
    assert any("4 episode(s) have more than one goal object of its color" in v.message for v in report.violations)


def test_a_goal_outside_every_region_is_a_warning(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [*ALL, scene(RED, a=(0.5, 0.6))])
    assert report.passed, format_check(report)
    assert any("1 episode(s) have its goal outside every region" in w.message for w in report.warnings)


def test_dataset_without_colors(tmp_path: Path) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", ALL, colors=False), tmp_path / "stores")
    assert not list(store.graph().subjects(None, CP.FinalPosition)), "final positions are stored only for datasets with colors"
    spec = tmp_path / "spec.ttl"
    spec.write_text(SPEC)
    (report,) = verify_store(store, [spec]).checks
    assert sum("no 'object_color." in e for e in report.errors) == 3, report.errors


# ---- Spec problems ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("cp:colorTolerance 0.05", 'cp:colorTolerance "TODO"', "TODO values: goal of cube: colorTolerance"),
        ("cp:regionXMax 0.2", 'cp:regionXMax "TODO"', "TODO values: goal of cube, region left: regionXMax"),
        ("cp:minEpisodesPerCombination 1", "cp:minEpisodesPerCombination 0", "minEpisodesPerCombination must be at least 1"),
        ("cp:minEpisodesPerCombination 1", "cp:minEpisodesPerCombination 1.5", "minEpisodesPerCombination must be a whole number"),
        ("cp:maxFinalDistance 0.04", "cp:maxFinalDistance 0.0", "maxFinalDistance must be greater than 0"),
        ("cp:colorTolerance 0.05", "cp:colorTolerance -0.05", "colorTolerance must not be negative"),
        ('"a" , "b"', '"a"', "at least two goalObjectName values"),
        ('"a" , "b"', '"a" , "cube"', "must not name the object itself"),
        ("cp:regionXMin 0.8", "cp:regionXMin 0.1", "regions 'left' and 'right' overlap"),
        ("cp:regionXMax 0.2", "cp:regionXMax -0.2", "regionXMin must be < regionXMax"),
        ('cp:name "right"', 'cp:name "left"', "two regions are named 'left'"),
        ("cp:hasGoalRegion spec:left , spec:right ;", "", "no region (cp:hasGoalRegion)"),
        ("a cp:GoalAssignmentRequirement", "a cp:AxisRequirement", "declares no cp:GoalAssignmentRequirement"),
    ],
)
def test_spec_problems_stop_the_check(tmp_path: Path, old: str, new: str, message: str) -> None:
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", ALL), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    assert old in SPEC
    spec.write_text(SPEC.replace(old, new))
    with pytest.raises(StoreError) as error:
        load_spec(store, spec)
    assert message in str(error.value)


def test_missing_fields_and_double_requirements_are_violations(tmp_path: Path) -> None:
    _, _, report = check(tmp_path / "a", ALL, SPEC.replace("cp:regionYMin 0.5 ; cp:regionYMax 0.7 .", "cp:regionYMax 0.7 .", 1))
    assert not report.passed and any("regionYMin" in v.message for v in report.violations), format_check(report)
    again = SPEC.split("spec:req a ", 1)[1].split("spec:left a ", 1)[0].replace("spec:left , spec:right", "spec:other")
    region = 'spec:other a cp:GoalRegion ; cp:name "all" ; cp:regionXMin 0.0 ; cp:regionXMax 1.0 ; cp:regionYMin 0.0 ; cp:regionYMax 1.0 .'
    _, _, report = check(tmp_path / "b", ALL, f"{SPEC}\nspec:axis cp:hasRequirement spec:req2 .\nspec:req2 a {again}\n{region}")
    assert any("More than one goal assignment requirement for 'cube'" in v.message for v in report.violations), format_check(report)


@pytest.mark.parametrize("name", ["goal_assignment", "object_pose", "image_augmentation", "object_property"])
def test_shipped_specs_of_cube_sorting(tmp_path: Path, name: str) -> None:
    """The template stops with its TODO values; the filled copy has the same fields and loads."""
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", ALL), tmp_path / "stores")
    with pytest.raises(StoreError, match="Spec still has TODO values"):
        load_spec(store, ROOT / "specs" / "cube_sorting" / f"{name}.ttl")
    load_spec(store, ROOT / "my_specs" / "cube_sorting" / f"{name}.ttl")


# ---- Comparison with a rollout ----------------------------------------------------------


def test_comparison_judges_runs_by_their_combination(tmp_path: Path) -> None:
    recorded = [scene(RED, "left"), scene(BLUE, "right")]  # the goal is always on the left
    runs = [(scene(RED, "left"), "succeeded"), (scene(BLUE, "left"), "failed"), (scene(RED, "right"), "failed"),
            (scene(BLUE, "right"), "succeeded"), (scene(RED, "right"), "succeeded"), (scene(RED, "right"), "aborted")]
    store, result, report = compare(tmp_path, recorded, runs)
    assert report.passed, format_comparison(report)
    (judged,) = report.axes[0].objects
    assert (judged.runs, judged.runs_covered, judged.successes_covered, judged.successes_not_covered) == (5, 2, 2, 1)
    assert report.axes[0].run_covered == {0: True, 1: False, 2: False, 3: True, 4: False}
    assert any("3 run(s) have a combination of goal and region that the dataset does not cover (2 failed)" in w.message for w in report.warnings)
    text = format_comparison(report)
    assert "success: 2/2 covered vs 1/3 not covered" in text
    assert "record more episodes with goal a in region right (has 0, needs 1; 2 run(s), 1 failed)" in text
    stored = store.graph()
    placed = {int(stored.value(stored.value(p, CP.ofRun), CP["index"])): p for p in stored.subjects(None, CP.GoalAssignmentPlacement)}
    assert sorted(placed) == [0, 1, 2, 3, 4] and str(stored.value(placed[1], CP.inGoalCombination)).endswith("/combination/b/right")
    paths = save_figures(store.root, result, checks=False)
    assert [p.name for p in paths] == ["spec__run__cube_goal.png"] and paths[0].stat().st_size > 1000


def test_a_run_whose_goal_is_in_no_region_is_not_covered(tmp_path: Path) -> None:
    _, _, report = compare(tmp_path, ALL, [(scene(RED, a=(0.5, 0.6)), "failed"), (scene(RED), "succeeded")])
    assert report.axes[0].run_covered == {0: False, 1: True}
    text = format_comparison(report)
    assert "1 run(s) have no single goal object of the color of 'cube', or it is outside every region" in text
    (warning,) = report.warnings
    assert "1 run(s) have no combination" in warning.message and "(1 failed)" in warning.message
    assert "1 run(s) without a combination; widen the regions" in text


def _planned(combinations) -> list[dict]:
    """The 180 attempts of a recording of Cube Sorting with seed 101, as its task draws them."""
    path = ROOT / "packages" / "simulator" / "src" / "simulator" / "tasks" / "cube_sorting" / "layout.py"
    spec = importlib.util.spec_from_file_location("cube_sorting_layout", path)
    layout = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(layout)
    episodes = []
    for index in range(180):
        e = layout.draw_layout(101, index, getattr(layout, combinations), (0.09, 0.045), 0.012)
        start = {"cube": (9.0 + e.cube_offset[0], 6.42 + e.cube_offset[1])}
        start |= {f"{c}_platform": (9.0 + 0.17 * (e.slots[i] - 1) + e.platform_offsets[i][0], 6.6 + e.platform_offsets[i][1]) for i, c in enumerate(layout.COLORS)}
        colors = {"cube": layout.RGB[layout.COLORS[e.color]]} | {f"{c}_platform": layout.RGB[c] for c in layout.COLORS}
        episodes.append({"colors": colors, "start": start, "end": {**start, "cube": start[f"{layout.COLORS[e.color]}_platform"]}})
    return episodes


@pytest.mark.parametrize(("combinations", "missing", "empty_offsets"), [("D1_COMBINATIONS", 6, 3), ("D2_COMBINATIONS", 3, 1), ("ALL_COMBINATIONS", 0, 0)])
def test_the_planned_datasets_of_cube_sorting(tmp_path: Path, combinations: str, missing: int, empty_offsets: int) -> None:
    """What our filled specs say about the start states that the three recordings will have."""
    names = ("cube", "red_platform", "green_platform", "blue_platform")
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", _planned(combinations), names=names), tmp_path / "stores")
    specs = [ROOT / "my_specs" / "cube_sorting" / f"{name}.ttl" for name in ("object_pose", "goal_assignment", "relative_position")]
    pose, goals, offsets = verify_store(store, specs).checks
    assert pose.passed, format_check(pose)
    assert len(goals.violations) == missing and len(offsets.violations) == empty_offsets, format_check(goals) + format_check(offsets)


def test_a_log_without_colors_is_rejected(tmp_path: Path) -> None:
    _, _, report = compare(tmp_path, ALL, [(scene(), "succeeded")], colors=False)
    assert not report.passed
    assert any("Finished run 0 has no color for 'cube'" in e for e in report.errors), report.errors


def test_malformed_color_in_the_log(tmp_path: Path) -> None:
    broken = scene()
    broken["colors"]["cube"] = (0.8, 0.0)
    log = write_log(tmp_path / "run.jsonl", [(broken, "failed")])
    with pytest.raises(RolloutLogError, match=r"object_color of 'cube' must be \[r, g, b\]"):
        read_rollout_log(log)


def test_figure_of_the_dataset(tmp_path: Path) -> None:
    store, result, _ = check(tmp_path, ALL)
    paths = save_figures(store.root, result, comparisons=False)
    assert [p.name for p in paths] == ["spec__cube_goal.png"] and paths[0].stat().st_size > 1000
