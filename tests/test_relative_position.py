"""Relative Position axis (offset between two objects) through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_verification import StoreError, compare_store, format_check, format_comparison, ingest_dataset, load_spec, verify_store
from data_verification.figures import save_figures
from data_verification.graph import CP
from data_verification.rollout_log import OBJECT_POSITION_FACTOR, ROLLOUT_LOG_VERSION
from test_object_position_coverage import write_dataset

# 2 x 2 cells of 10 cm: dx 0.0..0.2, dy -0.1..0.1
SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .

spec:axis a cp:RelativePositionAxis ; cp:hasRequirement spec:req .
spec:req a cp:RelativePositionRequirement ;
    cp:objectName "target" ; cp:referenceObjectName "cup" ;
    cp:offsetXMin 0.0 ; cp:offsetXMax 0.2 ; cp:offsetYMin -0.1 ; cp:offsetYMax 0.1 ;
    cp:numBinsOffsetX 2 ; cp:numBinsOffsetY 2 ;
    cp:minEpisodesPerCell 1 .
"""

# One offset per cell, in the order of the cell index k = j * 2 + i.
CELL_OFFSETS = [(0.05, -0.05), (0.15, -0.05), (0.05, 0.05), (0.15, 0.05)]


def objects(offset: tuple[float, float], cup: tuple[float, float] = (8.9, 6.5)) -> dict[str, list[tuple[float, float]]]:
    return {"cup": [cup], "target": [(cup[0] + offset[0], cup[1] + offset[1])]}


def dataset_of(tmp_path: Path, offsets=CELL_OFFSETS) -> Path:
    """One episode per offset; the cup starts somewhere else in every episode."""
    return write_dataset(tmp_path / "ds", {i: objects(o, (8.8 + 0.01 * i, 6.4 + 0.02 * i)) for i, o in enumerate(offsets)})


def check(tmp_path: Path, offsets=CELL_OFFSETS, spec_text: str = SPEC):
    store, _ = ingest_dataset(dataset_of(tmp_path, offsets), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    spec.write_text(spec_text)
    result = verify_store(store, [spec])
    return store, result, result.checks[0]


def write_log(path: Path, runs: list[tuple[tuple[float, float] | None, str]]) -> Path:
    """runs: (offset, status) per run; offset None leaves the target out."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x_eval.py", "eval_sha256": "0" * 64, "seed": 1}]
    for i, (offset, status) in enumerate(runs):
        positions = {"cup": [8.9, 6.5, 0.9]}
        if offset is not None:
            positions["target"] = [8.9 + offset[0], 6.5 + offset[1], 0.9]
        lines.append({"type": "episode", "episode": i, "status": status, "factors": {OBJECT_POSITION_FACTOR: positions}})
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def compare(tmp_path: Path, runs, offsets=CELL_OFFSETS, spec_text: str = SPEC):
    store, _, _ = check(tmp_path, offsets, spec_text)
    result = compare_store(store, [tmp_path / "spec.ttl"], [write_log(tmp_path / "rollout" / "run.jsonl", runs)])
    return store, result, result.comparisons[0]


# ---- Dataset check --------------------------------------------------------------------


def test_coverage_counts_offsets_not_positions(tmp_path: Path) -> None:
    _, _, report = check(tmp_path / "a")
    assert report.passed, format_check(report)
    (axis,) = report.axes
    assert axis.axis == "relative_position"
    assert axis.coverage[0].counts == [[1, 1], [1, 1]]

    _, _, report = check(tmp_path / "b", [CELL_OFFSETS[0]] * 4)  # four cup positions, one offset
    assert not report.passed
    assert report.axes[0].coverage[0].counts == [[4, 0], [0, 0]]
    messages = [v.message for v in report.violations]
    assert len(messages) == 3 and any("cell (i=1, j=0) dx=[0.1, 0.2] dy=[-0.1, 0] m has 0 episode(s)" in m for m in messages), messages


def test_cells_closer_than_the_minimum_separation_are_optional(tmp_path: Path) -> None:
    text = SPEC.replace("cp:minEpisodesPerCell 1 .", "cp:minEpisodesPerCell 1 ; cp:minSeparation 0.1 .")  # centres at 7 cm (i=0) and 16 cm (i=1)
    store, _, report = check(tmp_path, [CELL_OFFSETS[1], CELL_OFFSETS[3]], text)
    assert report.passed, format_check(report)
    table = report.axes[0].coverage[0]
    assert table.required == [[False, True], [False, True]]
    assert (table.cells_covered, table.cells_total, table.cells_optional) == (2, 2, 2)
    assert "2 cell(s) are optional" in format_check(report)
    stored = store.graph()
    assert sorted(bool(stored.value(c, CP.cellRequired).toPython()) for c in stored.subjects(None, CP.RelativePositionCell)) == [False, False, True, True]


def test_cell_centre_at_exactly_the_minimum_separation_is_required() -> None:
    """Centre (1.5, 11.2), distance exactly 11.3: as floats, the distance comes out smaller than 11.3."""
    from decimal import Decimal as D

    from rdflib import URIRef

    from data_verification.axes.relative_position.coverage import Requirement

    req = Requirement(URIRef("urn:r"), "a", "b", D("1.0"), D("2.0"), D("11.0"), D("11.4"), 1, 1, 1, D("11.3"))
    assert req.required(0, 0)
    req.min_separation = D("11.300001")
    assert not req.required(0, 0)


def test_episodes_outside_the_ranges_give_one_warning(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [*CELL_OFFSETS, (0.3, 0.0), (0.05, -0.2)])
    assert report.passed, format_check(report)
    (warning,) = [w for w in report.warnings if "outside the required ranges" in w.message]
    assert "2 episode(s)" in warning.message and [n.rsplit("/", 1)[-1] for n in warning.focus_nodes] == ["4", "5"]


def test_dataset_without_the_object_is_an_error(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, spec_text=SPEC.replace('"target"', '"plate"'))
    assert not report.passed
    assert any("no 'object_position.plate' column" in e for e in report.errors), report.errors


def test_one_spec_with_two_pairs(tmp_path: Path) -> None:
    other = """
spec:axis cp:hasRequirement spec:back .
spec:back a cp:RelativePositionRequirement ;
    cp:objectName "cup" ; cp:referenceObjectName "target" ;
    cp:offsetXMin -0.2 ; cp:offsetXMax 0.0 ; cp:offsetYMin -0.1 ; cp:offsetYMax 0.1 ;
    cp:numBinsOffsetX 1 ; cp:numBinsOffsetY 1 ;
    cp:minEpisodesPerCell 4 .
"""
    _, _, report = check(tmp_path, spec_text=SPEC + other)
    assert report.passed, format_check(report)
    assert [t.req.label for t in report.axes[0].coverage] == ["cup from target", "target from cup"]


@pytest.mark.parametrize("second", ["spec:axis cp:hasRequirement spec:again .", "spec:axis2 a cp:RelativePositionAxis ; cp:hasRequirement spec:again ."])
def test_the_same_pair_twice_is_a_violation(tmp_path: Path, second: str) -> None:
    again = SPEC.split("spec:req a ", 1)[1]
    _, _, report = check(tmp_path, spec_text=f"{SPEC}\n{second}\nspec:again a {again}")
    assert any("More than one relative position requirement" in v.message for v in report.violations), format_check(report)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("cp:numBinsOffsetX 2", 'cp:numBinsOffsetX "TODO"', "TODO values: target from cup: numBinsOffsetX"),
        ("cp:numBinsOffsetX 2", "cp:numBinsOffsetX 0", "numBinsOffsetX must be at least 1"),
        ("cp:offsetXMax 0.2", "cp:offsetXMax -0.2", "offsetXMin must be < offsetXMax"),
        ("cp:offsetYMax 0.1", 'cp:offsetYMax "0.1"', "offsetYMax must be a number without quotes"),
        ("cp:minEpisodesPerCell 1", "cp:minEpisodesPerCell 1 ; cp:minSeparation -0.1", "minSeparation must not be negative"),
        ('"target"', '"cup"', "must be two different objects"),
        ("a cp:RelativePositionRequirement", "a cp:AxisRequirement", "declares no cp:RelativePositionRequirement"),
    ],
)
def test_spec_problems_stop_the_check(tmp_path: Path, old: str, new: str, message: str) -> None:
    store, _ = ingest_dataset(dataset_of(tmp_path), tmp_path / "stores")
    spec = tmp_path / "spec.ttl"
    assert old in SPEC
    spec.write_text(SPEC.replace(old, new))
    with pytest.raises(StoreError) as error:
        load_spec(store, spec)
    assert message in str(error.value)


def test_missing_field_is_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, spec_text=SPEC.replace("cp:offsetYMin -0.1 ; ", ""))
    assert not report.passed and any("offsetYMin" in v.message for v in report.violations), format_check(report)


# ---- Comparison with a rollout ----------------------------------------------------------


def test_comparison_places_runs_by_their_offset(tmp_path: Path) -> None:
    runs = [(CELL_OFFSETS[0], "succeeded"), (CELL_OFFSETS[1], "failed"), ((0.3, 0.0), "failed"), (CELL_OFFSETS[0], "aborted")]
    _, _, result = compare(tmp_path, runs, offsets=[CELL_OFFSETS[0], CELL_OFFSETS[2], CELL_OFFSETS[3]])
    assert result.passed, format_comparison(result)
    (pair,) = result.axes[0].pairs
    assert (pair.runs, pair.runs_covered, pair.successes_covered, pair.runs_outside) == (3, 1, 1, 1)
    assert result.axes[0].run_covered == {0: True, 1: False, 2: False}
    assert any("2 run(s) started with a relative position the dataset does not cover (2 failed)" in w.message for w in result.warnings)
    hints = "\n".join(result.axes[0].hint_lines())
    assert "dx 0.1..0.2 and dy -0.1..0 m (has 0, needs 1; 1 run(s), 1 failed)" in hints
    assert "1 run(s) started outside your ranges" in hints


def test_comparison_is_stored_with_the_cells_of_the_runs(tmp_path: Path) -> None:
    store, _, _ = compare(tmp_path, [(CELL_OFFSETS[3], "succeeded"), ((0.3, 0.0), "failed")])
    stored = store.graph()
    placements = {int(stored.value(stored.value(p, CP.ofRun), CP["index"])): p for p in stored.subjects(None, CP.RelativePositionPlacement)}
    assert [bool(stored.value(placements[i], CP.covered).toPython()) for i in (0, 1)] == [True, False]
    assert str(stored.value(placements[0], CP.inRelativePositionCell)).endswith("/cell/3")
    assert stored.value(placements[1], CP.inRelativePositionCell) is None
    assert int(stored.value(placements[1], CP.cellI)) == 3  # past the grid


def test_run_without_the_object_is_rejected(tmp_path: Path) -> None:
    _, _, result = compare(tmp_path, [(CELL_OFFSETS[0], "succeeded"), (None, "failed")])
    assert not result.passed
    assert any("Finished run 1 has no initial position for 'target'" in e for e in result.errors), format_comparison(result)


def test_figures(tmp_path: Path) -> None:
    text = SPEC.replace("cp:minEpisodesPerCell 1 .", "cp:minEpisodesPerCell 1 ; cp:minSeparation 0.1 .")
    store, result, _ = check(tmp_path, spec_text=text)
    assert [p.name for p in save_figures(store.root, result, comparisons=False)] == ["spec__target_from_cup.png"]
    log = write_log(tmp_path / "rollout" / "run.jsonl", [(CELL_OFFSETS[0], "succeeded"), ((0.3, 0.0), "failed")])
    paths = save_figures(store.root, compare_store(store, [tmp_path / "spec.ttl"], [log]), checks=False)
    assert [p.name for p in paths] == ["spec__run__target_from_cup.png"] and paths[0].stat().st_size > 1000
