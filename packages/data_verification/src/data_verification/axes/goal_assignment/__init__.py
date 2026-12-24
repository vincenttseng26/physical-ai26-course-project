"""Goal Assignment axis: does the dataset show every goal in every place, and does every episode end at the right one?

In some tasks the color of an object decides which goal object it belongs to,
and the goal objects stand in different places. A dataset can contain every
color and every place and still miss combinations of the two. The three checks
of the course look at one object, or the light, at a time, and Relative Position
at the offset between two objects. None of them compares the color of an object
with the place of its goal. This axis counts episodes per combination of goal
object and place, and checks that the object is at its goal in the last frame.

Files:
  ontology.ttl        GoalAssignmentAxis, its requirement and regions, final positions, combinations, run placements
  shapes.ttl          SHACL rules on the dataset (colors and positions recorded, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has colors and positions)
  coverage.py         goal and region per episode, counts, end of the episodes (verify) and run groups (compare)
"""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

from rdflib import Graph, URIRef

from ...dataset import OBJECT_COLOR_KEY_PREFIX, OBJECT_COLOR_NAMES, OBJECT_POSITION_KEY_PREFIX, OBJECT_POSITION_NAMES
from ...dataset import read_first_frame_vectors, read_last_frame_vectors
from ...graph import CP, add_final_position, add_object_color
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import NO_ENDS, check_goal_assignment, compare_goal_assignment, missing_ends, required_objects

_BOUNDS = [CP.regionXMin, CP.regionXMax, CP.regionYMin, CP.regionYMax]


def _label(spec: Graph):
    def label(node) -> str | None:
        """Object of the requirement ``node``, or requirement and name of the region ``node``."""
        owner = spec.value(None, CP.hasGoalRegion, node)
        name = spec.value(node if owner is None else owner, CP.objectName)
        if name is None:
            return None
        return f"goal of {name}" if owner is None else f"goal of {name}, region {spec.value(node, CP.name) or node}"

    return label


class GoalAssignmentVerifier(Verifier):
    name = "goal_assignment"
    axis_class = CP.GoalAssignmentAxis
    package = __name__

    def recorded_names(self, graph: Graph, dataset: URIRef) -> list[str]:
        """The objects with a position and a color."""
        return sorted({str(n) for n in graph.objects(dataset, CP.recordedObject)} & {str(n) for n in graph.objects(dataset, CP.recordedColorObject)})

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        if not read_first_frame_vectors(root, OBJECT_COLOR_KEY_PREFIX, len(OBJECT_COLOR_NAMES)):
            return []  # without colors no episode has a goal in the sense of this axis
        errors = []
        for name, episodes in sorted(read_last_frame_vectors(root, OBJECT_POSITION_KEY_PREFIX, len(OBJECT_POSITION_NAMES)).items()):
            for index, xyz in sorted(episodes.items()):
                if all(math.isfinite(v) for v in xyz):
                    add_final_position(graph, URIRef(f"{dataset}/episode/{index}"), name, xyz)
                else:
                    errors.append(f"Episode {index}: non-finite position for '{name}' in the last frame")
        return errors

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for name, rgb in sorted(run.object_colors.items()):
                add_object_color(graph, URIRef(f"{rollout}/run/{run.index}"), name, rgb)
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.GoalAssignmentAxis)):
            return []
        label = _label(spec)
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, [*_BOUNDS, CP.colorTolerance, CP.maxFinalDistance], [CP.minEpisodesPerCombination], label)
        if errors:
            return errors
        for req in spec.subjects(None, CP.GoalAssignmentRequirement):
            name = label(req) or req
            goals = {str(g) for g in spec.objects(req, CP.goalObjectName)}
            if str(spec.value(req, CP.objectName)) in goals:
                errors.append(f"{name}: goalObjectName must not name the object itself")
            if len(goals) < 2:
                errors.append(f"{name}: needs at least two goalObjectName values, got {len(goals)}")
            minimum, tolerance = number(spec, req, CP.minEpisodesPerCombination), number(spec, req, CP.colorTolerance)
            distance = number(spec, req, CP.maxFinalDistance)
            if minimum is not None and minimum < 1:
                errors.append(f"{name}: minEpisodesPerCombination must be at least 1, got {minimum:g}")
            if tolerance is not None and tolerance < 0:
                errors.append(f"{name}: colorTolerance must not be negative, got {tolerance:g}")
            if distance is not None and distance <= 0:
                errors.append(f"{name}: maxFinalDistance must be greater than 0, got {distance:g}")
            errors += self._region_errors(spec, req, name, label)
        if not errors and not any(spec.subjects(None, CP.GoalAssignmentRequirement)):
            errors.append("Spec declares no cp:GoalAssignmentRequirement; nothing to check")
        return sorted(errors)

    @staticmethod
    def _region_errors(spec: Graph, req, name, label) -> list[str]:
        errors, boxes = [], []
        for region in spec.objects(req, CP.hasGoalRegion):
            x0, x1, y0, y1 = (number(spec, region, p) for p in _BOUNDS)
            if None in (x0, x1, y0, y1):
                continue  # a missing value is reported by the SHACL shapes
            if not (x0 < x1 and y0 < y1):
                errors.append(f"{label(region)}: regionXMin must be < regionXMax and regionYMin < regionYMax")
                continue
            boxes.append((str(spec.value(region, CP.name)), x0, x1, y0, y1))
        if not any(spec.objects(req, CP.hasGoalRegion)):
            errors.append(f"{name}: no region (cp:hasGoalRegion)")
        for (a, ax0, ax1, ay0, ay1), (b, bx0, bx1, by0, by1) in combinations(sorted(boxes), 2):
            if a == b:
                errors.append(f"{name}: two regions are named '{a}'")
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                errors.append(f"{name}: regions '{a}' and '{b}' overlap")
        return errors

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        errors = []
        for column, prop in (("object_position", CP.recordedObject), ("object_color", CP.recordedColorObject)):
            recorded = {str(n) for n in graph.objects(dataset, prop)}
            errors += [
                f"Dataset has no '{column}.{name}' column, which the spec requires (recorded: {', '.join(sorted(recorded)) or 'none'})"
                for name in sorted(required_objects(graph, dataset) - recorded)
            ]
        return errors or [NO_ENDS.format(name) for name in missing_ends(graph, dataset)]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_goal_assignment(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_goal_assignment(graph, rollout, dataset, comparison, self.name)
