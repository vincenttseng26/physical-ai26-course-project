"""Relative Position axis: does the dataset cover where one object starts *relative to another*?

The Object Poses axis counts episodes per cell for each object on its own. A
dataset can pass that check and still have few episodes for some arrangements
of two objects, although the robot's motion depends on both. This axis counts
episodes per cell of the offset (object - reference object).

It needs no column of its own: the positions are those the store records for
every dataset (object_position.<name>) and rollout.

Files:
  ontology.ttl        RelativePositionAxis, its requirement, cells, run placements
  shapes.ttl          SHACL rules on the dataset (both objects recorded, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has both objects)
  coverage.py         per-cell episode counts (verify) and run placements (compare)
"""

from __future__ import annotations

from rdflib import Graph, URIRef

from ...graph import CP
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_relative_positions, compare_relative_positions, required_objects

_RANGE_FIELDS = [CP.offsetXMin, CP.offsetXMax, CP.offsetYMin, CP.offsetYMax]
_WHOLE_FIELDS = [CP.numBinsOffsetX, CP.numBinsOffsetY, CP.minEpisodesPerCell]


def _label(spec: Graph):
    def label(node) -> str | None:
        name, reference = spec.value(node, CP.objectName), spec.value(node, CP.referenceObjectName)
        return f"{name} from {reference}" if name and reference else None

    return label


class RelativePositionVerifier(Verifier):
    name = "relative_position"
    axis_class = CP.RelativePositionAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.RelativePositionAxis)):
            return []
        label = _label(spec)
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, [*_RANGE_FIELDS, CP.minSeparation], _WHOLE_FIELDS, label)
        if errors:
            return errors
        for req in spec.subjects(None, CP.RelativePositionRequirement):
            name = label(req) or req
            if spec.value(req, CP.objectName) is not None and spec.value(req, CP.objectName) == spec.value(req, CP.referenceObjectName):
                errors.append(f"{name}: objectName and referenceObjectName must be two different objects")
            x0, x1, y0, y1 = (number(spec, req, p) for p in _RANGE_FIELDS)
            if None not in (x0, x1) and not x0 < x1:
                errors.append(f"{name}: offsetXMin must be < offsetXMax, got {x0:g}..{x1:g}")
            if None not in (y0, y1) and not y0 < y1:
                errors.append(f"{name}: offsetYMin must be < offsetYMax, got {y0:g}..{y1:g}")
            for field in _WHOLE_FIELDS:
                value = number(spec, req, field)
                if value is not None and value < 1:
                    errors.append(f"{name}: {field.split('#')[-1]} must be at least 1, got {value:g}")
            separation = number(spec, req, CP.minSeparation)
            if separation is not None and separation < 0:
                errors.append(f"{name}: minSeparation must not be negative, got {separation:g}")
        if not errors and not any(spec.subjects(None, CP.RelativePositionRequirement)):
            errors.append("Spec declares no cp:RelativePositionRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        return [
            f"Dataset has no 'object_position.{name}' column, which the spec requires (recorded: {', '.join(sorted(recorded)) or 'none'})"
            for name in sorted(required_objects(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_relative_positions(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_relative_positions(graph, rollout, dataset, comparison, self.name)
