"""Relative Position axis: episodes per cell of the offset between two objects, and where the rollout runs' offsets fall.

A requirement names an object and a reference object. The offset of an episode
or run is (object x - reference x, object y - reference y) at its first frame.
Each requirement splits [offsetXMin, offsetXMax] into numBinsOffsetX bins
(column i) and [offsetYMin, offsetYMax] into numBinsOffsetY bins (row j), with
the edge rule of ``grid.py``. A cell is covered when at least
minEpisodesPerCell dataset episodes started with an offset inside it. A rollout
run is covered on this axis when, for every requirement, its offset falls in a
covered cell.

Resets usually draw positions again when two objects would start too close to
each other. With minSeparation set to that distance, a cell whose centre is
closer to the reference object is optional: it is counted and shown, but does
not have to reach the minimum. Runs are judged by the same rule in every cell.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

Offset = tuple[Decimal, Decimal]

REQUIREMENTS_QUERY = """
SELECT ?req ?name ?reference ?x0 ?x1 ?y0 ?y1 ?nx ?ny ?min ?separation WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis cp:hasRequirement ?req .
    ?req a cp:RelativePositionRequirement ; cp:objectName ?name ; cp:referenceObjectName ?reference ;
         cp:offsetXMin ?x0 ; cp:offsetXMax ?x1 ; cp:offsetYMin ?y0 ; cp:offsetYMax ?y1 ;
         cp:numBinsOffsetX ?nx ; cp:numBinsOffsetY ?ny ; cp:minEpisodesPerCell ?min .
    OPTIONAL { ?req cp:minSeparation ?separation }
}
"""


@dataclass
class Requirement:
    iri: URIRef
    object_name: str
    reference: str
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal
    nx: int
    ny: int
    min_episodes: int
    min_separation: Decimal = Decimal(0)

    @property
    def label(self) -> str:
        return f"{self.object_name} from {self.reference}"

    @property
    def file_label(self) -> str:
        """The label for file names (no spaces)."""
        return f"{self.object_name}_from_{self.reference}"

    @property
    def valid(self) -> bool:
        return self.x0 < self.x1 and self.y0 < self.y1 and self.nx >= 1 and self.ny >= 1

    def lattice(self, offset: Offset) -> tuple[int, int]:
        return lattice_index(offset[0], self.x0, self.x1, self.nx), lattice_index(offset[1], self.y0, self.y1, self.ny)

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny

    def bounds(self, i: int, j: int) -> tuple[float, float, float, float]:
        return (
            float(cell_edge(self.x0, self.x1, self.nx, i)), float(cell_edge(self.x0, self.x1, self.nx, i + 1)),
            float(cell_edge(self.y0, self.y1, self.ny, j)), float(cell_edge(self.y0, self.y1, self.ny, j + 1)),
        )

    def required(self, i: int, j: int) -> bool:
        """Whether cell (i, j) has to reach the minimum: its centre is not closer to the reference than minSeparation.

        Compared as squares of exact decimals, so a centre at exactly that distance is required."""
        centre_x = (cell_edge(self.x0, self.x1, self.nx, i) + cell_edge(self.x0, self.x1, self.nx, i + 1)) / 2
        centre_y = (cell_edge(self.y0, self.y1, self.ny, j) + cell_edge(self.y0, self.y1, self.ny, j + 1)) / 2
        return centre_x**2 + centre_y**2 >= self.min_separation**2

    def cell_iri(self, k: int) -> URIRef:
        return URIRef(f"{self.iri}/cell/{k}")

    def describe(self) -> str:
        return f"dx={float(self.x0):g}..{float(self.x1):g}  dy={float(self.y0):g}..{float(self.y1):g} m"


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    rows = graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset})
    result = [
        Requirement(
            row.req, str(row.name), str(row.reference), dec(row.x0), dec(row.x1), dec(row.y0), dec(row.y1),
            int(row.nx), int(row.ny), int(row.min), dec(row.separation) if row.separation is not None else Decimal(0),
        )
        for row in rows
    ]
    return sorted(result, key=lambda r: (r.object_name, r.reference))


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {name for r in requirements(graph, dataset) for name in (r.object_name, r.reference)}


def start_positions(graph: Graph, owner: URIRef) -> dict[str, Offset]:
    """Object name -> (x, y) at the start of one episode or run."""
    positions = {}
    for obj in graph.objects(owner, CP.hasTaskObject):
        position = graph.value(obj, CP.hasPosition)
        x, y = graph.value(position, CP.positionX), graph.value(position, CP.positionY)
        if x is not None and y is not None:
            positions[str(graph.value(obj, CP.name))] = (dec(x), dec(y))
    return positions


def offsets(req: Requirement, positions: dict[int, dict[str, Offset]]) -> dict[int, Offset]:
    """Index of the episode or run -> (dx, dy), for those that have both objects."""
    result = {}
    for index, objects in positions.items():
        if req.object_name in objects and req.reference in objects:
            (x, y), (x_ref, y_ref) = objects[req.object_name], objects[req.reference]
            result[index] = (x - x_ref, y - y_ref)
    return result


def episode_positions(graph: Graph, dataset: URIRef) -> dict[int, dict[str, Offset]]:
    return {int(graph.value(e, CP["index"])): start_positions(graph, e) for e in graph.objects(dataset, CP.hasEpisode)}


def cell_counts(req: Requirement, values: dict[int, Offset]) -> Counter:
    """Cell index (row-major, k = j * nx + i) -> number of episodes in it."""
    counts: Counter = Counter()
    if not req.valid:
        return counts
    for offset in values.values():
        i, j = req.lattice(offset)
        if req.inside(i, j):
            counts[j * req.nx + i] += 1
    return counts


# ---- Dataset check -----------------------------------------------------------


@dataclass
class OffsetCoverage:
    req: Requirement
    counts: list[list[int]]
    """counts[j][i]: episodes with the offset in x bin i and y bin j."""
    required: list[list[bool]]
    """required[j][i]: whether the cell has to reach the minimum."""

    def _cells(self) -> list[tuple[int, bool]]:
        return [(n, need) for row, needs in zip(self.counts, self.required) for n, need in zip(row, needs)]

    @property
    def cells_covered(self) -> int:
        """Required cells that reach the minimum."""
        return sum(need and n >= self.req.min_episodes for n, need in self._cells())

    @property
    def cells_total(self) -> int:
        """Required cells."""
        return sum(need for _, need in self._cells())

    @property
    def cells_optional(self) -> int:
        return len(self._cells()) - self.cells_total


@dataclass
class RelativePositionCheck(AxisCheck):
    coverage: list[OffsetCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for t in self.coverage:
            r = t.req
            lines.append(f"[{r.label}] {r.describe()}  covered {t.cells_covered}/{t.cells_total} cells (>= {r.min_episodes} each)")
            lines += [f"  {note}" for note in _optional_note(t)]
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows, notes = [], []
        for t in self.coverage:
            r = t.req
            notes += [f"{r.label}: {note}" for note in _optional_note(t)]
            rows.append(
                [
                    r.label, f"{float(r.x0):g} .. {float(r.x1):g}", f"{float(r.y0):g} .. {float(r.y1):g}", f"{r.nx} x {r.ny}",
                    f">= {r.min_episodes}", f"{t.cells_covered}/{t.cells_total}", "met" if t.cells_covered == t.cells_total else "NOT met",
                ]
            )
        columns = ["Object", "dx (m)", "dy (m)", "Grid", "Episodes per cell", "Cells covered", "Status"]
        return [ReportTable("Relative Position: coverage", columns, rows, notes)] if rows else []


def _optional_note(t: OffsetCoverage) -> list[str]:
    if not t.cells_optional:
        return []
    return [f"{t.cells_optional} cell(s) are optional: their centre is closer than {float(t.req.min_separation):g} m to the reference object"]


def check_relative_positions(graph: Graph, dataset: URIRef, axis: str) -> RelativePositionCheck:
    """Episodes per cell; a Violation per required cell below the minimum, a Warning for episodes outside the ranges; the cells as derived nodes."""
    result = RelativePositionCheck(axis)
    positions = episode_positions(graph, dataset)
    for req in requirements(graph, dataset):
        if not req.valid:
            continue  # the SHACL requirement shape reports it
        values = offsets(req, positions)
        counts = cell_counts(req, values)
        columns, rows = range(req.nx), range(req.ny)
        table = OffsetCoverage(
            req, [[counts[j * req.nx + i] for i in columns] for j in rows], [[req.required(i, j) for i in columns] for j in rows]
        )
        result.coverage.append(table)
        for k in range(req.nx * req.ny):
            i, j = k % req.nx, k // req.nx
            lo_x, hi_x, lo_y, hi_y = req.bounds(i, j)
            cell = req.cell_iri(k)
            for p, o in (
                (RDF.type, CP.RelativePositionCell), (CP.ofRequirement, req.iri), (CP["index"], index_literal(k)),
                (CP.cellI, Literal(i, datatype=XSD.integer)), (CP.cellJ, Literal(j, datatype=XSD.integer)),
                (CP.cellOffsetXMin, _decimal(lo_x)), (CP.cellOffsetXMax, _decimal(hi_x)),
                (CP.cellOffsetYMin, _decimal(lo_y)), (CP.cellOffsetYMax, _decimal(hi_y)),
                (CP.cellRequired, Literal(table.required[j][i])),
                (CP.episodeCount, index_literal(counts[k])),
            ):
                result.derived.add((cell, p, o))
            if table.required[j][i] and counts[k] < req.min_episodes:
                result.findings.append(
                    Finding(
                        "Violation",
                        f"'{req.label}' cell (i={i}, j={j}) dx=[{lo_x:g}, {hi_x:g}] dy=[{lo_y:g}, {hi_y:g}] m "
                        f"has {counts[k]} episode(s); needs at least {req.min_episodes}",
                        [str(cell)],
                        axis,
                    )
                )
        outside = sorted(index for index, offset in values.items() if not req.inside(*req.lattice(offset)))
        if outside:
            result.findings.append(
                Finding(
                    "Warning",
                    f"'{req.label}': {len(outside)} episode(s) start with the offset outside the required ranges; they do not count toward coverage",
                    [f"{dataset}/episode/{index}" for index in outside],
                    axis,
                )
            )
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class OffsetRunCell:
    i: int
    j: int
    inside: bool
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class OffsetComparison:
    req: Requirement
    cells: dict[tuple[int, int], OffsetRunCell] = field(default_factory=dict)
    """Lattice cells that runs started in."""
    counts: Counter = field(default_factory=Counter)
    """Dataset episodes per cell of the requirement grid (row-major index), for every cell."""

    @property
    def runs(self) -> int:
        return sum(c.runs for c in self.cells.values())

    @property
    def runs_covered(self) -> int:
        return sum(c.runs for c in self.cells.values() if c.covered)

    @property
    def runs_outside(self) -> int:
        return sum(c.runs for c in self.cells.values() if not c.inside)

    @property
    def successes_covered(self) -> int:
        return sum(c.successes for c in self.cells.values() if c.covered)

    @property
    def successes_not_covered(self) -> int:
        return sum(c.successes for c in self.cells.values() if not c.covered)


@dataclass
class RelativePositionComparison(AxisComparison):
    pairs: list[OffsetComparison] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for pair in self.pairs:
            r = pair.req
            lines.append(f"[{r.label}] {r.describe()}, {r.nx}x{r.ny} cells, >= {r.min_episodes} episodes each")
            if pair.runs_outside:
                lines.append(f"  {pair.runs_outside} run(s) started with the offset outside your ranges")
            lines.append(
                f"  covered: {pair.runs_covered}/{pair.runs} runs ({pct(pair.runs_covered, pair.runs)})\n"
                f"  success: {rate(pair.successes_covered, pair.runs_covered)} covered vs "
                f"{rate(pair.successes_not_covered, pair.runs - pair.runs_covered)} not covered"
            )
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows, notes = [], []
        for pair in self.pairs:
            r = pair.req
            if pair.runs_outside:
                notes.append(f"{r.label}: {pair.runs_outside} run(s) started with the offset outside your ranges")
            rows.append(
                [
                    r.label, f"{float(r.x0):g} .. {float(r.x1):g}", f"{float(r.y0):g} .. {float(r.y1):g}", f"{r.nx} x {r.ny}", f">= {r.min_episodes}",
                    f"{pair.runs_covered}/{pair.runs} ({pct(pair.runs_covered, pair.runs)})",
                    rate(pair.successes_covered, pair.runs_covered), rate(pair.successes_not_covered, pair.runs - pair.runs_covered),
                ]
            )
        columns = ["Object", "dx (m)", "dy (m)", "Grid", "Episodes per cell", "Runs covered", "Success covered", "Success not covered"]
        return [ReportTable("Relative Position: rollout runs", columns, rows, notes)] if rows else []

    def hint_lines(self) -> list[str]:
        lines = []
        for pair in self.pairs:
            r = pair.req
            for c in sorted(pair.cells.values(), key=lambda c: (not c.inside, -(c.runs - c.successes), c.j, c.i)):
                if c.covered or not c.inside:
                    continue
                lo_x, hi_x, lo_y, hi_y = r.bounds(c.i, c.j)
                lines.append(
                    f"  {r.label}: record more episodes with dx {lo_x:g}..{hi_x:g} and dy {lo_y:g}..{hi_y:g} m "
                    f"(has {c.episodes}, needs {r.min_episodes}; {c.runs} run(s), {c.runs - c.successes} failed)"
                )
            if pair.runs_outside:
                failed = sum(c.runs - c.successes for c in pair.cells.values() if not c.inside)
                lines.append(
                    f"  {r.label}: {pair.runs_outside} run(s) started outside your ranges ({failed} failed); "
                    "widen the ranges in the spec, and the object positions in the task if it never places the objects that way"
                )
        return (["Relative position: where to record more episodes:", *lines, ""]) if lines else []


def compare_relative_positions(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> RelativePositionComparison:
    result = RelativePositionComparison(axis, {})
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    if not reqs:
        result.errors.append("The spec has no valid relative position requirement; nothing to compare")
        return result
    episodes = episode_positions(graph, dataset)
    runs: dict[int, dict[str, Offset]] = {}
    outcome: dict[int, bool] = {}
    nodes: dict[int, URIRef] = {}
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status not in ("succeeded", "failed"):
            continue
        index = int(graph.value(run, CP["index"]))
        outcome[index], nodes[index], runs[index] = status == "succeeded", run, start_positions(graph, run)
    result.run_covered = {index: True for index in sorted(outcome)}
    for req in reqs:
        counts = cell_counts(req, offsets(req, episodes))
        pair = OffsetComparison(req, counts=counts)
        for index, offset in sorted(offsets(req, runs).items()):
            i, j = req.lattice(offset)
            inside = req.inside(i, j)
            n = counts[j * req.nx + i] if inside else 0
            cell = pair.cells.setdefault((i, j), OffsetRunCell(i, j, inside, n, inside and n >= req.min_episodes))
            cell.runs += 1
            cell.successes += outcome[index]
            if not cell.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/relative_position/{nodes[index].rsplit('/', 1)[-1]}/{req.iri.rsplit('/', 1)[-1]}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.RelativePositionPlacement), (CP.ofRun, nodes[index]), (CP.ofRequirement, req.iri),
                (CP.cellI, Literal(i, datatype=XSD.integer)), (CP.cellJ, Literal(j, datatype=XSD.integer)),
                (CP.covered, Literal(cell.covered)),
            ):
                result.derived.add((placement, p, o))
            if inside:
                result.derived.add((placement, CP.inRelativePositionCell, req.cell_iri(j * req.nx + i)))
        result.pairs.append(pair)
        not_covered = [c for c in pair.cells.values() if not c.covered]
        if not_covered:
            n = sum(c.runs for c in not_covered)
            result.findings.append(
                Finding(
                    "Warning",
                    f"'{req.label}': {n} run(s) started with a relative position the dataset does not cover "
                    f"({n - sum(c.successes for c in not_covered)} failed)",
                    [f"{req.file_label}/cell/({c.i}, {c.j})" for c in not_covered],
                    axis,
                )
            )
    return result


def _decimal(value: float) -> Literal:
    return Literal(Decimal(str(round(value, 6))), datatype=XSD.decimal)
