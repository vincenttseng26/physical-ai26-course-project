"""Goal Assignment axis: the goal of every episode and run, episodes per combination, and the end of the episodes.

A requirement names an object and the goal objects it can belong to. The goal
of an episode (or run) is the goal object whose color equals the object's
color at the start: no channel differs by more than colorTolerance. Its region
is the region of the spec that contains the goal object's first position (edges
included; if two regions share an edge, the first one by x, then y).

A combination (goal object, region) is covered when at least
minEpisodesPerCombination dataset episodes have it. A rollout run is covered on
this axis when, for every requirement, its combination is covered.

With maxFinalDistance, the object also has to be within that distance of its
goal in the last frame (in the table plane). An episode that ends somewhere
else demonstrates the wrong behavior: it fails the check and does not count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...grid import dec
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

Vector = tuple[Decimal, ...]
Combination = tuple[str, str]
"""(goal object, region)."""


@dataclass
class Region:
    iri: URIRef
    name: str
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal

    def contains(self, position: Vector) -> bool:
        return self.x0 <= position[0] <= self.x1 and self.y0 <= position[1] <= self.y1


@dataclass
class Scene:
    """What an episode or run shows about its objects, by object name."""

    colors: dict[str, Vector]
    start: dict[str, Vector]
    end: dict[str, Vector]
    """Positions in the last frame; empty for runs, whose log has the start only."""


@dataclass
class Requirement:
    iri: URIRef
    object_name: str
    goals: list[str]
    regions: list[Region]
    tolerance: Decimal
    min_episodes: int
    max_final_distance: Decimal | None = None

    @property
    def combinations(self) -> list[Combination]:
        return [(goal, region.name) for goal in self.goals for region in self.regions]

    def recorded_in(self, scene: Scene) -> bool:
        names = (self.object_name, *self.goals)
        return all(name in scene.colors and name in scene.start for name in names)

    def goals_of(self, scene: Scene) -> list[str]:
        """The goal objects that have the object's color; one of them, unless the scene or the tolerance is wrong."""
        own = scene.colors[self.object_name]
        return [g for g in self.goals if max(abs(a - b) for a, b in zip(own, scene.colors[g])) <= self.tolerance]

    def region_of(self, goal: str, scene: Scene) -> Region | None:
        return next((r for r in self.regions if r.contains(scene.start[goal])), None)

    def ends_at(self, goal: str, scene: Scene) -> bool:
        if self.max_final_distance is None:
            return True
        if self.object_name not in scene.end or goal not in scene.end:
            return False
        (x, y, *_), (goal_x, goal_y, *_) = scene.end[self.object_name], scene.end[goal]
        return (x - goal_x) ** 2 + (y - goal_y) ** 2 <= self.max_final_distance**2

    def combination_iri(self, combination: Combination) -> URIRef:
        return URIRef(f"{self.iri}/combination/" + "/".join(quote(part, safe="") for part in combination))


# ---- Reading the store -------------------------------------------------------


def _vector(graph: Graph, node, properties) -> Vector | None:
    values = [graph.value(node, p) for p in properties]
    return None if None in values else tuple(dec(v) for v in values)


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    """The well-formed requirements; the SHACL shapes report the others."""
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for iri in graph.objects(axis, CP.hasRequirement):
            if (iri, RDF.type, CP.GoalAssignmentRequirement) not in graph:
                continue
            regions = []
            for node in graph.objects(iri, CP.hasGoalRegion):
                bounds = _vector(graph, node, (CP.regionXMin, CP.regionXMax, CP.regionYMin, CP.regionYMax))
                if bounds is not None:
                    regions.append(Region(node, str(graph.value(node, CP.name)), *bounds))
            name, tolerance, minimum = (graph.value(iri, p) for p in (CP.objectName, CP.colorTolerance, CP.minEpisodesPerCombination))
            distance = graph.value(iri, CP.maxFinalDistance)
            goals = sorted(str(g) for g in graph.objects(iri, CP.goalObjectName))
            if None in (name, tolerance, minimum) or not goals or not regions:
                continue
            regions.sort(key=lambda r: (r.x0, r.y0, r.name))
            result.append(
                Requirement(iri, str(name), goals, regions, dec(tolerance), int(minimum), None if distance is None else dec(distance))
            )
    return sorted(result, key=lambda r: r.object_name)


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {name for r in requirements(graph, dataset) for name in (r.object_name, *r.goals)}


def read_scene(graph: Graph, owner: URIRef) -> Scene:
    """The recorded colors and positions of one episode or run."""
    scene = Scene({}, {}, {})
    for node in graph.objects(owner, CP.hasObjectColor):
        color = _vector(graph, node, (CP.colorR, CP.colorG, CP.colorB))
        if color is not None:
            scene.colors[str(graph.value(node, CP.name))] = color
    for obj in graph.objects(owner, CP.hasTaskObject):
        name = str(graph.value(obj, CP.name))
        for prop, positions in ((CP.hasPosition, scene.start), (CP.hasFinalPosition, scene.end)):
            node = graph.value(obj, prop)
            position = None if node is None else _vector(graph, node, (CP.positionX, CP.positionY, CP.positionZ))
            if position is not None:
                positions[name] = position
    return scene


def episode_scenes(graph: Graph, dataset: URIRef) -> dict[int, Scene]:
    scenes = {int(graph.value(e, CP["index"])): read_scene(graph, e) for e in graph.objects(dataset, CP.hasEpisode)}
    return dict(sorted(scenes.items()))


def missing_ends(graph: Graph, dataset: URIRef) -> list[str]:
    """Objects whose end the spec checks, but whose final positions the store does not have at all: a store from before this axis."""
    scenes = episode_scenes(graph, dataset).values()
    names = {name for r in requirements(graph, dataset) if r.max_final_distance is not None for name in (r.object_name, *r.goals)}
    colored = {name for s in scenes for name in s.colors}
    return sorted(names - {name for s in scenes for name in s.end}) if names <= colored else []


NO_ENDS = "The store has no final position of '{}', which cp:maxFinalDistance needs; run ingest again"


# ---- Dataset check -----------------------------------------------------------


@dataclass
class GoalCoverage:
    req: Requirement
    episodes: dict[Combination, list[int]]
    """Episodes per combination, for every combination of the requirement."""
    no_goal: list[int] = field(default_factory=list)
    """No goal object has the object's color."""
    several_goals: list[int] = field(default_factory=list)
    wrong_end: list[int] = field(default_factory=list)
    """The object is not at its goal in the last frame."""
    outside: list[int] = field(default_factory=list)
    """The goal starts outside every region."""

    def count(self, combination: Combination) -> int:
        return len(self.episodes[combination])

    def covered(self, combination: Combination) -> bool:
        return self.count(combination) >= self.req.min_episodes

    @property
    def combinations_covered(self) -> int:
        return sum(self.covered(c) for c in self.episodes)

    @property
    def summary(self) -> str:
        return f"{self.combinations_covered}/{len(self.episodes)} combinations covered (>= {self.req.min_episodes} episodes each)"

    @property
    def end_note(self) -> str:
        if self.req.max_final_distance is None:
            return "the end of the episodes is not checked (no cp:maxFinalDistance)"
        checked = sum(map(len, self.episodes.values())) + len(self.wrong_end) + len(self.outside)
        return f"{checked - len(self.wrong_end)}/{checked} episodes end with '{self.req.object_name}' at its goal (within {_g(self.req.max_final_distance)} m)"


def goal_coverage(req: Requirement, scenes: dict[int, Scene]) -> GoalCoverage:
    table = GoalCoverage(req, {c: [] for c in req.combinations})
    for index, scene in scenes.items():
        if not req.recorded_in(scene):
            continue  # the SHACL dataset shape reports it
        goals = req.goals_of(scene)
        if len(goals) != 1:
            (table.several_goals if goals else table.no_goal).append(index)
        elif not req.ends_at(goals[0], scene):
            table.wrong_end.append(index)
        elif (region := req.region_of(goals[0], scene)) is None:
            table.outside.append(index)
        else:
            table.episodes[goals[0], region.name].append(index)
    return table


@dataclass
class GoalAssignmentCheck(AxisCheck):
    coverage: list[GoalCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for t in self.coverage:
            names = [r.name for r in t.req.regions]
            lines.append(f"[{t.req.object_name}] {t.summary}")
            lines.append(f"  {'goal':<20}" + "".join(f"{name:>10}" for name in names))
            for goal in t.req.goals:
                met = all(t.covered((goal, name)) for name in names)
                lines.append(f"  {goal:<20}" + "".join(f"{t.count((goal, name)):>10}" for name in names) + ("" if met else "  NOT met"))
            lines += [f"  {t.end_note}", ""]
        return lines

    def tables(self) -> list[ReportTable]:
        tables = []
        for t in self.coverage:
            names = [r.name for r in t.req.regions]
            rows = [
                [goal, *(str(t.count((goal, name))) for name in names), "met" if all(t.covered((goal, name)) for name in names) else "NOT met"]
                for goal in t.req.goals
            ]
            notes = [t.summary, t.end_note]
            tables.append(ReportTable(f"Goal Assignment: episodes per goal and region of '{t.req.object_name}'", ["Goal", *names, "Status"], rows, notes))
        return tables


def check_goal_assignment(graph: Graph, dataset: URIRef, axis: str) -> GoalAssignmentCheck:
    """Episodes per combination; Violations for combinations below the minimum, episodes without a goal and episodes that end elsewhere."""
    result = GoalAssignmentCheck(axis)
    if missing_ends(graph, dataset):
        return result  # an error of the store, reported by dataset_errors; every episode would seem to end at the wrong place
    scenes = episode_scenes(graph, dataset)
    for req in requirements(graph, dataset):
        table = goal_coverage(req, scenes)
        result.coverage.append(table)
        regions = {r.name: r.iri for r in req.regions}
        for combination, episodes in table.episodes.items():
            node = req.combination_iri(combination)
            for p, o in (
                (RDF.type, CP.GoalCombination), (CP.ofRequirement, req.iri), (CP.goalObjectName, Literal(combination[0])),
                (CP.inGoalRegion, regions[combination[1]]), (CP.episodeCount, index_literal(len(episodes))),
            ):
                result.derived.add((node, p, o))
            for index in episodes:
                result.derived.add((node, CP.combinationEpisode, URIRef(f"{dataset}/episode/{index}")))
            if not table.covered(combination):
                result.findings.append(
                    Finding(
                        "Violation",
                        f"'{req.object_name}' with goal '{combination[0]}' in region '{combination[1]}': {len(episodes)} episode(s); "
                        f"needs at least {req.min_episodes}",
                        [str(node)],
                        axis,
                    )
                )
        for severity, episodes, text in (
            ("Violation", table.no_goal, f"have no goal object of its color (colorTolerance {_g(req.tolerance)}); they do not count"),
            ("Violation", table.several_goals, f"have more than one goal object of its color (colorTolerance {_g(req.tolerance)}); they do not count"),
            ("Violation", table.wrong_end, f"do not end with it at its goal (within {_g(req.max_final_distance)} m); they do not count"),
            ("Warning", table.outside, "have its goal outside every region; they do not count"),
        ):
            if episodes:
                nodes = [f"{dataset}/episode/{index}" for index in episodes]
                result.findings.append(Finding(severity, f"'{req.object_name}': {len(episodes)} episode(s) {text}", nodes, axis))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class GoalRunGroup:
    episodes: int = 0
    covered: bool = False
    runs: int = 0
    successes: int = 0


@dataclass
class GoalComparison:
    req: Requirement
    groups: dict[Combination, GoalRunGroup]
    """Dataset episodes and runs per combination, for every combination of the requirement."""
    other: GoalRunGroup = field(default_factory=GoalRunGroup)
    """Runs without a combination: no single goal, or a goal outside every region."""

    @property
    def _all(self) -> list[GoalRunGroup]:
        return [*self.groups.values(), self.other]

    @property
    def runs(self) -> int:
        return sum(g.runs for g in self._all)

    @property
    def runs_covered(self) -> int:
        return sum(g.runs for g in self._all if g.covered)

    @property
    def successes_covered(self) -> int:
        return sum(g.successes for g in self._all if g.covered)

    @property
    def successes_not_covered(self) -> int:
        return sum(g.successes for g in self._all if not g.covered)

    def summary(self) -> list[str]:
        lines = [
            f"covered: {self.runs_covered}/{self.runs} runs ({pct(self.runs_covered, self.runs)})",
            f"success: {rate(self.successes_covered, self.runs_covered)} covered vs "
            f"{rate(self.successes_not_covered, self.runs - self.runs_covered)} not covered",
        ]
        if self.other.runs:
            lines.insert(0, f"{self.other.runs} run(s) have no single goal object of the color of '{self.req.object_name}', or it is outside every region")
        return lines


@dataclass
class GoalAssignmentComparison(AxisComparison):
    objects: list[GoalComparison] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for o in self.objects:
            lines.append(f"[{o.req.object_name}] >= {o.req.min_episodes} episodes per combination of goal and region")
            lines.append(f"  {'goal':<20}{'region':<12}{'episodes':>8}{'success':>10}")
            for (goal, region), g in o.groups.items():
                lines.append(f"  {goal:<20}{region:<12}{g.episodes:>8}{rate(g.successes, g.runs):>10}" + ("" if g.covered else "  uncovered"))
            lines += [f"  {line}" for line in o.summary()] + [""]
        return lines

    def tables(self) -> list[ReportTable]:
        tables = []
        for o in self.objects:
            rows = [
                [goal, region, str(g.episodes), rate(g.successes, g.runs), pct(g.successes, g.runs), "ok" if g.covered else "uncovered"]
                for (goal, region), g in o.groups.items()
            ]
            columns = ["Goal", "Region", f"Episodes (needs {o.req.min_episodes})", "Success", "Rate", "Status"]
            tables.append(ReportTable(f"Goal Assignment: rollout runs per goal and region of '{o.req.object_name}'", columns, rows, o.summary()))
        return tables

    def hint_lines(self) -> list[str]:
        lines = []
        for o in self.objects:
            missing = [(c, g) for c, g in o.groups.items() if g.runs and not g.covered]
            for (goal, region), g in sorted(missing, key=lambda item: (item[1].successes - item[1].runs, item[0])):
                lines.append(
                    f"  {o.req.object_name}: record more episodes with goal {goal} in region {region} "
                    f"(has {g.episodes}, needs {o.req.min_episodes}; {g.runs} run(s), {g.runs - g.successes} failed)"
                )
            if o.other.runs:
                lines.append(f"  {o.req.object_name}: {o.other.runs} run(s) without a combination; widen the regions or correct the color tolerance in the spec")
        return (["Goal assignment: what to record or correct:", *lines, ""]) if lines else []


def compare_goal_assignment(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> GoalAssignmentComparison:
    result = GoalAssignmentComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no valid goal assignment requirement; nothing to compare")
        return result
    if missing := missing_ends(graph, dataset):
        result.errors += [NO_ENDS.format(name) for name in missing]
        return result
    episodes = episode_scenes(graph, dataset)
    runs: dict[int, tuple[URIRef, bool, Scene]] = {}
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status in ("succeeded", "failed"):
            runs[int(graph.value(run, CP["index"]))] = (run, status == "succeeded", read_scene(graph, run))
    result.run_covered = {index: True for index in sorted(runs)}
    for req in reqs:
        table = goal_coverage(req, episodes)
        judged = GoalComparison(req, {c: GoalRunGroup(table.count(c), table.covered(c)) for c in req.combinations})
        for index, (run, succeeded, scene) in sorted(runs.items()):
            goals = req.goals_of(scene)
            region = req.region_of(goals[0], scene) if len(goals) == 1 else None
            combination = None if region is None else (goals[0], region.name)
            group = judged.other if combination is None else judged.groups[combination]
            group.runs += 1
            group.successes += succeeded
            if not group.covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/goal_assignment/{index}/{req.iri.rsplit('/', 1)[-1]}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in (
                (RDF.type, CP.GoalAssignmentPlacement), (CP.ofRun, run), (CP.ofRequirement, req.iri), (CP.covered, Literal(group.covered)),
            ):
                result.derived.add((placement, p, o))
            if combination is not None:
                result.derived.add((placement, CP.inGoalCombination, req.combination_iri(combination)))
        result.objects.append(judged)
        uncovered = {c: g for c, g in judged.groups.items() if g.runs and not g.covered}
        for groups, nodes, text in (
            (uncovered.values(), [f"{req.object_name}/{goal}/{region}" for goal, region in uncovered],
             "have a combination of goal and region that the dataset does not cover"),
            ([judged.other], ["other"], "have no combination: no single goal object of its color, or a goal outside every region"),
        ):
            if number := sum(g.runs for g in groups):
                failed = number - sum(g.successes for g in groups)
                result.findings.append(Finding("Warning", f"'{req.object_name}': {number} run(s) {text} ({failed} failed)", nodes, axis))
    return result


def _g(value: Decimal | None) -> str:
    return "" if value is None else f"{float(value):g}"
