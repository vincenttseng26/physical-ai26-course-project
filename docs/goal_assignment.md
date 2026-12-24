# Goal Assignment: Which Object Goes Where

This guide describes the Goal Assignment check of the data verification: which
goal an object belongs to in every episode, where that goal stands, and whether
the episode ends there. It was added in this project for the self-defined task
Cube Sorting ([Data Verification §1](data_verification.md#1-the-three-generalization-axes)).
The workflow, the store and the commands are described in
[Data Verification](data_verification.md); this guide covers only what is
specific to this check.

Every section starts with one of two labels: **Required** (something to do or
follow) or **Background** (explanation without work items).

## 1. What the check does and why

**Background**

In some tasks the color of an object decides where it has to go. In Cube
Sorting a red cube belongs on the red platform, and the red platform stands in
another slot in every episode. The robot has to do two things: find the goal by
its color, and move to wherever it stands.

The three checks of the course look at one object, or the light, at a time, and
[Relative Position](relative_position.md) at the offset between two objects. None
of them compares the color of an object with the place of its goal. A dataset can
contain cubes of every color and every platform in every slot, and pass them all,
while red cubes are only ever carried to the left. A policy trained on it can
learn "red means left" and never look at the platforms.

Missing combinations can leave a trace in the other checks, for example when a
whole arrangement of the platforms never occurs. Relative Position then finds an
empty cell, but it does not say which combination is missing, and it accepts a
dataset in which every arrangement occurs and some combinations do not.

The check answers two questions:

1. **Which combinations of goal and place does the dataset show?** The goal of an
   episode is the goal object that has the color of the object at the first
   frame. A combination is the goal and the region it starts in. Every
   combination needs a minimum number of episodes.
2. **Does every episode end at the goal?** An episode in which the object is put
   somewhere else teaches the wrong behavior.

| | Name in the repository |
|---|---|
| STAR-Gen axis | None. By the paper's definitions the change is visual (the image changes) and behavioral (the right action changes), but no axis in its table is that change: V-OBJ covers object colors "that do not affect behavior", VB-POSE covers positions |
| Axis class | `cp:GoalAssignmentAxis` |
| Requirement class | `cp:GoalAssignmentRequirement` |
| Verifier name in reports | `goal_assignment` |
| Shipped spec | `specs/cube_sorting/goal_assignment.ttl` (the other tasks have no object whose color changes) |
| Dataset columns | `object_color.<name>`, `object_position.<name>` of the object and all its goals (first and last frame) |
| Rollout log factors | `object_color`, `object_position` |

The recorder writes `object_color.<name>` for every object listed in the task's
`object_references`. The rollout log has `object_color` only for tasks with
`log_object_colors = True` in their configuration.

## 2. Write the specification

**Required**

Copy `specs/cube_sorting/goal_assignment.ttl` into `my_specs/` and fill in every
`TODO`. The file has one requirement block per object, followed by its regions:

| Field | Meaning | Type |
|---|---|---|
| `cp:objectName` | The object whose color decides the goal | Text in quotes |
| `cp:goalObjectName` | The objects that can be the goal, separated by commas; at least two | Text in quotes |
| `cp:hasGoalRegion` | The regions a goal can start in; each is a `cp:GoalRegion` block | Links |
| `cp:colorTolerance` | Two objects have the same color when no channel (red, green, blue) differs by more than this | Number ≥ 0, **no quotes** |
| `cp:maxFinalDistance` | Optional. Largest distance in the table plane between the object and its goal in the last frame | Number > 0, metres |
| `cp:minEpisodesPerCombination` | Episodes needed in each combination | Whole number ≥ 1 |
| `cp:name` of a region | Its name in the report, such as `left` | Text in quotes |
| `cp:regionXMin`, `cp:regionXMax`, `cp:regionYMin`, `cp:regionYMax` | The region, a rectangle in the table plane | Numbers, metres |

### 2.1 Choosing the values

**Regions.** One region per place a goal can stand in, large enough for the
random offsets of the reset. Regions must not overlap. A goal outside every
region is reported and counts for no combination.

**Color tolerance.** Larger than the noise of the recorded colors (they are
stored as float32) and smaller than the difference between two goals. If a
tolerance lets two goals match, the check reports it.

**Minimum.** Divide the number of episodes by the number of combinations and
stay below that. Cube Sorting has 9 combinations: 180 episodes give 20 each, and
our spec asks for 15.

**Final distance.** The success criterion of the task is a good value. In Cube
Sorting that is 4 cm.

The filled spec of this project, with the reasons for its values, is
[my_specs/cube_sorting/goal_assignment.ttl](../my_specs/cube_sorting/goal_assignment.ttl).

## 3. Read the report

**Required**

```bash
uv run python scripts/store.py verify --store stores/<repo_name> \
    --spec my_specs/cube_sorting/goal_assignment.ttl
```

| Argument | Meaning |
|---|---|
| `--store` | Store folder of the dataset, `stores/<repo_name>` |
| `--spec` | The filled spec to check |

- **Table**: one row per goal, one column per region, episodes in each
  combination. A row with a combination below the minimum is marked `NOT met`.
  The line below it says how many episodes end with the object at its goal, or
  that the spec has no `cp:maxFinalDistance` and the end is not checked.
- **Figure** `goal_assignment__<object>_goal.png`: the same table as a picture.
  Pink cells are below the minimum, green ones meet it.
- **VIOLATION**: one line per combination below the minimum, and one line each
  for episodes without a goal of the right color, with more than one, or with
  the object somewhere else at the end. Those episodes count for no combination.

The combinations are stored as `cp:GoalCombination` nodes with their episodes, so
they can be queried
([Data Verification §6](data_verification.md#6-query-the-store)):

```bash
uv run python scripts/store.py query --store stores/<repo_name> --query-text \
  'SELECT ?goal ?region ?n WHERE { ?c a cp:GoalCombination ; cp:goalObjectName ?goal ; cp:inGoalRegion ?r ; cp:episodeCount ?n . ?r cp:name ?region } ORDER BY ?goal ?region'
```

## 4. Compare with a rollout

**Required**

`compare` puts every finished run into its combination
([Data Verification §5](data_verification.md#5-compare-the-dataset-with-a-rollout)).
A run is **covered** when its combination has at least
`minEpisodesPerCombination` dataset episodes. The report lists the success rate
of every combination, and the hints name the combinations to record next, the
one with the most failed runs first. The figure in `figures/compare/` shows the
dataset episodes and the success rate of the runs side by side.

The end of a run is not checked here: the log has the start of a run and whether
it succeeded, but not where the object ended up.

## 5. Messages

**Background**

The common messages are in
[Data Verification §8](data_verification.md#8-troubleshooting).

| Severity | Message | Cause | Fix |
|---|---|---|---|
| Error | `Dataset has no 'object_color.<name>' column, which the spec requires (recorded: …)` | The task does not list the object in `object_references` | Add it to the task configuration and record again |
| Error | `Spec still has TODO values: …`, `… must be a number without quotes`, `… must be at least 1` | Unfilled or wrong values | Correct the spec |
| Error | `…: regions 'a' and 'b' overlap`, `…: two regions are named 'a'`, `…: needs at least two goalObjectName values` | The regions or goals cannot tell the combinations apart | Correct the spec |
| Error | `The store has no final position of '<name>', …` | The store was made before this axis existed | Run `ingest` again |
| Violation | `'<object>' with goal '<goal>' in region '<region>': N episode(s); needs at least M` | Too few episodes with that combination | Record more of them |
| Violation | `'<object>': N episode(s) do not end with it at its goal (within D m); …` | The object was put on another goal, dropped, or moved again after it was placed | Look at the episodes and remove them; correct the controller |
| Violation | `'<object>': N episode(s) have no goal object of its color …` | The object has a color that none of its goals has, or the tolerance is too small | Correct the task or the tolerance |
| Violation | `'<object>': N episode(s) have more than one goal object of its color …` | The tolerance is larger than the difference between two goals | Use a smaller tolerance |
| Warning | `'<object>': N episode(s) have its goal outside every region; …` | The goal can start outside the regions | Widen the regions |
| Warning (compare) | `'<object>': N run(s) have a combination of goal and region that the dataset does not cover (F failed)` | Runs in combinations below the minimum | See the hints in the report |
| Warning (compare) | `'<object>': N run(s) have no combination: …` | The run's goal stands outside every region, or no single goal has the color of the object | Widen the regions or correct the tolerance |
| Error (compare) | `Finished run N has no color for '<name>', …` | The task does not log the colors | Set `log_object_colors = True` in the task configuration and evaluate again |

## 6. What the check does not cover

**Background**

- **Color only.** The goal is found by color. A task in which shape or a printed
  symbol decides needs another rule in `Requirement.goals_of` (`coverage.py`).
- **The goal's place only.** Where the other goals stand is not counted, although
  the robot may have to avoid them. [Object Poses](object_pose.md) checks every
  object on its own, and [Relative Position](relative_position.md) pairs.
- **The end, not the way.** An episode that ends at the goal can still contain a
  poor grasp or a detour.

Good coverage raises the chance that a policy handles a combination; it does not
guarantee it.

## 7. How it works

**Background**

| File | Content |
|---|---|
| `axes/goal_assignment/ontology.ttl` | The axis, its requirement and regions, `cp:FinalPosition`, `cp:GoalCombination`, `cp:GoalAssignmentPlacement` |
| `axes/goal_assignment/shapes.ttl` | SHACL rules: every episode has the color and position of every named object; the spec is well-formed |
| `axes/goal_assignment/rollout_shapes.ttl` | The same for every finished run of a rollout |
| `axes/goal_assignment/coverage.py` | Goal and region of every episode and run, counts, end of the episodes, tables and hints |
| `tests/test_goal_assignment.py` | Tests on small synthetic datasets, without the simulator |

```text
GoalAssignmentAxis
└─ hasRequirement ▶ GoalAssignmentRequirement (objectName, goalObjectName ×n, colorTolerance, maxFinalDistance, minEpisodesPerCombination)
   ├─ hasGoalRegion ▶ GoalRegion (name, regionXMin, regionXMax, regionYMin, regionYMax)
   └┄ ofRequirement ◀ GoalCombination (goalObjectName, episodeCount)     (verify)
         ├┄ inGoalRegion ▶ GoalRegion
         └┄ combinationEpisode ▶ Episode

Episode ─ hasObjectColor ▶ ObjectColor (name, colorR, colorG, colorB)
        └ hasTaskObject ▶ TaskObject (name) ─ hasPosition ▶ Position
                                            └ hasFinalPosition ▶ FinalPosition

Comparison ┄ hasPlacement ▶ GoalAssignmentPlacement (covered) ┄ ofRun ▶ Run, inGoalCombination ▶ GoalCombination     (compare)
```

`ingest` reads the last frame of every episode in addition to the first one, in
datasets that record colors. A store made before this axis existed has no final
positions; run `ingest` again.
