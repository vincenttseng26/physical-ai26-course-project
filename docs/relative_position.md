# Relative Position: Two Objects Together

This guide describes the Relative Position check of the data verification:
where one object starts *relative to another one* in the dataset, measured
against a requirement written in a spec. It was added to the three checks of
the course repository in this project
([Data Verification §1](data_verification.md#1-the-three-generalization-axes)).
The workflow, the store and the commands are described in
[Data Verification](data_verification.md); this guide covers only what is
specific to this check.

Every section starts with one of two labels: **Required** (something to do or
follow) or **Background** (explanation without work items).

## 1. What the check does and why

**Background**

The [Object Poses](object_pose.md) check looks at each object on its own. In
tasks with two objects, the robot's motion depends on both: in Cup Stacking it
has to reach the blue cup without touching the pink one, and then carry it to
the pink one. A dataset can have enough episodes for every position of the blue
cup and for every position of the pink cup, and still have almost none in which
the pink cup stands, say, between the robot and the blue cup.

The check answers one question: **for which relative positions of the two
objects does the dataset actually have episodes?** It takes the offset

```text
dx = x of the object − x of the reference object
dy = y of the object − y of the reference object
```

at the first frame of every episode, splits a range of dx and dy into a grid,
and reports the cells with fewer episodes than a minimum. It works like the
object-position grid, with the offset in place of the position.

| | Name in the repository |
|---|---|
| STAR-Gen axis | Object Poses, VB-POSE (visual and behavioral); not a factor of its own in STAR-Gen |
| Axis class | `cp:RelativePositionAxis` |
| Requirement class | `cp:RelativePositionRequirement` |
| Verifier name in reports | `relative_position` |
| Shipped spec | `specs/<task>/relative_position.ttl` |
| Dataset columns | `object_position.<name>` of both objects (no column of its own) |
| Rollout log factor | `object_position` |

Because it only uses positions that are recorded anyway, it also works for
datasets, stores and rollout logs made before the check existed.

## 2. Write the specification

**Required**

Copy `specs/<task>/relative_position.ttl` into `my_specs/` and fill in every
`TODO`. The file has one block per pair of objects:

| Field | Meaning | Type |
|---|---|---|
| `cp:objectName`, `cp:referenceObjectName` | The two objects; offset = object − reference object. Both must match an `object_position.<name>` column | Text in quotes |
| `cp:offsetXMin`, `cp:offsetXMax` | Range of dx in metres | Number, **no quotes**; may be negative (`-0.15`) |
| `cp:offsetYMin`, `cp:offsetYMax` | Range of dy in metres | Number, no quotes |
| `cp:numBinsOffsetX`, `cp:numBinsOffsetY` | Number of cells along dx (columns `i`, from `offsetXMin`) and dy (rows `j`, from `offsetYMin`) | Whole number ≥ 1 |
| `cp:minSeparation` | Optional. Cells whose centre is closer to the reference object than this distance are *optional* | Number ≥ 0 |
| `cp:minEpisodesPerCell` | Episodes needed in each required cell | Whole number ≥ 1 |

### 2.1 Choosing the values

**Ranges.** When a reset moves both objects by up to ±r, the offset changes by
up to ±2r, but the extremes are rare: the offset of two uniform positions has a
triangular distribution that falls to zero at ±2r. In Cup Stacking (r = 10 cm,
default positions 20 cm apart in x) the offset lies in dx 0–0.40 m and
dy −0.20–0.20 m. The range dx 0.05–0.35 m, dy −0.15–0.15 m leaves out the rare
ends and still contains 89 % of the starts of the public evaluation.

**Minimum separation.** The tasks draw the positions again when two objects
would start closer than `min_distance` (0.11 m in Cup Stacking). Cells that
lie mostly inside this circle can hardly be filled. Set `cp:minSeparation` to
the task's `min_distance`: such cells are still counted and shown (grey in the
figure), but do not have to reach the minimum. Rollout runs are judged by the
same rule in every cell.

**Bins and minimum.** With random starts the corner cells fill slowest. For the
4 × 4 grid above, 200 random episodes give about 20 episodes in a central cell
and between 5 and 6 in a corner cell.

## 3. Read the report

**Required**

```bash
uv run python scripts/store.py verify --store stores/<repo_name> \
    --spec my_specs/relative_position.ttl
```

| Argument | Meaning |
|---|---|
| `--store` | Store folder of the dataset, `stores/<repo_name>` |
| `--spec` | The filled spec to check |

Example output, for the second Cup Stacking dataset of this project. Each cup on
its own is almost fully covered (30 of the 32 cells of our Object Poses spec),
but two relative positions are rare:

```
Store   : stores/<repo_name>
Spec    : relative_position  (/home/<user>/<repo>/my_specs/relative_position.ttl)
Episodes: 135

[pink_cup from blue_cup] dx=0.05..0.35  dy=-0.15..0.15 m  covered 12/14 cells (>= 6 each)
  2 cell(s) are optional: their centre is closer than 0.11 m to the reference object

VIOLATION 'pink_cup from blue_cup' cell (i=0, j=0) dx=[0.05, 0.125] dy=[-0.15, -0.075] m has 2 episode(s); needs at least 6  [spec/relative_position/pink_cup_from_blue_cup_requirement/cell/0]
VIOLATION 'pink_cup from blue_cup' cell (i=0, j=3) dx=[0.05, 0.125] dy=[0.075, 0.15] m has 4 episode(s); needs at least 6  [spec/relative_position/pink_cup_from_blue_cup_requirement/cell/12]
WARNING   'pink_cup from blue_cup': 20 episode(s) start with the offset outside the required ranges; they do not count toward coverage  [episode/0, episode/1, episode/5 (+17 more)]

RESULT: coverage spec NOT met
```

- **Figure** `relative_position__pink_cup_from_blue_cup.png`: episodes per
  cell, dx on the x axis and dy on the y axis. Pink cells are below the
  minimum, green ones meet it, grey ones are optional and below it.
- **VIOLATION**: one line per required cell below the minimum. These are the
  relative positions to record next. The node name at the end is the cell's
  row-major index `k = j × numBinsOffsetX + i`.
- **WARNING**: episodes outside the ranges. They are allowed, but count for no
  cell.

The cells are stored as `cp:RelativePositionCell` nodes with `cp:episodeCount`
and `cp:cellRequired`, so they can be queried
([Data Verification §6](data_verification.md#6-query-the-store)):

```bash
uv run python scripts/store.py query --store stores/<repo_name> --query-text \
  'SELECT ?i ?j ?n ?required WHERE { ?c a cp:RelativePositionCell ; cp:cellI ?i ; cp:cellJ ?j ; cp:episodeCount ?n ; cp:cellRequired ?required } ORDER BY ?j ?i'
```

## 4. Compare with a rollout

**Required**

`compare` places every finished run into a cell by the offset it started with
([Data Verification §5](data_verification.md#5-compare-the-dataset-with-a-rollout)).
A run is **covered** when its cell has at least `minEpisodesPerCell` dataset
episodes; a run outside the ranges is never covered.

The figure in `figures/compare/` shows the dataset episodes per cell next to
the success rate of the runs in each cell.

Example output, for the same dataset and 100 rollouts of the policy trained on
it:

```
Store   : stores/<repo_name>
Spec    : relative_position
Rollout : rollout  (eval/cup_stacking_eval.py, seed 42)
Runs    : 100 finished, 77 succeeded

[pink_cup from blue_cup] dx=0.05..0.35  dy=-0.15..0.15 m, 4x4 cells, >= 6 episodes each
  10 run(s) started with the offset outside your ranges
  covered: 82/100 runs (82%)
  success: 67/82 covered vs 10/18 not covered

Relative position: where to record more episodes:
  pink_cup from blue_cup: record more episodes with dx 0.05..0.125 and dy -0.15..-0.075 m (has 2, needs 6; 6 run(s), 6 failed)
  pink_cup from blue_cup: record more episodes with dx 0.05..0.125 and dy 0..0.075 m (has 2, needs 6; 2 run(s), 0 failed)
  pink_cup from blue_cup: 10 run(s) started outside your ranges (2 failed); widen the ranges in the spec, and the object positions in the task if it never places the objects that way
```

**A lower success rate outside the coverage does not prove that missing data
is the cause.** This example looks clear (82 % against 56 %), but the whole
difference comes from the first 37 runs, on which we had chosen the minimum.
In the other 63 runs the success rate was 78 % on both sides. Before you record
more data because of such a difference, check it on runs that you did not use to
choose the spec, and look at how the failed runs failed.

## 5. Messages

**Background**

The common messages are in
[Data Verification §8](data_verification.md#8-troubleshooting).

| Severity | Message | Cause | Fix |
|---|---|---|---|
| Error | `Dataset has no 'object_position.<name>' column, which the spec requires (recorded: …)` | The spec names an object the dataset did not record | Fix the name |
| Error | `Spec still has TODO values: …`, `… must be a number without quotes`, `… must be < …`, `… must be at least 1` | Unfilled or wrong values | Correct the spec |
| Error | `…: objectName and referenceObjectName must be two different objects` | The same name twice | Name two objects |
| Violation | `'<object> from <reference>' cell (i=…, j=…) dx=[…] dy=[…] m has N episode(s); needs at least M` | Too few episodes with that relative position | Record more episodes there |
| Violation | `Episode N has no initial position for '<name>', which a relative position requirement names` | That episode has no position for the object | Inspect the episode; record it again |
| Violation | `More than one relative position requirement for '<object>' from '<reference>'; …` | Two blocks for one pair | Keep one |
| Warning | `'<object> from <reference>': N episode(s) start with the offset outside the required ranges; …` | Expected when the ranges leave out the rare ends | Widen the ranges if those offsets matter |
| Warning (compare) | `'<object> from <reference>': N run(s) started with a relative position the dataset does not cover (F failed)` | Runs in cells below the minimum, or outside the ranges | See the hints in the report |

## 6. What the check does not cover

**Background**

- **Pairs only.** Three or more objects are checked two at a time.
- **The offset only.** Two episodes with the same offset count as the same
  arrangement, wherever the pair stands on the table. Use it together with
  [Object Poses](object_pose.md), which checks the places.
- **No orientation**, and only the first frame, as in the Object Poses check.

Good coverage raises the chance that a policy handles a new arrangement; it
does not guarantee it.
