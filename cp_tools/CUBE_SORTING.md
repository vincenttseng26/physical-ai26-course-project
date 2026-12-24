# Cube Sorting (Advanced Level)

A self-defined task: one cube (red, green or blue) lies in front of the robot, and behind it three platforms of these
colors. The robot has to put the cube on the platform of its own color. Which slot (left, middle, right) holds which
platform changes between episodes, so the policy has to compare colors; a position alone does not tell where to go.

## Question

A *combination* is (color of the cube, slot of the platform of that color): 9 in total. If every color and every slot is
in the recording, but not every combination, does a policy still solve the missing ones? And can the data verification
see the gap before training?

| Dataset | Recorded combinations | Episodes |
|---|---|---|
| D1 | 3: every color has one slot | 180 (60 each) |
| D2 | 6: every color has two slots, every slot two colors | 180 (30 each) |
| D3 | 9: all | 180 (20 each) |

The datasets have the same size, so the number of episodes cannot explain a difference.

## Task

| | |
|---|---|
| Success | cube within 4 cm of the center of the platform of its color, standing on it (height ±5 mm), both fingers opened to at least 3 cm, slower than 2 cm/s |
| Episode length | 20 s |
| Cube | 4.5 cm, start position ±9 cm (x) and ±4.5 cm (y) in recordings, ±8 and ±4 cm in the evaluation |
| Platforms | 10 cm x 10 cm x 1 cm, 17 cm apart, each moved by up to ±1.2 cm (evaluation ±1.0 cm) |
| Light | as in Cup Stacking: 2300-8200 and 2900-6600 K (evaluation 2500-8000 and 3000-6500 K) |
| Cameras | wrist as before; the front camera now looks down from beside the arm, because in the old view the platforms hide each other |

## Protocol

- Recording: `CubeSortingStateMachine`, the controller of Cup Stacking iteration 4 with new objects (it displaces the hand
  before the grasp and records the correction). Seeds 101 (D1), 102 (D2), 103 (D3).
- Training: ACT with the settings of the Entry Level (100,000 steps, batch size 8), seeds 1000, 1001 and 1002 for every
  dataset. Only the last checkpoint is evaluated.
- Evaluation: `eval/cube_sorting_eval.py`, seed 42, 180 episodes, 20 of each combination. Episode i has the same start for
  every policy.

## Expectations, written down on 2026-12-24 before any recording for these datasets

1. D1: at least 80 % on its 3 recorded combinations and at most 10 % on the 6 missing ones. Most of these failures put
   the cube on a wrong platform.
2. D2: on its 3 missing combinations, every policy is at least 20 points worse than on its 6 recorded ones.
3. D3: at least 80 % over all 9 combinations with every policy.
4. The three axes provided by the course accept all three datasets; a check of the combinations rejects D1 and D2.

How the fourth one is tested, also fixed before the recordings: with the specs in `my_specs/cube_sorting/`, whose files give
the reasons for their values. The combinations are checked by the axis [Goal Assignment](../docs/goal_assignment.md), which
this project adds to the verification tools. The provided axis Object Properties is applied to the platforms only. It
demands that an object has the same color in every episode, so for the cube it would reject all three datasets.

Rule, as in the Entry Level: one dataset is better than another only if each of its three policies succeeds in more
episodes than each of the other's. If two datasets were equally good, this would happen for a given one in 1 of 20 cases.
