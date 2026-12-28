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

The datasets have the same size, so the total number of episodes cannot explain a difference. A recorded combination has 60, 30
or 20 episodes.

## Task

| | |
|---|---|
| Success | cube within 4 cm of the center of the platform of its color, standing on it (height ±5 mm), both fingers opened to at least 3 cm, slower than 2 cm/s |
| Episode length | 20 s |
| Cube | 4.5 cm, start position ±9 cm (x) and ±4.5 cm (y) in recordings, ±8 and ±4 cm in the evaluation |
| Platforms | 10 cm x 10 cm x 1 cm, 17 cm apart, each moved by up to ±1.2 cm (evaluation ±1.0 cm) |
| Light | as in Cup Stacking: 2300-8200 and 2900-6600 K (evaluation 2500-8000 and 3000-6500 K) |
| Cameras | wrist as before; the front camera now looks down from beside the arm. In the old view the platforms lie behind each other and are only 8 to 13 pixels high, and a cube on one of them hides up to half of the next |

## Protocol

- Recording: `CubeSortingStateMachine`, the controller of Cup Stacking iteration 4 with new objects (it displaces the hand
  before the grasp and records the correction). Seed 101 for all three, so that attempt *i* has the same cube position, offsets
  of the platforms, light, turn of the gripper and displacements in D1, D2 and D3, and only the combination differs. (Until a
  review on 2026-12-24, before any recording for these datasets, this plan had the seeds 101, 102 and 103.)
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

How the fourth one is tested, also fixed before the recordings: with the first four specs in `my_specs/cube_sorting/` (step 2 below), whose files
give the reasons for their values. The combinations are checked by the axis [Goal Assignment](../docs/goal_assignment.md), which
this project adds to the verification tools. The provided axis Object Properties is applied to the platforms only. It
demands that an object has the same color in every episode, so for the cube it would reject all three datasets.

Rule, as in the Entry Level: one dataset is better than another only if each of its three policies succeeds in more
episodes than each of the other's. If two datasets were equally good, this would happen for a given one in 1 of 20 cases.

## Analysis, added on 2026-12-24 after a review of the plan

These additions were made before the recordings. The expectations and the rule above are unchanged.

- **Every policy.** The tool applies the first expectation like the second and the third: every policy has to meet it.
- **Planned comparisons.** D2 over D1, D3 over D1, D3 over D2. If all three datasets were equally good, at least one of these would
  hold in about 1 of 8 cases.
- **Same episodes.** Over all 180 episodes, a dataset with more combinations has an advantage, because the others are tested on
  combinations that they never saw. So the rule is also applied to fixed parts of the test, for every two datasets: the
  combinations that only one of them recorded, and those that both did. In the second part the smaller number of combinations has
  the advantage of more episodes each (60, 30 or 20).
- **Right platform.** A low success rate can come from a wrong choice or from a poor grasp. Of the cubes that reach a platform, we
  therefore report the share on the right one. A policy that only remembers the recorded slots of a color and never looks at the
  platforms would reach 100 % (D1), 50 % (D2) and 33 % (D3) on the recorded combinations and 0 % on the missing ones; a random platform
  is right in 33 %. Such a policy would also meet the second expectation, so that one says something about missing combinations
  only if D2 is clearly above 50 % on its recorded ones.
- **Arrangements.** Without some combinations, whole arrangements of the three platforms are missing as well: D1 shows 4 of the 6
  possible ones, D2 5, D3 all. This cannot be avoided: every balanced choice of 3 combinations leaves out two arrangements, and every
  balanced choice of 6 one. Of the evaluation episodes with a missing combination, 58 (D1) and 31 (D2) have an arrangement that the dataset
  shows, and 62 and 29 have one that it never shows. Both parts are reported, without an expectation.
- **Relative Position.** The spec [relative_position.ttl](../my_specs/cube_sorting/relative_position.ttl) checks the arrangements, with the
  axis that we added for Cup Stacking. It will reject D1 and D2 too, which follows from the plan of the combinations. It does not
  name the missing combinations, and it is not part of the fourth expectation.

### What follows from the results

Decided beforehand, so that the next step is not chosen to improve a number. The rows are checked from top to bottom, and the first
one that applies counts. A further run is reported as a follow-up.

| Result | Next step |
|---|---|
| Expectation 3 is not met: at least one policy of D3 is below 80 % | The complete dataset is not enough. Record 180 more attempts of all 9 combinations (seed 105), merge them with D3, train three times, evaluate |
| Every policy of D2 is less than 20 points worse on its missing combinations than on its recorded ones | No new data. The gap that the verification reports did not matter for this task, and we report that. The steps from D1 to D2 to D3 then show how coverage and success change |
| Everything else; as expected, the expectations 2 and 3 are met | Record what the verification asks for: 48 attempts, 16 of each missing combination (`HCIS-CubeSortingD2Missing-SingleArm-v0`, seed 104), and merge them with D2. Verify, train three times, evaluate. Does the extended D2 solve the 3 combinations better than D2, by the rule? |

D1, D2 and D3 are steps of increasing coverage at constant size: each fills combinations that the check reports as missing in the
one before. They were planned together, not one after the other.

## Results

### Recordings and verification (2026-12-24 and 25)

All 540 attempts ended with the cube on the platform of its color, so every dataset has 180 episodes. The audit passes for all three:

| | D1 | D2 | D3 |
|---|---|---|---|
| Episodes, frames | 180, 109,190 | 180, 108,327 | 180, 109,115 |
| Episodes per combination | 3 x 60 | 6 x 30 | 9 x 20 |
| Wrong platform, standstill | 0, 0 | 0, 0 | 0, 0 |
| Longest stop of the arm (60 frames are 1 s) | 11 frames | 13 frames | 13 frames |
| Arrangements of the platforms | 4 of 6 | 5 of 6 | 6 of 6 |
| Smallest number of episodes with a platform in one slot | 33 | 30 | 52 |

Up to the grasp, the joint positions and actions of attempt *i* are identical in the three datasets, so they differ only in what they were
planned to differ in.

| Spec | D1 | D2 | D3 |
|---|---|---|---|
| Object Poses | met | met | met |
| Image Augmentations | met | met | met |
| Object Properties (platforms) | met | met | met |
| **Goal Assignment** | **not met: 3/9 combinations** | **not met: 6/9** | met: 9/9 |
| Relative Position (addition) | not met: 9 of 12 cells | not met: 11 of 12 | met |

**Expectation 4 is met:** the three provided axes accept all three datasets, and Goal Assignment rejects D1 and D2. It names every missing
combination, for D2:

```
VIOLATION 'cube' with goal 'blue_platform' in region 'middle': 0 episode(s); needs at least 15
VIOLATION 'cube' with goal 'green_platform' in region 'left': 0 episode(s); needs at least 15
VIOLATION 'cube' with goal 'red_platform' in region 'right': 0 episode(s); needs at least 15
```

`Object Poses` and `Image Augmentations` also print warnings, for 37 and 17 episodes that start outside the area of the evaluation. This is
intended, because the recording goes a little beyond it. These episodes do not count toward the coverage.

### Policies

Nine policies, 180 episodes each, seed 42 (evaluated on 2026-12-25 and 26). Every evaluation ran the same episodes with the same code.

| Policy | Recorded combinations | Missing combinations | All |
|---|---|---|---|
| D1, seed 1000 | 57/60 = 95 % | 0/120 = 0 % | 57/180 = 32 % |
| D1, seed 1001 | 58/60 = 97 % | 0/120 = 0 % | 58/180 = 32 % |
| D1, seed 1002 | 56/60 = 93 % | 0/120 = 0 % | 56/180 = 31 % |
| D2, seed 1000 | 118/120 = 98 % | 3/60 = 5 % | 121/180 = 67 % |
| D2, seed 1001 | 111/120 = 93 % | 1/60 = 2 % | 112/180 = 62 % |
| D2, seed 1002 | 116/120 = 97 % | 5/60 = 8 % | 121/180 = 67 % |
| D3, seed 1000 | 162/180 = 90 % | – | 162/180 = 90 % |
| D3, seed 1001 | 159/180 = 88 % | – | 159/180 = 88 % |
| D3, seed 1002 | 172/180 = 96 % | – | 172/180 = 96 % |

**Expectations.** All of them are met, by every policy: (1) D1 reaches 93 to 97 % on its recorded and 0 % on its missing combinations, where
93 to 99 % of the failures end on a wrong platform; (2) D2 is 88 to 93 points worse on its missing than on its recorded combinations; (3) D3
reaches 88 to 96 %; (4) is the result of the verification above.

**Rule.** D3 is better than D2, D2 is better than D1, and D3 is better than D1: each policy of one dataset beats each of the other's.

How the episodes ended, three policies together:

| | Success | Wrong platform | Own platform, off-center | Dropped | Not grasped |
|---|---|---|---|---|---|
| D1, recorded | 171 of 180 | 2 | 1 | 3 | 3 |
| D1, missing | 0 of 360 | 344 | 0 | 16 | 0 |
| D2, recorded | 345 of 360 | 8 | 1 | 5 | 1 |
| D2, missing | 9 of 180 | 145 | 1 | 25 | 0 |
| D3, recorded | 493 of 540 | 35 | 1 | 9 | 2 |

- **D1** puts the cube where its color went in D1 and does not follow the platform: 342 of the 344 cubes on a wrong platform are in the
  slot that D1 has for their color. 15 of the 16 dropped cubes
  were let go too early on the way there and lie 7 to 11 cm from the center of that platform.
- **D2** picks the right one of the two slots that it has for a color; a policy that ignores the platforms would reach half. In the third
  slot it still fails. All 9 successes there are blue cubes with the blue platform in the middle, between the two slots that D2 has for blue.
- **D3** succeeds in all nine combinations, 47 to 59 times out of 60. What remains are mostly wrong choices: 30 of the 35 cubes on a wrong
  platform are on the middle one, whatever its color.
- **The training loss** does not tell the datasets apart: for every policy it is below 0.1 after 15,000 steps, its mean over the last 10,000
  steps is 0.033 to 0.034, and that is about 5 % less than over the 10,000 steps before.

The same episodes under two datasets (successes after seeds 1000, 1001, 1002):

| Combinations | Episodes | | | Better by the rule |
|---|---|---|---|---|
| recorded in D2, missing in D1 | 60 | D1: 0, 0, 0 | D2: 60, 56, 59 | D2 |
| recorded in D3, missing in D1 | 120 | D1: 0, 0, 0 | D3: 107, 107, 115 | D3 |
| recorded in D3, missing in D2 | 60 | D2: 3, 1, 5 | D3: 53, 52, 59 | D3 |
| recorded in D1 (60 each) and D2 (30 each) | 60 | D1: 57, 58, 56 | D2: 58, 55, 57 | neither |
| recorded in D1 (60 each) and D3 (20 each) | 60 | D1: 57, 58, 56 | D3: 55, 52, 57 | neither |
| recorded in D2 (30 each) and D3 (20 each) | 120 | D2: 118, 111, 116 | D3: 109, 107, 113 | neither |

What `store.py compare` says about these episodes:

| Spec | Dataset | Episodes that it covers, per policy | Success, covered | Success, not covered |
|---|---|---|---|---|
| Object Poses, Image Augmentations, Object Properties (each) | D1 | 180 of 180 | 57, 58, 56 of 180 | – |
| | D2 | 180 of 180 | 121, 112, 121 of 180 | – |
| | D3 | 180 of 180 | 162, 159, 172 of 180 | – |
| **Goal Assignment** | D1 | 60 of 180 | **57, 58, 56 of 60** | **0, 0, 0 of 120** |
| | D2 | 120 of 180 | **118, 111, 116 of 120** | **3, 1, 5 of 60** |
| | D3 | 180 of 180 | **162, 159, 172 of 180** | – |

**Next step.** The third row of [the table above](#what-follows-from-the-results) applies, see below.

### Follow-up: the extended D2 (2026-12-28)

D2 gets what its verification report asks for: 48 more attempts, 16 of each missing combination, recorded with seed 104. All 48 ended on the
platform of the cube's color, without a standstill. D2+ is D2 and these 48 episodes.

| | D2 | D2+ |
|---|---|---|
| Episodes, frames | 180, 108,327 | 228, 137,347 |
| Episodes per combination | 6 x 30, 3 x 0 | 6 x 30, 3 x 16 |
| Object Poses, Image Augmentations, Object Properties | met | met |
| **Goal Assignment** | **not met: 6/9 combinations** | met: 9/9 |
| Relative Position (addition) | not met: 11 of 12 cells | met |

D2+ is trained with the settings and seeds of the other datasets, so its 100,000 steps are 5.8 passes over the data instead of 7.4. The question,
written down before: is D2+ better than D2 on the 3 combinations, by the rule?

**Yes.** 180 episodes per policy, the same as for the nine others (2026-12-29); successes after seeds 1000, 1001, 1002:

| Dataset | The 3 combinations that D2 lacks | The other 6 | All 180 |
|---|---|---|---|
| D2 | 3, 1, 5 of 60 | 118, 111, 116 of 120 | 121, 112, 121 = 66 % |
| **D2+** | **54, 57, 57 of 60** | 116, 116, 119 of 120 | **170, 173, 176 = 96 %** |
| D3 | 53, 52, 59 of 60 | 109, 107, 113 of 120 | 162, 159, 172 = 91 % |

- **Against D2:** by the rule, D2+ is better on the 3 combinations and over all 180 episodes; on the other 6, neither is better. The 48 new
  episodes (27 % more data) close the gap that the verification reported, and they cost nothing elsewhere.
- **Against D3:** over all episodes and on the 3 combinations, neither is better by the rule. On the 6 combinations with 30 instead of 20 episodes, each
  policy of D2+ succeeds more often than each of D3. We had not planned this comparison, so it is an observation, not a test.
- **Per combination:** 52 to 60 of 60; the lowest is green/left (15, 19, 18 of 20), one of the three with 16 episodes. blue/middle: 60 of 60.
- **The 21 other episodes:** 13 on a wrong platform, 5 dropped, 2 not grasped, 1 on its own platform but off-center.
- **Verification and rollouts:** every requirement counts all 180 episodes as covered. The loss is as for the other datasets (mean of the last 10,000 steps: 0.034).
- **Not tested:** 48 more episodes of combinations that D2 already has. The larger number of episodes alone could therefore have a part in the result, but
  D1, with 60 episodes of each of its combinations, solves none of the others.

On 2026-12-28 the GPU was needed for something else: the evaluation of D2+, seed 1000, was stopped after about 11 episodes, before anybody looked at
them, and the training with seed 1001 at 7 %. Both started again from the beginning, with the same seeds and code. The evaluations with seeds 1001 and
1002 ran once.

## What was added

| Path | Purpose |
|---|---|
| `packages/simulator/src/simulator/tasks/cube_sorting/` | The task: `cube_sorting_env_cfg.py` (scene, reset, success term, cameras) and `layout.py` (which combinations a reset draws, and the positions). Gym ids that differ only in the combinations: `HCIS-CubeSortingD1-SingleArm-v0`, `HCIS-CubeSortingD2-SingleArm-v0`, `HCIS-CubeSorting-SingleArm-v0` (D3), and `HCIS-CubeSortingD2Missing-SingleArm-v0` for a follow-up. |
| `packages/simulator/src/simulator/datagen/state_machine/cube_sorting.py` | `CubeSortingStateMachine`: which object to grasp and where to put it. The phases are those of the last Cup Stacking controller. |
| `eval/cube_sorting_eval.py` | The evaluation: all 9 combinations, equally often. |
| `packages/data_verification/src/data_verification/axes/goal_assignment/` | The verification axis for this task: episodes per combination, and whether every episode ends at its goal. Guide: [Goal Assignment](../docs/goal_assignment.md); templates: `specs/cube_sorting/`. |
| `my_specs/cube_sorting/*.ttl` | Our requirements for this task, one file per axis, with the reason for every value. |
| `cp_tools/audit_cube_sorting.py` | Checks the recorded frames of every episode: cube on the platform of its color, constant color of the cube, no standstill. Also checks that the planned number of combinations is there, about equally often. |
| `cp_tools/analysis/cube_sorting.py` | Success per combination, how the failed episodes ended, the check of the expectations above, and the additions to the analysis. |
| `tests/test_cube_sorting.py`, `tests/test_goal_assignment.py`, `cp_tools/analysis/tests/test_cube_sorting_analysis.py` | Tests, without the simulator. |

## Setup

The code is on the branch `cup-stacking`:

```bash
git clone -b cup-stacking https://github.com/vincenttseng26/physical-ai26-course-project.git
```

The rest is as for the Entry Level: [cp_tools/README.md, Setup](README.md#setup), with `make install-dev` instead of `make install-gen`
(it adds pytest), `make install-sim`, and on an RTX 50-series GPU the CUDA 12.8 build of PyTorch. Recording and evaluation need about 6 GB of
GPU memory, training 5 GB.

Two checks before the long runs:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --extra dev pytest tests/test_cube_sorting.py tests/test_goal_assignment.py cp_tools/analysis/tests/test_cube_sorting_analysis.py
# simulator shell: 9 attempts, one of each combination, about 5 minutes; all 9 should end with "success"
python scripts/datagen/generate.py --task HCIS-CubeSorting-SingleArm-v0 --num_envs 1 --num_demos 9 --seed 9001 \
    --device cuda --enable_cameras --headless --step_hz 1000
```

## Reproduce

Run everything from the repository root: steps 1 and 4 in the simulator shell (`make launch-sim`), the others in the general
shell (`make launch-gen`), with `export HF_USER=<your account>` in both. To skip the recordings, download our datasets
([Reproducibility checklist](#reproducibility-checklist)).

### 1. Record (simulator shell)

```bash
record() {  # task, seed, dataset name
    python scripts/datagen/generate.py --task "$1" --num_envs 1 --num_demos 180 --seed "$2" --device cuda --enable_cameras \
        --headless --record --use_lerobot_recorder --lerobot_dataset_repo_id "${HF_USER}/$3" --step_hz 1000
}
record HCIS-CubeSortingD1-SingleArm-v0 101 cubesort_d1
record HCIS-CubeSortingD2-SingleArm-v0 101 cubesort_d2
record HCIS-CubeSorting-SingleArm-v0   101 cubesort_d3
```

`--num_demos` counts attempts; an attempt that fails is not saved. The combinations are drawn in shuffled blocks (3, 6 or 9
attempts), so 180 attempts contain each combination equally often.

### 2. Audit and verify (general shell)

```bash
for d in "d1 3" "d2 6" "d3 9"; do set -- $d
    uv run python cp_tools/audit_cube_sorting.py "datasets/${HF_USER}/cubesort_$1" --combinations "$2" --episodes 180 --missing 6
    uv run python scripts/store.py ingest --dataset "datasets/${HF_USER}/cubesort_$1"
    uv run python scripts/store.py verify --store "stores/cubesort_$1" \
        --spec my_specs/cube_sorting/{object_pose,image_augmentation,object_property,goal_assignment,relative_position}.ttl
done
```

Give all five specs in one call: a store keeps only the specs of its last `verify`, and step 6 needs Goal Assignment.

The audit must pass for all three datasets. It rejects a dataset with a single misplaced cube or a cube that changes its color. It
accepts up to 6 episodes that were not saved or in which the arm stands still for more than 0.75 s, both together. (Until 2026-12-24,
before the recordings, one standstill rejected the whole dataset. That was too strict: in iteration 3 of Cup Stacking 13 of 198
episodes had one. Their number is reported.)

The verification is not a gate here: D1 and D2 are supposed to fail Goal Assignment, and are trained on all the same.

### 3. Train (general shell)

```bash
export HF_LEROBOT_HOME="$PWD/datasets"
for s in 1000 1001 1002; do for d in d1 d2 d3; do
    uv run lerobot-train --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
        --dataset.repo_id="${HF_USER}/cubesort_$d" --dataset.root="datasets/${HF_USER}/cubesort_$d" \
        --batch_size=8 --steps=100000 --save_freq=50000 --log_freq=200 --seed=$s \
        --output_dir="outputs/train/act_sort_${d}_s$s" --job_name="act_sort_${d}_s$s"
done; done
```

### 4. Evaluate (simulator shell)

```bash
export OMP_NUM_THREADS=4
evaluate() {  # dataset, training seed
    local out="outputs/rollout_record/sort_$1_s$2"
    ROLLOUT_RECORD_DIR="$out" python cp_tools/rollout_record.py --task=eval/cube_sorting_eval.py --policy_type=lerobot-act \
        --policy_checkpoint_path="outputs/train/act_sort_$1_s$2/checkpoints/100000/pretrained_model" \
        --device=cuda --enable_cameras --headless --eval_rounds=180 --seed=42 || return 1
    cp "$(ls -t outputs/rollout/*.jsonl | head -1)" "$out/rollout.jsonl"   # the log of this rollout, next to its videos
}
for s in 1000 1001 1002; do for d in d1 d2 d3; do evaluate $d $s || break 2; done; done
```

Run one evaluation at a time: the last line of `evaluate` takes the newest log.

### 5. Compare each policy with its training data (general shell)

The store names a rollout after its log file, so every log needs its own name.

```bash
mkdir -p outputs/rollout_logs
for d in d1 d2 d3; do
    for s in 1000 1001 1002; do cp "outputs/rollout_record/sort_${d}_s$s/rollout.jsonl" "outputs/rollout_logs/sort_${d}_s$s.jsonl"; done
    uv run python scripts/store.py compare --store "stores/cubesort_$d" \
        --spec my_specs/cube_sorting/{object_pose,image_augmentation,object_property,goal_assignment}.ttl \
        --rollout-log outputs/rollout_logs/sort_${d}_s{1000,1001,1002}.jsonl
done
```

### 6. Tables and figures (general shell)

```bash
uv run python cp_tools/analysis/cube_sorting.py --out outputs/analysis/cube_sorting \
    $(for d in 1 2 3; do echo --store D$d stores/cubesort_d$d
        for s in 1000 1001 1002; do echo --policy D$d outputs/rollout_record/sort_d${d}_s$s; done; done)
```

It stops if two policies did not run the same episodes. It prints the success rate on recorded and missing combinations, how the other
episodes ended, whether the rollouts are complete, for every policy whether the expectations hold, and the comparisons of
[Analysis](#analysis-added-on-2026-12-24-after-a-review-of-the-plan). `summary.json` has the successes of every policy in every combination.

Stills of one episode (start, cube lifted, cube released above a platform, end), and the training losses:

```bash
uv run python cp_tools/analysis/rollout_frames.py outputs/rollout_record/sort_d1_s1000 1 --out outputs/analysis/cube_sorting/stills
uv run python cp_tools/analysis/plot_train_loss.py <the nine training logs> --labels D1 D1 D1 D2 D2 D2 D3 D3 D3 --logy --smooth 5 --title "" --size 2.9 1.75 --out outputs/analysis/cube_sorting/loss.png
```

### 7. Follow-up: the extended D2

```bash
# simulator shell: 48 attempts, 16 of each combination that D2 lacks
python scripts/datagen/generate.py --task HCIS-CubeSortingD2Missing-SingleArm-v0 --num_envs 1 --num_demos 48 --seed 104 --device cuda --enable_cameras \
    --headless --record --use_lerobot_recorder --lerobot_dataset_repo_id "${HF_USER}/cubesort_d2missing" --step_hz 1000
# general shell
uv run python cp_tools/audit_cube_sorting.py "datasets/${HF_USER}/cubesort_d2missing" --combinations 3 --episodes 48 --missing 3
HF_LEROBOT_HOME="$PWD/datasets" uv run lerobot-edit-dataset --repo_id "${HF_USER}/cubesort_d2plus" \
    --operation.type merge --operation.repo_ids "['${HF_USER}/cubesort_d2', '${HF_USER}/cubesort_d2missing']"
```

Then ingest and verify `cubesort_d2plus` as in step 2, and steps 3 to 6 with `d2plus` as a further dataset (label `D2+` in step 6). The audit is for the
48 new attempts: it demands the same number of episodes for every combination, which D2+ does not have on purpose.

## Seeds and dataset splits

| Use | Seeds | Start states |
|---|---|---|
| Training data of the follow-up | 104 for the 48 new attempts of D2+ | 16 of each combination that D2 lacks |
| Training data | 101 for D1, D2 and D3 | 180 attempts each, the same but for the combination; all saved episodes are used for training, none is held out |
| Training | 1000, 1001, 1002 for every dataset | – |
| Test | 42 | 180 simulated episodes, 20 of each combination, the same for all twelve policies |
| Tests of the code before the recordings | 9001, 9101, 9102, 9103 | 24 attempts, not used for any result |

There is no validation set, because nothing is selected on one: the settings are those of the Entry Level, and only the last
checkpoint is evaluated. A test of the evaluation script ran the first 2 episodes of seed 42 with a policy of Cup Stacking; nothing was
chosen from it. The test episodes are new start states, not recorded episodes. Those of the missing combinations
(6 for D1, 3 for D2) test what a dataset does not contain, the others new positions and light.

## Reproducibility checklist

Three ways to check our results, from fast to complete:

1. **Without a simulator (minutes).** Download the datasets, run step 2, and compare the output with ours.
2. **One policy (1 to 2.5 hours).** Download a checkpoint and run step 4 for it.
3. **Everything (estimate: two days on one RTX 5080).** Steps 1 to 7.

| | Hugging Face | Commit |
|---|---|---|
| D1 | [cubesort_d1](https://huggingface.co/datasets/vincenttseng26/cubesort_d1) | `d769bfcae439a8ff09a6f5028f8d3920ffe4af61` |
| D2 | [cubesort_d2](https://huggingface.co/datasets/vincenttseng26/cubesort_d2) | `e10868c6d059babc1a100e4d473fb9d1c4f231cd` |
| D3 | [cubesort_d3](https://huggingface.co/datasets/vincenttseng26/cubesort_d3) | `df9c80fcaa733fd60c3f034374a9e2a798c07fe2` |
| D2+ (follow-up) | [cubesort_d2plus](https://huggingface.co/datasets/vincenttseng26/cubesort_d2plus) | `9196d4b6fc1b15ba13b2dd3b9df935d99d0d4e5f` |
| Best policy: D2+, seed 1002 | [act_sort_d2plus_s1002](https://huggingface.co/vincenttseng26/act_sort_d2plus_s1002) | `a7496103e005a24a04a66a0c44f7b65914c07d38` |
| Best policy of D3: seed 1002 | [act_sort_d3_s1002](https://huggingface.co/vincenttseng26/act_sort_d3_s1002) | `fadeb8b2ec0b70ec6dd48747366fea27c082e3f1` |

The datasets are those that we used, byte for byte. For the first way, with `HF_USER=vincenttseng26`:

```bash
download() { uv run hf download "vincenttseng26/cubesort_$1" --repo-type dataset --revision "$2" --local-dir "datasets/vincenttseng26/cubesort_$1"; }
download d1 d769bfcae439a8ff09a6f5028f8d3920ffe4af61
download d2 e10868c6d059babc1a100e4d473fb9d1c4f231cd
download d3 df9c80fcaa733fd60c3f034374a9e2a798c07fe2
download d2plus 9196d4b6fc1b15ba13b2dd3b9df935d99d0d4e5f   # follow-up
```

Then step 2. The numbers have to be those of [Recordings and verification](#recordings-and-verification-2026-12-24-and-25): `PASS` from the
audit for D1 to D3, and `RESULT: coverage spec NOT met` for Goal Assignment and Relative Position of D1 and D2 only. D2+ meets all five
requirements; the audit does not apply to it ([step 7](#7-follow-up-the-extended-d2)).

For the second way:

```bash
uv run hf download vincenttseng26/act_sort_d2plus_s1002 --revision a7496103e005a24a04a66a0c44f7b65914c07d38 \
    --local-dir outputs/train/act_sort_d2plus_s1002/checkpoints/100000/pretrained_model
```

Then `evaluate d2plus 1002` of step 4 (simulator shell). We got 176 of 180. This policy was chosen for the upload because it is the best of the twelve on these 180
episodes, so expect a repetition to come out a little lower; the average of the three D2+ policies is 173 of 180. The best policy of D3 (172 of 180) works the same way.

| Item | Value |
|---|---|
| Code | branch `cup-stacking` of [our fork](https://github.com/vincenttseng26/physical-ai26-course-project) |
| Expectations and rule | written before any recording for these datasets: commits `6e1f31c` and `ea1e4f8`; common recording seed since `14970e0`; see `git log -p cp_tools/CUBE_SORTING.md` |
| Packages | `uv.lock` for the general environment, `make install-sim` for the simulator; Isaac Sim 5.1.0, Isaac Lab 0.54.3 (submodule at `4df6560e`), LeIsaac 0.4.0, LeRobot 0.4.4, PyTorch 2.7.0 (CUDA 12.8), Python 3.11 |
| Machine | Ubuntu 24.04, NVIDIA driver 580.126, RTX 5080 with 16 GB; 1 training and 1 simulator fit side by side |
| Disk space | about 20 GB for the datasets, checkpoints and videos, with the follow-up |
| Seeds | [Seeds and dataset splits](#seeds-and-dataset-splits) |
| Settings | complete in the commands above; everything else is the default of LeRobot 0.4.4, and `train_config.json` in every checkpoint lists all values |
| Evaluation | `eval/cube_sorting_eval.py`; one environment, 180 episodes, last checkpoint only |
| Reported runs | all twelve policies, whatever they show; no finished evaluation was repeated, one was [stopped and started again](#follow-up-the-extended-d2-2026-12-28) |
| Uncertainty | 95 % Wilson interval over the episodes of one policy; the chance in the training shows in the three policies of a dataset, and the rule above compares datasets |

What a repetition should give:

- The same in every run: the start of recording attempt *i* and of evaluation episode *i* (combination, positions, light). They
  follow from the seed and *i* alone.
- Not the same pixel for pixel: the images. The renderer adds noise, and the number of environments changes the brightness, so
  recordings and evaluations use one environment.
- Not the same number: the success rate. On Cup Stacking, policies trained on the same data with another seed differed by up to
  46 points. Compare the pattern over the combinations and all three policies of a dataset, not single percentages.
