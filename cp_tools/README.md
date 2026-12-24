# Cup Stacking: additions to the course repository

This file covers the Entry Level (Cup Stacking). The Advanced Level, a self-defined task, is in [CUBE_SORTING.md](CUBE_SORTING.md).

Everything our group added on top of the course repository for the Entry Level, and the commands that
reproduce them. The provided `HCIS-CupStacking-SingleArm-v0` task, the evaluation files in
`eval/`, and the robot's joint damping and stiffness are unchanged.

## Results

Every row is one ACT policy, trained for 100,000 steps on that iteration's dataset with the same settings (training seed 1000,
unless the column says otherwise). We evaluate its last checkpoint on the same start states.

| Iteration | What is new in its dataset | Episodes | Public evaluation (seed 42) | Other start states (seed 43) | Range test (±15 cm) | Second training (seed 1001), public evaluation | Third training (seed 1002), public evaluation |
|---|---|---|---|---|---|---|---|
| 1 | recorded with the provided task, v0 | 147 | 1/100 = 1 % [0, 5] | | | | |
| 2 | start states of the evaluation plus a margin, phases that wait for the hand (v1) | 135 | 77/100 = 77 % [68, 84] | | 23/50 | **51/100 = 51 % [41, 61]** | **61/100 = 61 % [51, 70]** |
| 3 | new placing phases, and the start states that recording 2 had lost (v2) | 198 | 89/100 = 89 % [81, 94] | 90/100 = 90 % [83, 94] | 25/50 | **50/100 = 50 % [40, 60]** | 96/100 = 96 % [90, 98] |
| 4 | same start states, with displacements of the arm on the way to the cup (v3; 14 episodes v4) | 198 | 95/100 = 95 % [89, 98] | 99/100 = 99 % [95, 100] | 28/50 | 93/100 = 93 % [86, 97] | 99/100 = 99 % [95, 100] |

In brackets: 95 % Wilson interval; in bold: differs from the first training on the same data (exact McNemar test, p < 0.05). The
first trainings are compared episode by episode (exact McNemar test): from 1 to 2, p < 0.001; from 2 to 3, p = 0.029; from 3 to 4,
p = 0.21, and p = 0.012 on the 100 other start states; from 2 to 4, p < 0.001.

**These tests compare trained policies, not datasets.** They cover the chance in the start states, but not the chance in the
training. The last two columns show how large that is: trained again on the same data, with another seed and nothing else changed,
the three policies of iteration 2 succeed in 77, 51 and 61 of the same 100 episodes, those of iteration 3 in 89, 50 and 96, and
those of iteration 4 in 95, 93 and 99. We call the data of one iteration better than that of another only if each of its policies
succeeds in more episodes than each policy of the other (rule written down before the results, step 3).

- From 1 to 2, the gain is larger than the chance in the training, and a test with only one factor changed explains it (cup
  positions, step 6).
- Iterations 2 and 3 cannot be ranked.
- Iteration 4 is better than iteration 2 (93 to 99 against 51 to 77; if both datasets were equally good, this would happen in one
  of 20 cases), but not better than iteration 3: the third policy of iteration 3 succeeds in 96 episodes, more than two of the
  three of iteration 4.
- The effect of the displaced demonstrations of iteration 4 shows offline: given the same 200 recorded views, with the hand 2 cm
  beside the cup, its three policies plan their grasps 0.67 to 0.72 cm from the cup, those of iterations 2 and 3 1.30 to 1.83 cm;
  they correct the offset. The third policy of iteration 3 succeeds without this correction: its hand arrives with little offset
  (0.57 cm from the demonstrations 40 steps before the grasp, as for iteration 4 with 0.43 to 0.63 cm; the first two of
  iteration 3: 1.42 and 1.93 cm) and keeps it small. With iteration 4, all three trainings reach at least 93 % (an observation,
  not a test written down beforehand).

## What was added

| Path | Purpose |
|---|---|
| `packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_wide_env_cfg.py` | Recording task `HCIS-CupStacking-SingleArm-v1`: same scene as v0, but cup positions, lighting and wording are randomized over the evaluation ranges plus a small margin. |
| `packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py` | `CupStackingStrictStateMachine`, used by v1 only. It saves an episode only if the graded success term holds, and it ends the hover, approach and carry phases when the hand has converged instead of after a fixed number of steps. |
| same file | `CupStackingPlaceStateMachine`, used by task `HCIS-CupStacking-SingleArm-v2` only (v2 is the v1 environment). It carries until the cup itself is above the pink cup and at rest, lowers until contact, opens the gripper with the hand at rest, and only then moves up. |
| same file | `CupStackingRecoveryStateMachine`, used by task `HCIS-CupStacking-SingleArm-v3` only (v3 is the v1 environment). It is the v2 controller with demonstrations that also show how to correct: the hand is displaced by up to 3 cm at random times before the grasp, and only the way back is in the recorded actions. The arm rests during the 5 steps that the recorder drops, so a demonstration starts at rest as a rollout does. The gripper closes 5 steps after the hand has reached the grasp point, however long the way there was. |
| same file | `CupStackingPromptStateMachine`, used by task `HCIS-CupStacking-SingleArm-v4` only (v4 is the v1 environment). The v3 controller without its standstill above the pink cup. |
| `tests/test_cup_stacking_controllers.py` | Runs our four controllers on a kinematic arm, without the simulator. |
| `scripts/datagen/generate.py` | Registers v1 to v4 with their state machines. |
| `my_specs/cup_stacking/*.ttl` | Our requirements: object position, lighting and wording over the evaluation distribution, and the position of the two cups relative to each other. |
| `packages/data_verification/src/data_verification/axes/relative_position/` | A fourth verification axis: episodes per cell of the offset between two objects. The provided position axis checks each object on its own. Guide: [Relative Position](../docs/relative_position.md); templates: `specs/<task>/relative_position.ttl`; tests: `tests/test_relative_position.py`. |
| `cp_tools/audit_cup_stacking.py` | Checks the final frame of every recorded episode against the graded success term and, with `--max-stop`, how long the gripper holds the lifted cup still. Reads the parquet files only. Tests: `tests/test_audit_cup_stacking.py`. |
| `cp_tools/qc_dataset.sh` | Merge, audit, drop failing episodes, ingest, verify. |
| `cp_tools/drop_episodes.py` | Deletes episodes without touching the images of the others. LeRobot 0.4.4 encodes every video file that held a deleted episode again, which made our images about 10 % less sharp. Tests: `tests/test_drop_episodes.py`. |
| `cp_tools/analysis/` | Scripts behind the report's tables and figures: coverage of the datasets, success rates, paired comparison of two rollouts, failure modes, start positions of failed recording attempts, rollout stills, loss curves. Tests in `tests/`. |
| `cp_tools/plan_recording.py` | Plans a recording: how likely do N random episodes fill every cell of a spec, and which seed fills the cells that the existing datasets still lack after the fewest attempts? |
| `cp_tools/replay_attempts.py` | Runs chosen attempts of an earlier recording again, also the failed ones that the recorder does not save: to film them, or to record them anew. Tests: `tests/test_replay_attempts.py`. |
| `cp_tools/eval/cup_stacking_range_eval.py` | Range test: the public evaluation with cup offsets of ±15 cm instead of ±10 cm, to see how far a policy works outside its training range (±11 cm). |
| `cp_tools/eval/cup_stacking_one_axis_eval.py` | One-axis test: the public evaluation, but only the cup positions or only the lighting leave the range of iteration 1's recording, to see which of the two its policy fails on. |
| `cp_tools/rollout_record.py` | Runs `scripts/rollout.py` unchanged and records, per episode, the two camera views and the cup and hand positions. Used for the rollout figures and the failure analysis. |

The audit exists because the provided v0 state machine accepts an episode when the blue cup is within
5 cm of the pink cup in x and y, without a height check. The graded term requires 2 cm and a height
difference of 8 to 10 cm.

The second rule comes from the evaluation of iteration 3. Our placing phases wait above the pink cup until the blue cup is
within 5 mm of its target. For some cup positions the arm settles 6 to 7 mm away, and the demonstration stands still for 1
to 2.4 s. The policy learned this: in two of 100 rollouts it held the cup there until the time-out. All other demonstrations
of iterations 1 to 4 stop for at most 16 frames, these for at least 60, so any limit in between gives the same result. We
apply it to iteration 4; iterations 1 to 3 were trained without it.

## Setup

Install both environments as in [Getting Started](../docs/getting_started.md):

```bash
make install-gen     # general environment, .venv
make install-sim     # simulator environment, .venv-sim
```

If `make install-sim` times out while downloading Isaac Sim, run it again with
`UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=8`.

### RTX 50-series GPUs

`uv.lock` pins the PyPI build of `torch==2.7.0`, which is built for CUDA 12.6 and has no kernels for
these GPUs. Training then stops with `no kernel image is available for execution on the device`.
Replace the two packages in the general environment:

```bash
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.7.0+cu128" "torchvision==0.22.0+cu128"
export UV_NO_SYNC=1   # in every shell that calls `uv run`; otherwise uv restores the locked build
```

The simulator environment already uses the CUDA 12.8 build.

Versions used: Isaac Sim 5.1.0, Isaac Lab 0.54.3, LeIsaac 0.4.0, LeRobot 0.4.4, PyTorch 2.7.0+cu128,
Ubuntu 24.04, NVIDIA driver 580.126, RTX 5080 16 GB.

## Published datasets and checkpoint

| | Hugging Face | Commit |
|---|---|---|
| Dataset of iteration 1 | [cupstack_it1](https://huggingface.co/datasets/vincenttseng26/cupstack_it1) | `d3e78387abd5dfb788e18f30619b4b8a5ef461a9` |
| Dataset of iteration 2 | [cupstack_it2](https://huggingface.co/datasets/vincenttseng26/cupstack_it2) | `ba70c5b146f1aaee3e7e92e046c6752009d2452c` |
| Dataset of iteration 3 | [cupstack_it3](https://huggingface.co/datasets/vincenttseng26/cupstack_it3) | `2fad834709554a2a129cb7ce59e91b02f0192ba9` |
| Dataset of iteration 4 | [cupstack_it4](https://huggingface.co/datasets/vincenttseng26/cupstack_it4) | `120bf40418528bd6ad1e40f0f2491cbda3228ebd` |
| Best checkpoint (iteration 4, training seed 1002: 99 of 100) | [act_it4_s1002](https://huggingface.co/vincenttseng26/act_it4_s1002) | `eafc023ef83a655ad5b6d86ee6e6319aa03aa002` |

The files are those that we used, byte for byte. With them, the verification in step 2, the training in step 3 and the evaluation in
step 4 run without a recording:

```bash
uv run hf download vincenttseng26/cupstack_it4 --repo-type dataset --revision 120bf40418528bd6ad1e40f0f2491cbda3228ebd \
    --local-dir datasets/vincenttseng26/cupstack_it4
uv run python scripts/store.py ingest --dataset datasets/vincenttseng26/cupstack_it4
uv run python scripts/store.py verify --store stores/cupstack_it4 \
    --spec my_specs/cup_stacking/{object_pose,image_augmentation,object_property,relative_position}.ttl

uv run hf download vincenttseng26/act_it4_s1002 --revision eafc023ef83a655ad5b6d86ee6e6319aa03aa002 \
    --local-dir outputs/train/act_it4_s1002/checkpoints/last/pretrained_model   # then step 4 with NAME=it4_s1002
```

## Reproduce

Run everything from the repository root. Steps 1 and 4 run in the simulator shell (`make launch-sim`
opens it, `exit` leaves it), the other steps in the general shell (`make launch-gen`). Set this in
both:

```bash
export HF_USER=vincenttseng26
```

### 1. Record (simulator shell)

```bash
record() {  # task, num_envs, attempts, seed, dataset name
    python scripts/datagen/generate.py --task "$1" --num_envs "$2" --num_demos "$3" --seed "$4" \
        --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
        --lerobot_dataset_repo_id "${HF_USER}/$5" --step_hz 1000
}
# Iteration 1: provided configuration
record HCIS-CupStacking-SingleArm-v0 2 120 1 cupstack_it1_default
record HCIS-CupStacking-SingleArm-v0 2 80  2 cupstack_it1_default_b
# Iteration 2: evaluation-covering configuration
record HCIS-CupStacking-SingleArm-v1 1 80  3 cupstack_it2_wide_a
record HCIS-CupStacking-SingleArm-v1 1 80  4 cupstack_it2_wide_b
# Iteration 3: same start states as iteration 2, controller that sets the cup down before letting go;
# seed 5 adds starts in the two blue-cup cells that iteration 2 left one episode below the minimum
record HCIS-CupStacking-SingleArm-v2 1 80  3 cupstack_it3_place_a
record HCIS-CupStacking-SingleArm-v2 1 80  4 cupstack_it3_place_b
record HCIS-CupStacking-SingleArm-v2 1 40  5 cupstack_it3_place_c
# Iteration 4: same start states as iteration 3, demonstrations that also show corrections
record HCIS-CupStacking-SingleArm-v3 1 80  3 cupstack_it4_recover_a
record HCIS-CupStacking-SingleArm-v3 1 80  4 cupstack_it4_recover_b
record HCIS-CupStacking-SingleArm-v3 1 40  5 cupstack_it4_recover_c
# The audit in step 2 rejects 14 of these episodes, because the cup stands still in them, and leaves one pink-cup cell an episode
# short. The same 14 attempts again, with a controller that does not wait: same start states, same displacements
again() {  # seed, attempts, dataset name
    REPLAY_ATTEMPTS="$2" python cp_tools/replay_attempts.py --task HCIS-CupStacking-SingleArm-v4 --num_envs 1 --seed "$1" \
        --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
        --lerobot_dataset_repo_id "${HF_USER}/$3" --step_hz 1000
}
again 3 32,37,44,79            cupstack_it4_again_a
again 4 3,6,24,33,36,39,45,67  cupstack_it4_again_b
again 5 18,40                  cupstack_it4_again_c
# Not for training: start states that no iteration has seen, for the offline test in step 6
record HCIS-CupStacking-SingleArm-v1 1 20 101 cupstack_v1_smoke2
```

`--num_demos` counts attempts, not saved episodes. v1 uses one environment because parallel
environments share one phase timeline, and the slowest one would set the pace for all. The number of
environments also changes the images: with two of them, the front view of the same start state was
brighter by 6 and 10 gray levels on average in the two episodes we compared.

A failed attempt is not saved, but its start state follows from the seed and its number in the
`[Data Usage]` lines, so it can be run again:

```bash
REPLAY_ATTEMPTS=11,15,25 ROLLOUT_RECORD_DIR=outputs/replay/it2_a python cp_tools/replay_attempts.py \
    --task HCIS-CupStacking-SingleArm-v1 --seed 3 --device cuda --enable_cameras --headless --step_hz 1000
```

With `--task HCIS-CupStacking-SingleArm-v2`, the same command runs the v2 controller from the same
start states. This is how we found and checked the change in v2: v1 failed in all 12 attempts that had
failed in the recording, v2 succeeded in all 12.

The displacements of v3 and v4 follow from the same two numbers, so a replay repeats them as well.

Because the start states follow from the seed, the coverage of a recording can be computed before making it.
This ranks candidate seeds by the number of attempts after which every cell has its minimum (general shell,
needs a GPU). It assumes that every attempt is saved, so leave a margin:

```bash
uv run python cp_tools/plan_recording.py --specs my_specs/cup_stacking/{object_pose,relative_position}.ttl \
    --existing "datasets/${HF_USER}/cupstack_it2" --seeds 5-60 --attempts 200
```

We wrote it after iteration 3 had been recorded; the seeds above were not chosen with it.

The same script tells how many episodes a recording needs when its seed is not chosen (no GPU needed). With our ranges, 135
random episodes fill all 32 position cells with a probability of 32 %, 200 episodes with 90 %. With the cup offsets of the
evaluation, it also shows that 89 % of the evaluation starts lie in the range of our relative-position spec:

```bash
uv run python cp_tools/plan_recording.py --specs my_specs/cup_stacking/object_pose.ttl --chance 135,200
uv run python cp_tools/plan_recording.py --specs my_specs/cup_stacking/relative_position.ttl --offset 0.10 --chance 200
```

### 2. Quality control and verification

```bash
cp_tools/qc_dataset.sh cupstack_it1 cupstack_it1_default cupstack_it1_default_b
cp_tools/qc_dataset.sh cupstack_it2 cupstack_it2_wide_a cupstack_it2_wide_b
cp_tools/qc_dataset.sh cupstack_it3 cupstack_it3_place_a cupstack_it3_place_b cupstack_it3_place_c
MAX_STOP=30 cp_tools/qc_dataset.sh cupstack_it4 cupstack_it4_recover_a cupstack_it4_recover_b cupstack_it4_recover_c \
    cupstack_it4_again_a cupstack_it4_again_b cupstack_it4_again_c
```

The script refuses to overwrite existing outputs. Logs and the verification report are written to
`outputs/qc/<name>/`, the store to `stores/<name>/`.

The datasets of iterations 2 to 4 hold the recorded videos unchanged. That of iteration 1 was built with LeRobot's own
function for deleting an episode, before `cp_tools/drop_episodes.py` existed: the front images of 36 and the wrist images
of 45 of its 147 episodes were encoded twice.

The script checks all four specs. The same check on an existing store:

```bash
uv run python scripts/store.py verify --store stores/cupstack_it2 \
    --spec my_specs/cup_stacking/{object_pose,image_augmentation,object_property,relative_position}.ttl
```

### 3. Train

Same settings for every iteration; only the dataset changes.

```bash
export HF_LEROBOT_HOME="$PWD/datasets"
NAME=it1   # then it2, it3, it4
uv run lerobot-train --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --dataset.repo_id="${HF_USER}/cupstack_${NAME}" --dataset.root="datasets/${HF_USER}/cupstack_${NAME}" \
    --batch_size=8 --steps=100000 --save_freq=20000 --log_freq=200 --seed=1000 \
    --output_dir="outputs/train/act_${NAME}" --job_name="act_${NAME}"
```

To see how much two trainings on the same data differ, we trained iteration 3 a second time: the same command with
`--seed=1001`, and `act_it3_s1001` as output directory and job name. It succeeds in 50 instead of 89 of the 100 public episodes.
We checked that this is the policy and not the evaluation: both rollouts have the same start states and settings, their first
images differ no more than those of any two of our evaluations (rendering noise), and the training data is identical. Without
the simulator, on the same 200 recorded views, the second policy also plans its grasps farther from the cup (median 1.74
instead of 1.30 cm, `probe_offsets.py` below).

We then repeated iterations 4 and 2 in the same way (`act_it4_s1001`, `act_it2_s1001`). Written down on 2026-12-19, before
either training had finished:

- Iteration 4, second training: at least 85 % in the public evaluation; on the 200 views, a median distance of at most 1.0 cm
  between planned grasp and cup, and at most 10 % of the hand's offset kept.
- Iteration 2, second training: anything from 50 to 90 %. Its plans are near the limit of what the gripper tolerates (about
  1.25 cm), where small differences decide.
- Rule: we call the data of one iteration better than that of another only if each of its policies succeeds in more public
  episodes than each policy of the other.

What came out:

- Iteration 4, planned grasps (known before the rollout of this policy had finished): as expected. The second policy plans its
  grasps 0.67 cm from the cup (median; the first one 0.69 cm). In 12 of the 200 views it does not close the gripper within the 100
  steps that it predicts; if these count as the worst, the median is 0.70 cm. It keeps nothing of the hand's offset, but corrects it
  by 14 % [9, 18] too much. The two policies of iteration 3 are at 1.30 and 1.74 cm.
- Iteration 4, rollout: 93/100 [86, 97], as expected (first training: 95/100, exact McNemar test p = 0.73). The first grasp misses the
  cup in 4 rollouts, and 3 drop the cup: one slips out of the gripper, two are released 2.6 and 2.8 cm off centre.
- Iteration 2, planned grasps: 1.68 cm from the cup, 30 % [22, 38] of the offset kept (first training: 1.54 cm, 25 %).
- Iteration 2, rollout: 51/100 [41, 61] (first training: 77/100, exact McNemar test p < 0.001). The planned grasps alone had predicted
  it. The policies with the better plans also succeed more often (0.67 cm: 93 %, 0.69: 95 %, 1.30: 89 %, 1.54: 77 %, 1.74: 50 %), and
  interpolating between the two neighbours gave 57 % for 1.68 cm. Leaving out one of the three policies in the middle, this method was
  off by 2 to 9 points, so we expected 45 to 69 % and wrote that down while the rollout was running (commit f0893ef).
- Rule, after two trainings each: the data of iteration 4 is better than that of iteration 2 (95 and 93 against 77 and 51) and of
  iteration 3 (89 and 50); the third trainings below changed this for iteration 3.
  Iterations 2 and 3 cannot be ranked.

With two trainings per dataset, the rule is weak: if all three datasets were equally good, the two policies of iteration 4 would
still be the best two of six in one of 15 cases. So we trained iterations 4, 3 and 2 a third time (`--seed=1002`, `act_<it>_s1002`;
started on 2026-12-21 in this order, each rollout while the next training runs). Written down before any of the three trainings
had finished:

- Iteration 4, third training: at least 85 % in the public evaluation, and planned grasps at most 1.0 cm from the cup (median of
  the 200 views).
- Iterations 2 and 3, third training: planned grasps more than 1.0 cm from the cup. Their first four policies succeed in 50 to
  89 % of the episodes, and we expect nothing narrower than that.
- Same rule as above; a tie does not count as more. If all three datasets were equally good, the three policies of iteration 4
  would be the best three of the nine in one of 84 cases.
- For each new policy, we predict its success from its planned grasps alone and push the prediction before its rollout has
  finished (`predict_success.py` below): linear interpolation between the two neighbouring policies among the six of the first two
  trainings, beyond them the success rate of the nearest one. The range is the prediction plus or minus the largest error that the
  same method makes for one of the six from the other five, 11.4 points (method and number written down before any of the three
  new policies had planned a grasp).

What came out:

- Iteration 4, third training, planned grasps (known before its rollout had finished): as expected, 0.72 cm from the cup (median
  of the 200 views; its first two policies 0.69 and 0.67 cm). In 11 of the 200 views it does not close the gripper within the 100
  steps that it predicts; if these count as the worst, the median is 0.73 cm. It keeps none of the hand's offset (-3.2 % [-6.5,
  0.1]). Run again, the 30 checkpoints of the first two trainings plan exactly as before (same views, same numbers).
- Iteration 4, third training, prediction (written down while its rollout was running): 95 % (83 to 100 %).
- Iteration 4, third training, rollout: 99/100 [95, 100], as expected and within the predicted range (4 points above the
  prediction). First training: 95/100 (exact McNemar test p = 0.12), second: 93/100 (p = 0.031). The one failure is a missed first
  grasp (1.40 cm from the cup) in episode 93, where the first two policies of iteration 4 miss as well (1.49 and 2.00 cm) and all
  four policies of iterations 2 and 3 succeed. No cup is dropped.
- Iteration 3, third training, planned grasps (known before its rollout had finished): as expected, more than 1.0 cm from the
  cup: 1.83 cm (median of the 200 views; its first two policies 1.30 and 1.74 cm). It plans a grasp in all 200 views and keeps
  30 % [23, 38] of the hand's offset (first two: 21 % and 32 %). The 35 checkpoints evaluated before plan exactly as before.
- Iteration 3, third training, prediction (written down while its rollout was running): 50 % (39 to 61 %). Its plans are farther
  from the cup than those of all six known policies, so the prediction is the success rate of the nearest one (iteration 3,
  second training, 1.74 cm).
- Iteration 3, third training, rollout: 96/100 [90, 98], far outside the predicted range: **the prediction failed**. First
  training: 89/100 (exact McNemar test p = 0.065), second: 50/100 (p < 0.001). Of its four failures, one is a missed first grasp
  (in episode 93, like all three policies of iteration 4), one holds the cup above the pink cup until the time-out, and two drop
  the cup on the way.
- Why the planned grasps missed this: in its rollouts, the first grasp is 0.67 cm from the cup (median), as close as for the
  three policies of iteration 4 (0.65 to 0.69 cm), not the 1.83 cm that it plans on the 200 views. These views show the hand
  2.0 cm beside the cup, where the first policies of iterations 2 and 3 had brought it, so they test whether a policy corrects such
  an offset. This policy corrects no better than the first two of iteration 3: 56 % [51, 62] of the offset 40 steps before the
  grasp is still there at the grasp (first two: 50 and 65 %). But its hand stays near the demonstrated path, at a median of 0.46
  and 0.94 cm from it at steps 100 and 200, against 2.55 and 1.97 cm (first training) and 1.87 and 2.39 cm (second training;
  `closed_loop.py`, step 6). More directly: 40 steps before the grasp, its hand is 0.57 cm (median) from where the demonstrations
  have it relative to the cup, as for the three policies of iteration 4 (0.43 to 0.63 cm), against 1.42 and 1.93 cm for the first
  two of iteration 3; at the grasp 0.54 cm. It does not need to correct an offset that it does not make. The planned grasps
  measure the correction, not the whole policy.
- Rule: the data of iteration 4 (95, 93 and 99) is not better than that of iteration 3 (89, 50 and 96), because the third policy of
  iteration 3 succeeds more often than two of the three of iteration 4.
- Iteration 2, third training, planned grasps (known before its rollout had finished): as expected, more than 1.0 cm from the
  cup: 1.55 cm (median of the 200 views; its first two policies 1.54 and 1.68 cm). It plans a grasp in all 200 views and keeps
  30 % [22, 37] of the hand's offset (first two: 25 % and 30 %). The 40 checkpoints evaluated before plan exactly as before.
- Iteration 2, third training, prediction (written down while its rollout was running, with the method unchanged although it
  failed for iteration 3): 74 % (63 to 86 %).
- Iteration 2, third training, rollout: 61/100 [51, 70], 2 points below the predicted range, so **this prediction failed too**.
  First training: 77/100 (exact McNemar test p = 0.014), second: 51/100 (p = 0.2). 38 of its 39 failures are a missed first grasp
  (one drops the cup). Its hand also arrives with less offset than the first two of iteration 2 (0.76 cm 40 steps before the
  grasp, against 1.13 and 1.60 cm), but it does not correct it and drifts away to 1.00 cm at the grasp (96 % [84, 106] of the
  offset left; first two: 60 and 73 %).
- Rule, after three trainings each: the data of iteration 4 (95, 93 and 99) is better than that of iteration 2 (77, 51 and 61), but
  not better than that of iteration 3 (89, 50 and 96). Iterations 2 and 3 cannot be ranked. The chance of 1 in 84 that we wrote
  down was for the three policies of iteration 4 being the best three of nine; that did not happen. For iteration 4 against 2
  alone, equally good datasets would give this result in one of 20 cases.
- Predictions from the planned grasps: 2 of the 4 later policies within the range (iteration 2, second training: 51 % in 45 to
  69 %; iteration 4, third: 99 % in 83 to 100 %), 2 outside (iteration 3, third: 96 % against 39 to 61 %; iteration 2, third: 61 %
  against 63 to 86 %). The planned grasps tell how well a policy corrects an offset of 2 cm, which decides little for a policy that
  rarely has one.

### 4. Evaluate (simulator shell)

We always evaluate the last checkpoint, so no checkpoint is selected by its evaluation result.

```bash
export OMP_NUM_THREADS=4
ROLLOUT_RECORD_DIR="outputs/rollout_record/act_${NAME}" python cp_tools/rollout_record.py \
    --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path="outputs/train/act_${NAME}/checkpoints/last/pretrained_model" \
    --device=cuda --enable_cameras --headless --eval_rounds=100 --seed=42
```

`rollout_record.py` passes every flag to `scripts/rollout.py`. To evaluate without recording, call
`scripts/rollout.py` with the same flags. `OMP_NUM_THREADS=4` only affects the speed: `rollout.py`
prepares the images on the CPU in every step, and with PyTorch's default of one thread per core this
took most of the time on our busy 20-core machine (about 5 steps/s instead of 28).

With a fixed seed, episode *i* starts from the same cup positions, lighting and wording for every
policy, so two rollouts can be compared episode by episode.

Range test: the same command with `--task=cp_tools/eval/cup_stacking_range_eval.py` and another
`ROLLOUT_RECORD_DIR`. Episode *i* keeps the lighting and wording of the public evaluation; its cup
offsets are 1.5 times as large.

One-axis test of iteration 1: the same command with `--task=cp_tools/eval/cup_stacking_one_axis_eval.py` and
`EVAL_SHIFT=positions` or `EVAL_SHIFT=lighting` in the environment, 50 episodes each. Together with the public evaluation
(both leave the recorded range) and a rollout of the recording task itself (`--task=HCIS-CupStacking-SingleArm-v0`,
neither does) this gives all four combinations.

Confirmation test of iterations 3 and 4: the same command with `--seed=43`, i.e. 100 start states that no other rollout uses.
We added it after the public evaluation had left the difference between the two open (p = 0.21), and wrote down before it
started what we expected: at least 90 % for iteration 4, and not less than iteration 3. Both came true (99 % and 90 %).

Action-horizon test of iteration 2: the same command with `--seed=7 --eval_rounds=50`, once as it is (100 actions per
prediction) and once with `--policy_action_horizon=25`. It uses another seed, so that nothing is tuned on the 100
reported episodes.

### 5. Compare a rollout with its training dataset

```bash
uv run python scripts/store.py compare --store "stores/cupstack_${NAME}" \
    --spec my_specs/cup_stacking/{object_pose,image_augmentation,object_property,relative_position}.ttl \
    --rollout-log outputs/rollout/<timestamp>.jsonl
```

### 6. Tables and figures of the report

```bash
A=cp_tools/analysis; S=my_specs/cup_stacking
# episodes per cell of every requirement, one row per dataset (reads the stores of step 2)
python $A/coverage_overview.py --store "Iteration 1" stores/cupstack_it1 --store "Iteration 2" stores/cupstack_it2 \
    --out outputs/analysis/coverage.png
python $A/summarize_rollout.py <it1.jsonl> <it2.jsonl> --labels it1 it2 --out outputs/analysis \
    --pose-spec $S/object_pose.ttl --light-spec $S/image_augmentation.ttl
python $A/paired_compare.py <it1.jsonl> <it2.jsonl> --labels it1 it2 --out outputs/analysis \
    --coverage-dataset "datasets/${HF_USER}/cupstack_it1" --spec $S/object_pose.ttl $S/image_augmentation.ttl
python $A/failure_modes.py <it1.jsonl> outputs/rollout_record/act_it1 --label it1 --out outputs/analysis \
    --dataset "datasets/${HF_USER}/cupstack_it1"
# with the files of failure_modes.py, paired_compare.py also tests how often the cup is lifted (here: range test)
python $A/paired_compare.py <range_it2.jsonl> <range_it4.jsonl> --labels range_it2 range_it4 --out outputs/analysis \
    --events outputs/analysis/failure_modes_range_it2.csv outputs/analysis/failure_modes_range_it4.csv
# how far the first grasp is from the cup, against the distance to the nearest demonstration; policies that ran the same
# start states are also compared episode by episode
python $A/plot_grasp_error.py outputs/analysis/failure_modes_it1.csv outputs/analysis/failure_modes_it2.csv \
    --labels "iteration 1" "iteration 2" --out outputs/analysis/grasp_error.png
# how close the hand comes to the cup in the rollouts, next to the demonstrations
python $A/closed_loop.py --policy "Iteration 2" outputs/rollout_record/act_it2 "datasets/${HF_USER}/cupstack_it2" \
    --out outputs/analysis
# (it also prints the offset 40 steps before the grasp; for the nine policies of iterations 2 to 4 we gave one --policy each
#  and --out outputs/analysis/closed_loop_trainings)
# without the simulator: is the predicted grasp right on new starts, and does the policy find the cup in its images
# or infer it from its own joint angles? (needs a GPU)
python $A/probe_policy.py --checkpoint outputs/train/act_it2/checkpoints/*0/pretrained_model \
    --datasets "datasets/${HF_USER}/cupstack_it3" --train "datasets/${HF_USER}/cupstack_it2" --out outputs/analysis/probe_it2.json
python $A/plot_probe.py --probe "Iteration 2" outputs/analysis/probe_it2.json --out outputs/analysis/probe.png
# the first question again, for every policy on the same start states that none of them was trained on
python $A/probe_policy.py --checkpoint outputs/train/act_it2/checkpoints/100000/pretrained_model \
    --datasets "datasets/${HF_USER}/cupstack_v1_smoke2" --train "datasets/${HF_USER}/cupstack_it2" \
    --out outputs/analysis/probe_new_it2.json
# what would every policy do with the views that iterations 2 and 3 had when they decided where to grasp? (needs a GPU)
python $A/probe_offsets.py --out outputs/analysis \
    --rollouts "Iteration 2" outputs/rollout_record/act_it2 --rollouts "Iteration 3" outputs/rollout_record/act_it3 \
    --policy "Iteration 2" outputs/train/act_it2/checkpoints/100000/pretrained_model \
    --policy "Iteration 3" outputs/train/act_it3/checkpoints/100000/pretrained_model \
    --policy "Iteration 4" outputs/train/act_it4/checkpoints/100000/pretrained_model
# the same question for every saved checkpoint: does the planned grasp still change during the training?
python $A/probe_offsets.py --out outputs/analysis/probe_offsets_steps \
    --rollouts "Iteration 2" outputs/rollout_record/act_it2 --rollouts "Iteration 3" outputs/rollout_record/act_it3 \
    $(for it in it2 it2_s1001 it2_s1002 it3 it3_s1001 it3_s1002 it4 it4_s1001 it4_s1002; do
          for c in 020000 040000 060000 080000 100000; do
              echo --policy "$it@$c" "outputs/train/act_$it/checkpoints/$c/pretrained_model"; done; done)
# what the training loss hides: loss next to the planned grasps of the checkpoints, with the success rate of the last one
# (each further --again of the same label is the next training: dashed, then dash-dotted)
python $A/plot_training_runs.py --plans outputs/analysis/probe_offsets_steps/probe_offsets.json \
    --run "Iteration 3" it3 <train_it3.log> <it3.jsonl> --again "Iteration 3" it3_s1001 <train_it3_s1001.log> <it3_s1001.jsonl> \
    --again "Iteration 3" it3_s1002 <train_it3_s1002.log> <it3_s1002.jsonl> --out outputs/analysis/training_runs.png
# success predicted from the planned grasps alone, before the rollout: interpolation over the known policies, range = largest
# error with one of them left out
python $A/predict_success.py --plans outputs/analysis/probe_offsets_steps/probe_offsets.json \
    $(for it in it2 it3 it4 it2_s1001 it3_s1001 it4_s1001; do echo --known $it outputs/rollout_record/act_$it/rollout.jsonl; done) \
    --predict it4_s1002 it3_s1002 it2_s1002
python $A/plot_train_loss.py <train_it1.log> <train_it2.log> --labels "iteration 1" "iteration 2" \
    --out outputs/analysis/loss.png --logy
# range test: success by which cup starts outside the training range, and by how far
python $A/range_test.py <range_it2.jsonl> <range_it3.jsonl> --labels "Iteration 2" "Iteration 3" \
    --out outputs/analysis
# where the hand goes when a cup starts outside the positions of the training data (failure_modes.py first);
# policies that ran the same start states are also compared rollout by rollout
python $A/extrapolation.py --out outputs/analysis \
    --policy "Iteration 1" outputs/analysis/failure_modes_it1.csv outputs/rollout_record/act_it1 \
        "datasets/${HF_USER}/cupstack_it1" \
    --policy "Iteration 2, range test" outputs/analysis/failure_modes_range_it2.csv outputs/rollout_record/range_it2 \
        "datasets/${HF_USER}/cupstack_it2"
# one-axis test: does iteration 1 fail on the new cup positions or on the new lighting?
python $A/one_axis.py --neither <recording_task_it1.jsonl> --lighting <only_lighting_it1.jsonl> \
    --positions <only_positions_it1.jsonl> --both <public_it1.jsonl> --out outputs/analysis
# where the recording controller fails: start positions of all attempts, also the unsaved ones (needs a GPU);
# recordings that share seeds are also compared attempt by attempt
D="datasets/${HF_USER}"
python $A/attempt_starts.py --out outputs/analysis/recording \
    --recording "iteration 2" "3:80:$D/cupstack_it2_wide_a" "4:80:$D/cupstack_it2_wide_b" \
    --recording "iteration 3" "3:80:$D/cupstack_it3_place_a" "4:80:$D/cupstack_it3_place_b" \
                              "5:40:$D/cupstack_it3_place_c" \
    --recording "iteration 4" "3:80:$D/cupstack_it4_recover_a" "4:80:$D/cupstack_it4_recover_b" \
                              "5:40:$D/cupstack_it4_recover_c"
# failed recordings and failed rollouts by the position of the pink cup relative to the blue cup
python $A/relative_position.py --out outputs/analysis/relative_position.png \
    --panel "Iteration 2: recording" outputs/analysis/recording/attempts_iteration_2.csv \
    --panel "Iteration 2: evaluation" outputs/analysis/failure_modes_it2.csv \
    --panel "Iteration 3: recording" outputs/analysis/recording/attempts_iteration_3.csv \
    --panel "Iteration 3: evaluation" outputs/analysis/failure_modes_it3.csv \
    --panel "Iteration 4: recording" outputs/analysis/recording/attempts_iteration_4.csv \
    --panel "Iteration 4: evaluation" outputs/analysis/failure_modes_it4.csv
# four stills (reach, grasp, transport, place) of one recorded episode
python $A/rollout_frames.py outputs/rollout_record/act_it1 <episode> --out outputs/analysis/stills
```

## Known issues in the course repository

Seen at commit `60e3e6e`; we did not change the affected files.

- `make test` has one failing test, in the original repository (135 passed) and with our additions:
  `test_rollout_writes_log_after_each_reset` looks for a source line that `scripts/rollout.py` no
  longer contains.
- `scripts/store.py ... --json` stops with a `TypeError` when a spec contains decimal values such as
  `8.80`. The text report and the stored findings are not affected, so `qc_dataset.sh` omits the flag.
- `lerobot-edit-dataset --root` reads and writes different folders when merging. Set
  `HF_LEROBOT_HOME` instead, as `qc_dataset.sh` does.
