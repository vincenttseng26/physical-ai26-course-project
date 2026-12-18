"""Skipping to chosen attempts of a recording (cp_tools/replay_attempts.py), with a stand-in for the environment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

_PATH = Path(__file__).resolve().parents[1] / "cp_tools" / "replay_attempts.py"
_SPEC = importlib.util.spec_from_file_location("replay_attempts", _PATH)
replay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay)


class Env:
    """Draws a start state from the global generator at every reset, and one number in the first step, like the task."""

    num_envs, device = 1, "cpu"

    def __init__(self):
        self.frames, self.saved = 0, []

    def reset(self):
        if self.frames:  # what the recorder does: save the attempt that has just run
            self.saved.append((self.start, self.frames))
        self.frames, self.start = 0, torch.rand(4).tolist()
        return self.start, {}

    def run(self):
        torch.empty(1, device=self.device).uniform_()
        self.frames = 600
        return self.start


def record(attempts):
    torch.manual_seed(3)
    env = Env()
    env.reset()
    starts = []
    for _ in range(attempts):
        starts.append(env.run())
        env.reset()
    return starts


@pytest.mark.parametrize("wanted", [[1, 2, 3], [4], [2, 5, 9], [10]])
def test_wanted_attempts_start_as_in_the_recording(wanted):
    recorded = record(10)
    torch.manual_seed(3)
    env = Env()
    skipper = replay.AttemptSkipper(env, wanted)
    env.reset()
    numbers, starts = [], []
    for _ in wanted:
        numbers.append((skipper.attempt, env.attempt_number))
        starts.append(env.run())
        env.reset()
    assert numbers == [(n, n) for n in wanted]
    assert starts == [recorded[n - 1] for n in wanted]
    assert env.saved == [(recorded[n - 1], 600) for n in wanted]  # the skipped attempts are not saved


def test_one_environment_only():
    env = Env()
    env.num_envs = 2
    with pytest.raises(ValueError, match="num_envs 1"):
        replay.AttemptSkipper(env, [1])


@pytest.mark.parametrize(("flags", "environment"), [
    ([], {}), ([], {"REPLAY_ATTEMPTS": "1"}), (["--record"], {}),
    (["--record", "--num_demos", "3"], {"REPLAY_ATTEMPTS": "1"}), (["--record", "--resume"], {"REPLAY_ATTEMPTS": "1"}),
])
def test_incomplete_or_conflicting_flags_are_refused(monkeypatch, flags, environment):
    for name in ("REPLAY_ATTEMPTS", "ROLLOUT_RECORD_DIR"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("sys.argv", ["replay_attempts.py", *flags])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert isinstance(error.value.code, str)  # a message, not an exit of the simulator
