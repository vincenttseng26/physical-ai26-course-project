"""cp_tools/drop_episodes.py: the kept episodes must stay exactly as they were recorded."""
from __future__ import annotations

import sys
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cp_tools"))
pytest.importorskip("lerobot")
from drop_episodes import copy_frame_ranges, drop_episodes  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

FPS, LENGTHS = 60, (7, 5, 8, 6)  # odd lengths: an episode may start at an odd frame of the video file
CAMERAS = ("observation.images.front", "observation.images.wrist")


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> LeRobotDataset:
    """Four short episodes, two cameras, written by LeRobot's own recorder functions."""
    image = {"dtype": "video", "shape": (64, 96, 3), "names": ["height", "width", "channels"]}
    features = {name: dict(image) for name in CAMERAS}
    features["action"] = {"dtype": "float32", "shape": (2,), "names": ["a", "b"]}
    ds = LeRobotDataset.create("user/raw", FPS, features, root=tmp_path_factory.mktemp("raw") / "raw", use_videos=True)
    rng = np.random.default_rng(0)
    for episode, length in enumerate(LENGTHS):
        for frame in range(length):
            images = {c: np.full((64, 96, 3), 20 + 50 * episode, np.uint8) + rng.integers(0, 9, (64, 96, 3), np.uint8)
                      for c in CAMERAS}
            for image in images.values():
                image[10:30, 8 * frame:8 * frame + 12] = 255  # a moving block: every frame differs
            ds.add_frame(images | {"action": np.array([episode, frame], np.float32), "task": f"task {episode % 2}"})
        ds.save_episode()
    ds.finalize()
    return LeRobotDataset("user/raw", root=ds.root, video_backend="pyav")


def decode(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as video:
        return [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]


def test_kept_episodes_do_not_change(recording, tmp_path):
    new = drop_episodes(recording, [1], "user/new", tmp_path / "new")
    new = LeRobotDataset("user/new", root=new.root, video_backend="pyav")
    kept = [e for e in range(len(LENGTHS)) if e != 1]
    assert new.meta.total_episodes == 3 and new.meta.total_frames == sum(LENGTHS[e] for e in kept) == len(new)
    old_frames = [i for e in kept for i in range(sum(LENGTHS[:e]), sum(LENGTHS[:e + 1]))]
    for new_index, old_index in enumerate(old_frames):
        a, b = new[new_index], recording[old_index]
        assert a["action"].tolist() == b["action"].tolist() and a["task"] == b["task"]
        assert a["episode_index"] == kept.index(int(b["action"][0])) and a["frame_index"] == b["frame_index"]
        for camera in CAMERAS:
            assert np.array_equal(a[camera].numpy(), b[camera].numpy()), (camera, new_index)


def test_lerobot_itself_would_encode_again(recording, tmp_path):
    """The reason for the tool. If this fails after an update of LeRobot, the tool is no longer needed."""
    from lerobot.datasets.dataset_tools import delete_episodes

    new = delete_episodes(recording, [1], output_dir=tmp_path / "new", repo_id="user/new")
    new = LeRobotDataset("user/new", root=new.root, video_backend="pyav")
    assert not np.array_equal(new[0][CAMERAS[0]].numpy(), recording[0][CAMERAS[0]].numpy())


def test_range_errors(recording, tmp_path):
    video = next(recording.root.glob("videos/*front/**/*.mp4"))
    frames = decode(video)
    copy_frame_ranges(video, tmp_path / "ok.mp4", [(12, 20), (0, 7)], FPS)  # order does not matter
    copied = decode(tmp_path / "ok.mp4")
    assert len(copied) == 15 and all(map(np.array_equal, copied, frames[:7] + frames[12:20]))
    with pytest.raises(ValueError, match="frame 1 starts an episode, but is not a keyframe"):
        copy_frame_ranges(video, tmp_path / "no_key.mp4", [(1, 7)], FPS)
    with pytest.raises(ValueError, match="has 26 frames, but 27 are needed"):
        copy_frame_ranges(video, tmp_path / "long.mp4", [(20, 27)], FPS)
