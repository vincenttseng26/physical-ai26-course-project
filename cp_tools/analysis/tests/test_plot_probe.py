#!/usr/bin/env python3
"""Tests of plot_probe.py on hand-written probe results."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_probe import last_checkpoint, main  # noqa: E402


def probe(path: Path, shares: dict[str, float]) -> Path:
    """One result per checkpoint; the share falls to `shares[checkpoint]` at step 200."""
    path.write_text(json.dumps({f"outputs/train/x/checkpoints/{c}/pretrained_model": {
        "error_cm": {}, "images": {"200": {"pairs": 9, "images": s, "ci": [s - 0.1, s + 0.1]}, "0": {"pairs": 9, "images": 1.0, "ci": [0.9, 1.1]}}}
        for c, s in shares.items()}))
    return path


class PlotProbe(unittest.TestCase):
    def test_last_checkpoint_in_percent_and_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            # written in another order than the training steps, and "9000" sorts after "100000" as text
            shares = last_checkpoint(probe(Path(tmp) / "p.json", {"100000": 0.4, "9000": 0.8}))
        self.assertEqual(list(shares), [0, 200])
        for got, expected in zip(shares[200], (40, 30, 50)):
            self.assertAlmostEqual(got, expected)

    def test_figure_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = probe(Path(tmp) / "a.json", {"100000": 0.4}), probe(Path(tmp) / "b.json", {"100000": 0.9}), Path(tmp) / "f/probe.png"
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(main(["--probe", "Iteration 2", str(a), "--probe", "recovery", str(b), "--out", str(out)]), 0)
            self.assertGreater(out.stat().st_size, 5_000)
        self.assertIn("Iteration 2: step 0: 100 % [90, 110], step 200: 40 % [30, 50]", text.getvalue())
        self.assertIn("recovery: step 0: 100 % [90, 110], step 200: 90 % [80, 100]", text.getvalue())


if __name__ == "__main__":
    unittest.main()
