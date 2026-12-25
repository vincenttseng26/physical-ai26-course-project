#!/usr/bin/env python3
"""Plot training loss from `lerobot-train` stdout logs (LeRobot 0.4.4).

LeRobot logs one line every `log_freq` steps (default 200), e.g.

  INFO 2026-12-01 12:00:00 ot_train.py:435 step:1K smpl:8K ep:20 epch:0.40 loss:0.123 grdn:1.234 lr:1.0e-04 updt_s:0.101 data_s:0.003

`step` is printed with format_big_number(precision=0), so 1200 and 1400 both
appear as "1K" and 1500 as "2K".  To recover exact steps, each log line is
assigned the smallest multiple of log_freq that is larger than the previous
line's step and prints as the shown value.  log_freq is read from the config
dump at the top of the log ('log_freq': 200) or given with --log-freq; if
neither is available, the rounded value is used as is.  `loss` and the other
meters are averages over the log_freq steps since the previous line.

Runs with the same label are trainings on the same data: same color, the second one dashed, the third one dotted.

Usage:
  python -I plot_train_loss.py run1.log run2.log --labels "iter 1" "iter 2" --out loss.png [--smooth 5] [--logy]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# The first three are distinguishable in every pair, also with a colour vision deficiency.
AGAIN_STYLES = ["-", "--", ":", "-."]
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#191919"]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
FIELD = re.compile(r"(?<![\w.])([A-Za-z_]+):(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)([KMBTQ]?)(?![\w.])")
SUFFIX = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12, "Q": 1e15}
LOG_FREQ = re.compile(r"['\"]?log_freq['\"]?\s*[:=]\s*(\d+)")


def format_big_number(num: float, precision: int = 0) -> str:
    """Same as lerobot.utils.utils.format_big_number."""
    for suffix in ("", "K", "M", "B", "T", "Q"):
        if abs(num) < 1000.0:
            return f"{num:.{precision}f}{suffix}"
        num /= 1000.0
    return str(num)


def parse_value(number: str, suffix: str) -> float:
    return float(number) * SUFFIX[suffix]


def parse_log(path: Path, log_freq: int | None = None) -> tuple[pd.DataFrame, int | None]:
    text = ANSI.sub("", path.read_text(errors="replace"))
    if log_freq is None:
        m = LOG_FREQ.search(text)
        log_freq = int(m.group(1)) if m else None
    records = []
    for raw in re.split(r"[\r\n]+", text):  # tqdm uses \r
        if "step:" not in raw or "loss:" not in raw:
            continue
        fields = {k: (n, s) for k, n, s in FIELD.findall(raw)}
        if "step" not in fields or "loss" not in fields:
            continue
        rec = {k: parse_value(n, s) for k, (n, s) in fields.items()}
        rec["step_shown"] = fields["step"][0] + fields["step"][1]
        records.append(rec)
    df = pd.DataFrame(records)
    if df.empty:
        return df, log_freq

    if log_freq:
        exact, prev, mismatches = [], 0, 0
        for shown in df["step_shown"]:
            # The smallest multiple of log_freq above prev that prints as `shown`.
            suffix = shown[-1] if shown[-1] in "KMBTQ" else ""
            unit = SUFFIX[suffix]
            approx = parse_value(shown[:-1] if suffix else shown, suffix)
            # Start at prev + log_freq, or jump to the shown value's rounding range (resumed runs).
            k = max(prev // log_freq + 1, int((approx - 0.5 * unit) // log_freq))
            for _ in range(100000):
                if k * log_freq > prev and format_big_number(k * log_freq) == shown:
                    break
                k += 1
            else:
                mismatches += 1
                k = int(round(approx / log_freq))
            prev = k * log_freq
            exact.append(prev)
        df["step"] = exact
        if mismatches:
            print(f"warning: {path}: {mismatches} lines did not match log_freq={log_freq}", file=sys.stderr)
    else:
        print(f"warning: {path}: log_freq unknown, steps are rounded (pass --log-freq)", file=sys.stderr)
    return df, log_freq


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--log-freq", type=int, help="override log_freq (default: read from the log)")
    ap.add_argument("--out", type=Path, default=Path("train_loss.png"))
    ap.add_argument("--smooth", type=int, default=1, help="rolling-mean window in log lines (1 = raw)")
    ap.add_argument("--logy", action="store_true", help="log-scale loss axis")
    ap.add_argument("--title", default="Training loss")
    ap.add_argument("--size", type=float, nargs=2, default=(6.0, 3.6), metavar=("WIDTH", "HEIGHT"), help="inches")
    args = ap.parse_args(argv)

    labels = args.labels or [p.stem for p in args.logs]
    if len(labels) != len(args.logs):
        ap.error("--labels needs one label per log")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    small = min(args.size) < 3
    plt.rcParams["font.size"] = 8 if small else 10
    fig, ax = plt.subplots(figsize=args.size)
    names = list(dict.fromkeys(labels))
    summary, seen = [], {}
    for path, label in zip(args.logs, labels):
        df, freq = parse_log(path, args.log_freq)
        if df.empty:
            print(f"warning: {path}: no 'step: ... loss:' lines found", file=sys.stderr)
            continue
        loss = df["loss"].rolling(args.smooth, min_periods=1).mean() if args.smooth > 1 else df["loss"]
        nth = seen[label] = seen.get(label, 0) + 1
        color = RUN_COLORS[names.index(label) % len(RUN_COLORS)]
        ax.plot(df["step"], loss, lw=1.4 if nth == 1 else 1.1, color=color, ls=AGAIN_STYLES[(nth - 1) % len(AGAIN_STYLES)], label=label if nth == 1 else None)
        if args.smooth > 1:
            ax.plot(df["step"], df["loss"], lw=0.6, alpha=0.25, color=color)
        tail = df["loss"].tail(max(1, len(df) // 10))
        summary.append({
            "label": label, "log": str(path), "log_freq": freq, "lines": len(df),
            "first_step": float(df["step"].iloc[0]), "last_step": float(df["step"].iloc[-1]),
            "first_loss": float(df["loss"].iloc[0]), "final_loss": float(df["loss"].iloc[-1]),
            "min_loss": float(df["loss"].min()), "mean_loss_last_10pct": float(tail.mean()),
        })
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", label) + (f"_{nth}" if nth > 1 else "")
        df.to_csv(args.out.with_name(f"{args.out.stem}_{name}.csv"), index=False)
    if not summary:
        print("error: nothing to plot", file=sys.stderr)
        return 1
    ax.set_xlabel("training step")
    ax.set_ylabel("loss" if small else "loss (mean over log interval)")
    if small:  # "80000" and "100000" would touch
        ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:g}k" if x else "0")
    if args.logy:
        ax.set_yscale("log")
    ax.set_title(args.title, fontsize=10)
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(f"{s['label']}: {s['lines']} points, steps {s['first_step']:.0f}-{s['last_step']:.0f} "
              f"(log_freq={s['log_freq']}), loss {s['first_loss']:.4f} -> {s['final_loss']:.4f} "
              f"(min {s['min_loss']:.4f})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
