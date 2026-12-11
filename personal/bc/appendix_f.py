"""NeuralActuator v2, Appendix F. Offline interfaces only, no robot I/O.

'goal_pos*' are recorded leader commands, not future observations. NAD alone
does not establish that a file was an original Table XIII demonstration.
"""
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
EMA_FILE = "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b"
LAYERS, WIDTH, HEADS, HISTORY, ACTIONS, EPOCHS = 4, 128, 4, 8, 5, 5000
POS = [f"pos{i}" for i in range(1, 5)] + ["aperture"]
GOALS = [f"goal_pos{i}" for i in range(1, 5)] + ["goal_aperture"]
INPUTS = ["timestamp", *POS, "pos5", *GOALS, "goal_pos5"] + [
    f"{s}{i}" for s in ("current", "vel", "temp", "volts") for i in range(1, 6)
]
VARIANTS = ("position", "force")
DEMO_MASSES = {100, 200, 300, 500}
TRIALS = {"go_up_stay": 400, "pick_place": 500}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_demo(path, expected_sha256):
    """Strict OMX loader. Never use evaluate_actuator's missing-goal fallback."""
    require(sha256(path) == expected_sha256, "CSV hash mismatch")
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f))
    require(len(header) == len(set(header)), "duplicate column")
    missing = set(INPUTS) - set(header)
    require(not missing, f"missing fields: {sorted(missing)}")
    df = pd.read_csv(path, usecols=INPUTS, dtype=np.float64)
    a = df[INPUTS].to_numpy()
    require(len(a) >= HISTORY and np.isfinite(a).all(), "invalid or short demonstration")
    require(np.all(np.diff(df.timestamp) > 0), "time must strictly increase")
    require(not (df[POS + GOALS] == -999).any().any(), "missing position or command")
    return df


@dataclass(frozen=True)
class Pair:
    position: np.ndarray
    force: np.ndarray
    command: np.ndarray
    rows: np.ndarray
    timestamp: np.ndarray

    def __post_init__(self):
        n = len(self.rows)
        require(n > 0 and self.position.shape == (n, HISTORY, 5)
                and self.force.shape == (n, HISTORY, 8)
                and self.command.shape == (n, ACTIONS)
                and self.timestamp.shape == (n,), "incompatible BC dimensions")
        require(np.array_equal(self.position, self.force[:, :, :5]), "inputs do not match")
        for x in (self.position, self.force, self.command, self.rows, self.timestamp):
            require(np.isfinite(x).all(), "nonfinite paired sample")
            x.setflags(write=False)


def make_pair(df, frozen_force):
    """One trajectory at a time. O_t ends at t. No padding or split crossing.

    N-1 is used only when reusing an official force_only stream of that length.
    The timing relation of an NAD goal and an online BC command is unverified.
    """
    f = np.asarray(frozen_force)
    require(f.ndim == 2 and f.shape[1] == 3 and len(f) in (len(df), len(df)-1),
            "unaligned frozen force")
    require(len(f) >= HISTORY and np.isfinite(f).all(), "invalid force")
    t = np.arange(HISTORY-1, len(f))
    rows = t[:, None] - np.arange(HISTORY-1, -1, -1)
    q = df[POS].to_numpy()
    g = df[GOALS].to_numpy()
    return Pair(q[rows], np.concatenate((q[rows], f[rows]), axis=2),
                g[t], t, df.timestamp.to_numpy()[t])


def force_statistic(forces):
    """Eq. (31). A trajectory diagnostic in N², never added to the BC loss."""
    f = np.asarray(forces, dtype=np.float64)
    require(f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and np.isfinite(f).all(),
            "nonempty finite T x 3 forces required")
    return float(np.sum(f**2, axis=1).mean())


def squared_error(pred, command):
    """Appendix F per-example sum over 5 coordinates. No batch reduction here."""
    require(pred.shape == command.shape and pred.ndim == 2 and pred.shape[-1] == ACTIONS,
            "BC output must be batch x 5")
    return ((pred - command)**2).sum(axis=1)


def trial_summary(records, criterion_sha256):
    """Tabulate adjudicated hardware trials, never infer success from telemetry.

    This helper explicitly takes 40 labels per task and variant. Without the
    author's trial manifest this allocation is conditional, not an assertion.
    """
    require(len(criterion_sha256) == 64 and all(c in '0123456789abcdef' for c in criterion_sha256),
            "need success rule digest")
    groups = {(task, v): [] for task in TRIALS for v in VARIANTS}
    seen = set()
    for row in records:
        key = row["task"], row["variant"]
        require(key in groups and row["grams"] == TRIALS[key[0]], "unexpected trial condition")
        require(row["hardware"] is True and row["criterion_sha256"] == criterion_sha256,
                "unverified hardware outcome or rule")
        require(row["trial_id"] and row["trial_id"] not in seen, "duplicate trial")
        require(type(row["success"]) is bool, "human-adjudicated binary outcome required")
        seen.add(row["trial_id"])
        groups[key].append(row["success"])
    require(all(len(g) == 40 for g in groups.values()), "incomplete hardware trial manifest")
    return [{"task": k[0], "grams": TRIALS[k[0]], "variant": k[1], "n": len(g),
             "successes": sum(g), "rate": sum(g)/len(g)} for k, g in groups.items()]
