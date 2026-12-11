"""Fig. 13 provenance and held-out J3 command comparison, separate from Table XI scores."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from common import Pinned, check, sha, write_json, write_tsv

FIG_13_SHA = "382f2bca6cab630a65161bf3a93f49bcf227f3504c2917618eff11a3a98e8d7c"


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def run(source, image, output):
    check(sha(image) == FIG_13_SHA, "image changed")
    src = Pinned(source)
    out = src.new(output)
    rows = []
    paths = sorted(p for p in src.blobs if p.startswith("data/motor_condition/"))
    check(len(paths) == 40, "missing J3 data")
    for rel in paths:
        df = pd.read_csv(src.path(rel))
        q = df["pos3"].to_numpy()
        command = df[[f"goal_pos{j}" for j in range(1, 6)]].to_numpy()
        check(np.isfinite(command).all() and np.isfinite(q).all(), rel)
        rows.append(dict(file=rel, split=rel.split("/")[-2], restricted=int("_degrade/" in rel),
                         n=len(df), duration_s=df.timestamp.iloc[-1]-df.timestamp.iloc[0],
                         goal_J3_min_rad=command[:, 2].min(), goal_J3_max_rad=command[:, 2].max(),
                         pos_J3_min_rad=q.min(), pos_J3_max_rad=q.max(),
                         current_mean_mA=df.current3.mean(), abs_current_mean_mA=df.current3.abs().mean(),
                         tracking_MAE_rad=abs(q-command[:, 2]).mean(),
                         J3_command_sha256=array_sha(command[:, 2]), command_sha256=array_sha(command)))
    data = pd.DataFrame(rows)
    result = dict(image="https://arxiv.org/html/2607.11734v2/Figs/fig_motor_condition.png",
                  image_sha256=FIG_13_SHA, files=len(data), unique_goal_pos3=int(data.J3_command_sha256.nunique()),
                  unique_goal_pos1_5=int(data.command_sha256.nunique()),
                  duration_ge_25s=int((data.duration_s >= 25).sum()),
                  spans_both_half_radian_ticks=int(((data.pos_J3_min_rad <= -.5) & (data.pos_J3_max_rad >= .5)).sum()),
                  held_out_files=int((data.split == "test").sum()))
    # Fig. 13(b) spans 5–30 s, reaching both +/-0.5 rad ticks repeatedly.
    # Necessary screen only. Keep every qualifying original path; never splice files.
    all_omx = sorted(p for p in src.blobs if p.split("/")[1] in
                     {"force_unlabeled", "force_sensor", "motor_condition", "weight"})
    candidates = []
    for rel in all_omx:
        df = pd.read_csv(src.path(rel), usecols=["pos3", "timestamp"])
        duration = df.timestamp.iloc[-1]-df.timestamp.iloc[0]
        if duration >= 25 and df.pos3.min() <= -.50 and df.pos3.max() >= .50:
            # Count complete crossings, each time the opposite tick is reached.
            levels = np.sign(df.pos3[abs(df.pos3) >= .50].to_numpy())
            candidates.append(dict(file=rel, duration_s=duration, q3_min=df.pos3.min(),
                                   q3_max=df.pos3.max(), transitions=int(np.count_nonzero(np.diff(levels)))))
    result.update(omx_files_scanned=len(all_omx), duration_and_range_candidates=candidates)
    print(result)
    write_tsv(out/"sources.tsv", rows)
    write_json(out/"check.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "image", "new_output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.source, a.image, a.new_output)
