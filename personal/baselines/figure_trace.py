"""Use the fixed two Fig. 10 current matches without selecting a checkpoint by proximity."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import Pinned, PHASE, REV, check, sha, tsv, write_json, write_tsv
from identify import figure, geometry, OUTPUTS, INPUTS, FIG_HASH
from torque import associations

FIG_TRACES = ("force_x_minus", "force_y_minus")


def run(src, measured, mjx, png, match):
    src = Pinned(src)
    img = figure(png)
    meta = json.loads((match/"identification.json").read_text())
    check(meta["sha256"] == FIG_HASH and meta["horizon"] == 500, "unknown reference")
    sensor = "checkpoints/omx_force_sensor.pkl"
    src.path(sensor, "edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776")
    src.path("infer_actuator.py")
    src.path("evaluate_actuator.py")
    cfg = src.cfg("force_sensor")
    history = {r["task"]: r for r in tsv(PHASE / "supplement_20261210/tables/artifacts.tsv")}
    rows, traces, comparisons, distances = [], [], [], []
    for k, task in enumerate(FIG_TRACES):
        file = cfg["test_datasets"][task]
        half = ("upper", "lower")[k]
        check(file == meta["two_nearest"][half+"_scale"][0]["file"], "image/trace mismatch")
        data = pd.read_csv(src.path(file, history[task]["csv_sha256"]))
        n = len(data)-1
        cpu, direct = mjx / (task+".npz"), measured / (task+".npz")
        check(sha(direct) == history[task]["force_only_sha256"], "measured trace changed")
        src.files["R1-D/"+direct.name] = sha(direct)
        src.files["new_MJX/"+cpu.name] = sha(cpu)
        old = src.r1("force_sensor", task, file)
        t = data.timestamp.to_numpy()[:500]
        current = data[[f"current{j}" for j in range(1, 5)]].to_numpy()[:500]
        with np.load(cpu, allow_pickle=False) as a, np.load(direct, allow_pickle=False) as b:
            for obj in a, b:
                check(obj["tau"].shape == (n, 5) and np.isfinite(obj["tau"]).all(), "invalid torque")
                for key in "gt_q", "force_gt":
                    np.testing.assert_array_equal(obj[key], old[key])
            for field, subset, unit in (("sim_q", np.s_[:, :4], "rad"), ("sim_q", np.s_[:, 4], "m"),
                                        ("force_pred", np.s_[:], "N"), ("gate", np.s_[:], "probability")):
                diff = np.abs(a[field][subset]-old[field][subset])
                comparisons.append(dict(task=task, n=n, field=field, unit=unit,
                                        cpu_infer_vs_R1_gpu_mean_abs=diff.mean(),
                                        cpu_infer_vs_R1_gpu_max_abs=diff.max()))
            tau = a["tau"][:500, :4]
            teacher = b["tau"][:500, :4]
        for mode, out in (("MJX_infer_CPU", tau), ("measured_R1-D", teacher)):
            rows.extend(associations(current, out, task, mode))
        for j in range(4):
            for signal, axes, values in (("current_mA", INPUTS, current), ("MJX_tau", OUTPUTS, tau)):
                dist = geometry(img, axes[k][j])(values[:, j])
                distances.append(dict(half=half, task=task, joint=j+1, signal=signal, n=len(dist),
                                      mean_px=dist.mean(), p95_px=np.percentile(dist,95), max_px=dist.max()))
        for ix in range(500):
            traces.append(dict(task=task, index0=ix, timestamp_s=t[ix],
                               **{f"current{j+1}_mA": x for j, x in enumerate(current[ix])},
                               **{f"MJX_tau{j+1}": x for j, x in enumerate(tau[ix])}))
        log = (mjx / (task+".txt")).read_text()
        check("Predictions saved" in log, "incomplete author inference log")
        (match / (task+".txt")).write_text(log.replace(str(mjx.resolve()), "$MJX_REF")
                                          .replace(str(src.src.parents[2]), "$RUNS"))
    write_tsv(match / "currents.tsv", rows)
    write_tsv(match / "trace.tsv", traces)
    write_tsv(match / "comparison.tsv", comparisons)
    write_tsv(match / "distance.tsv", distances)
    write_json(match / "check.json", dict(kind="official_direct", author=REV, parameter_field="params",
                config="configs/force_sensor.yaml", checkpoint=sensor,
                input_identification="Fig. 10 first 500 steps via raster input only",
                paper_snapshot_verified=False, rollout_steps=sum(v["n"] for v in comparisons[::4]),
                compared_steps=1000, output_ticks=OUTPUTS, sha256=src.files))
    print("Figure 10. ", distances)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "measured", "mjx", "png", "match"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source, a.measured, a.mjx, a.png, a.match)
