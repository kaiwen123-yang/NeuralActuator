"""Fig. 10 independent diagnostic. No physical torque targets exist on OMX."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import Pinned, PHASE, REV, check, sha, tsv, write_json, write_tsv


TRACES = ("go_up_stay_400g", "pick_place_500g")
WEIGHT = "checkpoints/omx_weight_all_ema.pkl"
WEIGHT_HASH = "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b"


def associations(i, tau, task, mode):
    rows = []
    for j in range(4):
        x, y = i[:, j], tau[:, j]
        r = np.corrcoef(x, y)[0, 1]
        # Summarize observed within-current dispersion. No rounding or binning.
        groups = pd.DataFrame(dict(current=x, torque=y)).groupby("current").torque
        replicated = groups.count() > 1
        rows.append(dict(task=task, mode=mode, joint=j+1, steps=len(y), pearson_r=r,
            current_mA_min=x.min(), current_mA_max=x.max(),
            tau_min=y.min(), tau_max=y.max(), clipped=int((abs(y) >= 5.).sum()),
            repeated_levels=int(replicated.sum()),
            repeated_steps=int(groups.count()[replicated].sum()),
            max_span_same_mA=(groups.max()-groups.min())[replicated].max()))
    return rows


def run(src, measured, mjx, dest):
    inputs = Pinned(src)
    out = inputs.new(dest)
    inputs.path(WEIGHT, WEIGHT_HASH)
    inputs.path("infer_actuator.py")
    inputs.path("evaluate_actuator.py")
    cfg = inputs.cfg("weight_all")
    check(not cfg["use_residual_torque"], "unexpected residual parameterization")
    history = {r["task"]: r for r in tsv(PHASE / "supplement_20261210/tables/artifacts.tsv")}
    rows = []
    for task, h in history.items():
        group = "weight_all" if h["checkpoint"] == Path(WEIGHT).name else "force_sensor"
        check(h["checkpoint"] in [Path(WEIGHT).name, "omx_force_sensor.pkl"], "unknown input")
        rel = inputs.cfg(group)["test_datasets"][task]
        file = inputs.path(rel, h["csv_sha256"])
        df = pd.read_csv(file)
        i = df[[f"current{k}" for k in range(1, 5)]].to_numpy()[:-1]
        n = len(i)
        check(n == int(h["n"]) and np.isfinite(i).all(), "invalid current input")
        old = inputs.r1(group, task, rel)
        measured_file = measured / (task+".npz")
        check(sha(measured_file) == h["force_only_sha256"], "measured trace changed")
        with np.load(measured_file, allow_pickle=False) as z:
            check("sim_q" not in z and z["tau"].shape == (n, 5) and np.isfinite(z["tau"]).all(),
                  "invalid force_only trace")
            np.testing.assert_array_equal(z["force_gt"], old["force_gt"])
            rows.extend(associations(i, z["tau"][:, :4], task, "measured_R1-D"))
            inputs.files["R1-D/"+measured_file.name] = h["force_only_sha256"]
    check(len(rows) == 84 and sum(r["steps"] for r in rows[::4]) == 15037, "incomplete R1-D")
    comparison = []
    for task in TRACES:
        rel = cfg["test_datasets"][task]
        df = pd.read_csv(inputs.path(rel))
        i = df[[f"current{k}" for k in range(1, 5)]].to_numpy()[:-1]
        old = inputs.r1("weight_all", task, rel)
        file = mjx / (task+".npz")
        inputs.files["new_MJX/"+file.name] = sha(file)
        with np.load(file, allow_pickle=False) as z:
            check(z["tau"].shape == (len(i), 5) and all(np.isfinite(z[k]).all() for k in z.files),
                  "invalid new MJX trace")
            for key in ("gt_q", "force_gt"):
                np.testing.assert_array_equal(z[key], old[key])
            for key, part, unit in (("sim_q", np.s_[:, :4], "rad"), ("sim_q", np.s_[:, 4], "m"),
                                    ("force_pred", np.s_[:], "N"), ("cond", np.s_[:], "score"),
                                    ("gate", np.s_[:], "probability")):
                err = abs(z[key][part]-old[key][part])
                comparison.append(dict(task=task, field=key, unit=unit, n=len(i),
                                        cpu_infer_vs_R1_gpu_mean_abs=err.mean(),
                                        cpu_infer_vs_R1_gpu_max_abs=err.max()))
            rows.extend(associations(i, z["tau"][:, :4], task, "MJX_infer_CPU"))
        # Retain complete output, including CUDA plugin messages generated on a CPU run.
        log = (mjx / (task+".txt")).read_text()
        check("Predictions saved" in log, "incomplete author inference log")
        (out / (task+".txt")).write_text(log.replace(str(mjx.resolve()), "$MJX")
                                       .replace(str(inputs.src.parents[2]), "$RUNS"))
    write_tsv(out/"currents.tsv", rows)
    write_tsv(out/"comparison.tsv", comparison)
    write_json(out/"check.json", dict(kind="official_direct", author=REV, exact_figure_trials=False,
           platform="JAX CPU", mode="infer_actuator.py default OMX rollout", weights=WEIGHT,
           parameter_field="params", data_dt=cfg["data_dt"], substeps=cfg["sim_step_size"],
           new_traces=list(TRACES), rollout_steps=sum(r["steps"] for r in rows[84::4]),
           measured_reused=21, measured_steps=15037, sha256=inputs.files))
    print("Fig. 10 diagnostic", [(r["task"], r["joint"], r["pearson_r"]) for r in rows[84:]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "measured", "mjx", "new_output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source, a.measured, a.mjx, a.new_output)
