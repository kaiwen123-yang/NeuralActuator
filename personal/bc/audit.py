"""Read-only NAD, frozen front-end and Appendix F interface checks on existing R1-D."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml
from .appendix_f import (SOURCE, POS, GOALS, EMA_FILE, VARIANTS, make_pair, read_demo,
                         squared_error, force_statistic, require, sha256)
from .policy import TransformerProbe

KIT = Path(__file__).resolve().parents[2]
CONFIG_HASH = "661dcce5c756e32e6eca565d11f26ac1c4b3333655b793183659bd7784cfad69"


def write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recorded_width_check(angles):
    """Vectorized default get_width in pinned dxl_arm.py:422–424,1433–1439.

    Only check agreement with stored values. Do not rewrite a single label.
    """
    x = np.pi / .029 * (angles - .019)
    return 2*np.sqrt(25**2 - 15**2*np.sin(x)**2 + 15*np.cos(x)) - 2*2.5


def survey(src, out):
    expected = {s.split()[1]: s.split()[0]
                for s in (KIT/"csv_git_blobs.txt").read_text().splitlines()}
    entries = []
    for path in sorted((src/"data/weight").glob("*/*/*.csv")):
        rel = path.relative_to(src).as_posix()
        b = path.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
        require(expected[rel] == blob, f"unexpected NAD file {rel}")
        digest = sha256(path)
        df = read_demo(path, digest)
        fz = pd.read_csv(path, usecols=["force_z"])["force_z"]
        require(np.isfinite(fz).all(), f"invalid label {rel}")
        q, g = df[POS].to_numpy(), df[GOALS].to_numpy()
        gm = recorded_width_check(df.goal_pos5.to_numpy())
        qm = recorded_width_check(df.pos5.to_numpy())
        mass = re.search(r"object_(\d+)g", rel)
        entries.append(dict(source=rel, sha256=digest, split=path.parent.name,
            grams=int(mass.group(1)) if mass else 0, n=len(df),
            duration_s=round(float(df.timestamp.iloc[-1] - df.timestamp.iloc[0]), 6),
            fz_values_N="|".join(map(str, sorted(set(fz)))),
            rows_all5_equal_feedback=int(np.all(q == g, axis=1).sum()),
            rows_all5_equal_next_feedback=int(np.all(q[1:] == g[:-1], axis=1).sum()),
            aperture_min=float(q[:, 4].min()), aperture_max=float(q[:, 4].max()),
            goal_aperture_min=float(g[:, 4].min()), goal_aperture_max=float(g[:, 4].max()),
            negative_goals=int((g[:, 4] < 0).sum()), negative_readings=int((q[:, 4] < 0).sum()),
            get_width_goal_abs_min=float(np.abs(gm-g[:, 4]).min()),
            get_width_reading_abs_min=float(np.abs(qm-q[:, 4]).min())))
    require(len(entries) == 90 and len({r["sha256"] for r in entries}) == 90,
            "weight tree differs from audited version")
    write_table(out/"commands.tsv", entries)
    return {"files": len(entries), "splits": dict(Counter(r["split"] for r in entries)),
            "files_per_g": dict(Counter(r["grams"] for r in entries)),
            **{k: sum(r[k] for r in entries) for k in ("n", "negative_goals", "negative_readings",
                "rows_all5_equal_feedback", "rows_all5_equal_next_feedback")},
            "aperture_in_csv": [min(r["aperture_min"] for r in entries),
                                max(r["aperture_max"] for r in entries)],
            "goal_aperture_in_csv": [min(r["goal_aperture_min"] for r in entries),
                                     max(r["goal_aperture_max"] for r in entries)],
            "get_width_goal_min_abs_diff": min(r["get_width_goal_abs_min"] for r in entries),
            "get_width_reading_min_abs_diff": min(r["get_width_reading_abs_min"] for r in entries)}


def fingerprint(params):
    h = hashlib.sha256()
    for name, a in jax.tree_util.tree_leaves_with_path(params):
        x = np.ascontiguousarray(a)
        h.update(str((name, x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def frozen_probe(src, cfg, path, force, params, model, norm):
    """Tiny CPU replay. No training, no replacement of the cached full predictions."""
    import evaluate_actuator as ev
    from infer_actuator import _build_force_only
    d = ev.load_csv_data(path, float(cfg.get("current_lowpass_alpha", 0.)))
    # Through index 15 there are eight BC observations with full 9-frame context.
    xs = np.array([ev.build_features(d["goal_positions"][i], d["positions"][i],
                         d["aperture"][i]*1000., d["currents"][i], d["velocities"][i],
                         d["volts"][i], d["temps"][i], d["goal_aperture"][i])
                   for i in range(16)], dtype=np.float32)
    require(xs.shape == (16, 36), "wrong actuator input")
    front, _ = _build_force_only(model, cfg, norm, "omx")
    _, f, _, _ = front(params, jnp.zeros((8, 36)), jnp.asarray(xs))
    cpu = np.asarray(f)
    require(cpu.shape == (16, 3) and np.isfinite(cpu).all(), "invalid CPU output")
    reference = force[:16]
    close = np.isclose(cpu, reference, rtol=1e-4, atol=1e-5)
    with tempfile.TemporaryDirectory(prefix="prefix-") as td:
        # A byte-exact CSV prefix. The official CLI uses N-1 rows.
        clip, result = Path(td)/"prefix.csv", Path(td)/"force.npz"
        clip.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:18]))
        cli = [sys.executable, "-B", "infer_actuator.py", "--robot", "omx",
               "--checkpoint", "checkpoints/omx_weight_all_ema.pkl", "--config",
               "configs/weight_all.yaml", "--csv", str(clip), "--force_only",
               "--out", str(result)]
        subprocess.run(cli, check=True, cwd=src, stdout=subprocess.PIPE)
        with np.load(result, allow_pickle=False) as data:
            np.testing.assert_array_equal(cpu, data["force_pred"])
        return {"rtol": 1e-4, "atol_N": 1e-5, "components": int(close.size),
                "within_tolerance": bool(close.all()), "outside_count": int((~close).sum()),
                "max_abs_N": float(np.abs(cpu-reference).max()),
                "mean_abs_N": float(np.abs(cpu-reference).mean()),
                "cpu_cli_exact": True, "prefix_sha256": sha256(clip)}



def pairing(src, measured, out):
    cached = json.loads((KIT/"reports/phase1/supplement_20261210/raw/paired.json").read_text())
    require(cached["rev"] == SOURCE, "wrong R1-D upstream")
    rows, samples, controls = [], [], {}
    for r in cached["results"]:
        if r["group"] != "weight_all":
            continue
        task = r["task"]
        require(r["checkpoint_sha256"] == EMA_FILE, "wrong cached force checkpoint")
        df = read_demo(src/r["source"], r["csv_sha256"])
        measured_file = measured/(task+".npz")
        simulated_file = src/"outputs/weight_all_rollouts"/(task+"_rollout.npz")
        require(sha256(measured_file) == r["force_only"]["npz_sha256"] and
                sha256(simulated_file) == r["rollout"]["npz_sha256"], "changed force stream")
        with np.load(measured_file, allow_pickle=False) as archive:
            require("sim_q" not in archive, "expected telemetry-only forward pass")
            f = archive["force_pred"]
        with np.load(simulated_file, allow_pickle=False) as archive:
            require("sim_q" in archive, "expected MJX rollout")
            rollout = archive["force_pred"]
        require(len(df)-1 == len(f) == len(rollout) == r["n"], "time axis mismatch")
        pair = make_pair(df, f)
        np.testing.assert_array_equal(pair.command, df[GOALS].to_numpy()[7:-1])
        np.testing.assert_array_equal(pair.force[:, -1, 5:], f[7:])
        np.testing.assert_array_equal(pair.position[:, 0], df[POS].to_numpy()[:-8])
        np.testing.assert_array_equal(pair.position[:, -1], df[POS].to_numpy()[7:-1])
        rows.append(dict(task=task, source=r["source"], n_steps=len(f),
            paired_windows=len(pair.rows), first_t=int(pair.rows[0]), last_t=int(pair.rows[-1]),
            all_force_contexts_full=int((pair.rows >= 15).sum()),
            measured_stat_N2=force_statistic(f), rollout_stat_N2=force_statistic(rollout),
            csv_sha256=r["csv_sha256"], measured_sha256=sha256(measured_file),
            rollout_sha256=sha256(simulated_file)))
        if task in ("go_up_stay_400g", "pick_place_500g"):
            controls[task] = (src/r["source"], f)
            for ix in (8, -1):  # First t>=15, then final complete telemetry window
                samples.append((task, int(pair.rows[ix]), pair.position[ix], pair.force[ix],
                                pair.command[ix]))
    require(len(rows) == 9 and len(controls) == 2, "missing R1 payload evidence")
    write_table(out/"windows.tsv", rows)
    return rows, samples, controls


def probe(src, samples, controls):
    config = src/"configs/weight_all.yaml"
    weight = src/"checkpoints/omx_weight_all_ema.pkl"
    require(sha256(config) == CONFIG_HASH and sha256(weight) == EMA_FILE,
            "refuse unverified checkpoint/config")
    cfg = yaml.safe_load(config.read_text())
    cfg["use_ema_params"] = False  # exactly as the archived R1-D invocation
    sys.path.insert(0, str(src))
    import evaluate_actuator as ev
    model, params, history, features, norm = ev.load_model(weight, cfg)
    require(history == 8 and features == 36 and norm is not None, "not the locked front end")
    before = fingerprint(params)
    replay = {t: frozen_probe(src, cfg, p, f, params, model, norm)
              for t, (p, f) in controls.items()}
    # Fixture values only, deliberately isolated from the training interface.
    fixture = dict(d_ff=cfg["d_ff"], gated_attention=cfg["use_gated_attention"],
                   dropout=cfg["dropout_rate"], pooling=cfg["pool_type"])
    key = jax.random.key(0)
    commands = jnp.asarray(np.stack([s[4] for s in samples]))
    result = {}
    for j, variant in enumerate(VARIANTS):
        x = jnp.asarray(np.stack([s[2+j] for s in samples]))
        layer = TransformerProbe(variant, **fixture)
        probe_params = layer.init(key, x)
        def run(p):
            y = layer.apply(p, jax.lax.stop_gradient(x))
            return squared_error(y, commands).sum(), y
        (loss, output), grads = jax.value_and_grad(run, has_aux=True)(probe_params)
        require(np.isfinite(loss) and np.isfinite(output).all() and
                all(np.isfinite(g).all() for g in jax.tree.leaves(grads)), "nonfinite BC probe")
        result[variant] = {"x": list(x.shape), "y": list(output.shape),
                           "finite_forward_and_gradient": True, "parameter_updates": 0}
    after = fingerprint(params)
    require(before == after and sha256(weight) == EMA_FILE, "front end changed")
    return dict(replayed_prefix=16, cpu_vs_cached_gpu=replay,
                model_file=weight.name, file_sha256=EMA_FILE, config_sha256=CONFIG_HASH,
                file_key="params", use_ema_params=False, frontend_leaf_hash_before=before,
                frontend_leaf_hash_after=after, frontend_history_plus_current=[history + 1, features],
                fixture_source="OMX weight_all.yaml + models/transformer.py, shape checks only",
                fixture=fixture, fixture_seed=0, samples=[[s[0], s[1]] for s in samples],
                probe_only=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("r1", type=Path)
    p.add_argument("measured", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    src = args.r1.resolve()/"upstream/NeuralActuator"
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
    require(rev == SOURCE, "unverified upstream")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "."], cwd=src, check=True)
    require(jax.default_backend() == "cpu", "use JAX_PLATFORMS=cpu")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    commands = survey(src, out)
    rows, samples, controls = pairing(src, args.measured.resolve(), out)
    print("Verified NAD command fields", commands, flush=True)
    result = dict(scope="paper_reconstruction / interface only", upstream=rev,
                  nad_weight=commands, reused_force_steps=sum(r["n_steps"] for r in rows),
                  paired_windows=sum(r["paired_windows"] for r in rows),
                  full_context_windows=sum(r["all_force_contexts_full"] for r in rows),
                  engineering=probe(src, samples, controls),
                  bc_training_started=False, hardware_trials=None,
                  table_xiii_success_rates=None, strict_reproduction=False)
    (out/"bc.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["engineering"], ensure_ascii=False))


if __name__ == "__main__":
    main()
