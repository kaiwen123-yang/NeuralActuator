"""paper_reconstruction — arXiv:2607.11734v2 Eq. 4, IV-D, Table VII.

The public adapted observer gain, friction/backlash law, filters and contact
decision protocol are missing. Their corresponding scores must stay null.
No training of network parameters. No tuning against paper targets.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import pandas as pd

from common import Pinned, PHASE, REV, check, tsv, write_json, write_tsv


TASKS = (["go_up_stay_%dg" % g for g in (200, 300, 400)] +
         ["pick_place_%dg" % g for g in (200, 300, 400, 500)])
PAPER = {
    "ID-Linear": [1.37, 1.81, 2.30, .72, .95, 1.22, 1.47, 1.41],
    "ID-Friction": [1.06, 1.59, 2.15, .62, .82, 1.10, 1.31, 1.23],
    "GMO": [.58, .66, 1.23, .33, .47, .63, .75, .66],
    "NeuralActuator": [.12, .20, .07, .24, .00, .19, .05, .12],
}
FREE = ("no_load_no_gripper", "no_load_with_gripper")


def load(file):
    df = pd.read_csv(file)
    time = df.timestamp.to_numpy(dtype=float)
    q, v, i = [df[[f"{stem}{j}" for j in range(1, 5)]].to_numpy(dtype=float)
               for stem in ("pos", "vel", "current")]
    finger = df.aperture.to_numpy(dtype=float) * .001
    raw = df[["force_x", "force_y", "force_z"]].to_numpy(dtype=float)
    check(all(np.isfinite(x).all() for x in (time, q, v, i, finger, raw)), f"nonfinite {file.name}")
    check(np.all(np.diff(time) > 0), "timestamps must be strictly increasing within the file")
    return time, q, v, i * .001, finger, raw


class Dynamics:
    """Four-arm-coordinate subspace of the unmodified published OMX MJCF."""
    def __init__(self, src):
        src.path("robot/open_manipulator_x.xml")
        self.m = mj.MjModel.from_xml_path(str(src.path("robot/scene.xml")))
        self.m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        self.d = mj.MjData(self.m)
        self.ee = self.m.body("end_effector_target").id
        check(self.m.nv == self.m.nq == 6 and
              [self.m.joint(j).name for j in range(4)] == [f"joint{j}" for j in range(1, 5)],
              "OMX arm coordinates unavailable")
        self.M = np.empty((6, 6))
        self.J = np.empty((3, 6))
        self.tau = np.empty(6)
        self.g = np.empty(6)
        self.max_id_check = 0.

    def inverse(self, q, v, acc, aperture, spatial=False):
        """Eq. 4 as M @ qdd + qfrc_bias. Do not inject passive or constraint torques."""
        m, d = self.m, self.d
        torque = np.empty_like(q)
        if spatial:
            jac = np.empty((len(q), 3, 4))
            inertia = np.empty((len(q), 4, 4))
            gravity = np.empty_like(q)
        for k in range(len(q)):
            d.qpos[:4], d.qpos[4:] = q[k], aperture[k]
            d.qvel[:4], d.qvel[4:] = v[k], 0.
            mj.mj_fwdPosition(m, d)
            mj.mj_fwdVelocity(m, d)
            mj.mj_fullM(m, d, self.M)
            torque[k] = self.M[:4, :4] @ acc[k] + d.qfrc_bias[:4]
            if spatial:
                mj.mj_jacBody(m, d, self.J, None, self.ee)
                jac[k] = self.J[:, :4]
                inertia[k] = self.M[:4, :4]
                # Independent RNE route. MuJoCo's mj_rne excludes armature.
                d.qacc[:4], d.qacc[4:] = acc[k], 0.
                mj.mj_rne(m, d, 1, self.tau)
                rne = self.tau[:4] + m.dof_armature[:4] * acc[k]
                self.max_id_check = max(self.max_id_check, float(abs(rne-torque[k]).max()))
                d.qvel[:] = 0.
                mj.mj_fwdVelocity(m, d)
                gravity[k] = d.qfrc_bias[:4]
        return (torque, jac, inertia, gravity) if spatial else torque

    def momentum_inputs(self, q, v, aperture, inertia, gravity):
        """De Luca & Mattone 2005, equations (3)–(4). No acceleration dependence."""
        p = np.einsum("tij,tj->ti", inertia, v)
        alpha = gravity.copy()
        step = np.cbrt(np.finfo(float).eps)
        for t in range(len(q)):
            self.d.qpos[:4], self.d.qpos[4:] = q[t], aperture[t]
            for j in range(4):
                energy = []
                for sign in (-1., 1.):
                    self.d.qpos[j] = q[t, j] + sign*step
                    mj.mj_fwdPosition(self.m, self.d)
                    mj.mj_fullM(self.m, self.d, self.M)
                    energy.append(.5 * (v[t] @ self.M[:4, :4] @ v[t]))
                self.d.qpos[j] = q[t, j]
                alpha[t, j] -= (energy[1] - energy[0]) / (2*step)
        return p, alpha


def fit(currents, targets):
    """Unconstrained, per-axis, equal-frame OLS on measured free-motion training only."""
    rows = []
    for j in range(4):
        x, y = currents[:, j], targets[:, j]
        design = np.column_stack((x, np.ones(len(x))))
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        check(rank == 2, f"current not identifiable on J{j+1}")
        residual = y - design @ coef
        np.testing.assert_allclose(design.T @ residual / len(x), 0., atol=1e-10)
        rows.append(dict(joint=j+1, Kt_Nm_A=coef[0], b_Nm=coef[1],
                         pearson_r=np.corrcoef(x, y)[0, 1], rms_residual_Nm=np.sqrt(np.mean(residual**2)),
                         mean_abs_residual_Nm=np.mean(abs(residual))))
    return rows


def calibrate(inputs, dyn):
    i, tau, hashes = [], [], []
    for group in FREE:
        for rel in inputs.cfg(group)["datasets"]:
            check("/train/" in rel and rel.startswith("data/force_unlabeled/"), rel)
            t, q, v, cur, ap, raw = load(inputs.path(rel))
            check(not np.where(raw == -999, 0., raw).any(), "nonzero label in free set")
            hashes.append(inputs.files[rel])
            i.append(cur)
            tau.append(dyn.inverse(q, v, np.gradient(v, t, axis=0), ap))
    check(len(set(hashes)) == len(hashes) == 80, "calibration duplicates or missing files")
    cur, torque = np.vstack(i), np.vstack(tau)
    return fit(cur, torque), len(cur), set(hashes)


def cartesian(jac, tau_ext):
    jt = jac.swapaxes(1, 2)
    inverse = np.linalg.pinv(jt)
    force = np.einsum("tij,tj->ti", inverse, tau_ext)
    check(np.isfinite(force).all(), "nonfinite pseudoinverse")
    return force


def with_friction(tau_id, tau_linear, signed_actuation_correction):
    """Only the known residual algebra. No guess of the missing Stribeck/backlash law."""
    check(signed_actuation_correction is not None, "need signed effective torque correction from original law")
    correction = np.asarray(signed_actuation_correction)
    check(correction.shape == tau_linear.shape and np.isfinite(correction).all(), "invalid correction")
    return tau_id - (tau_linear + correction)


def observer(p, p0, integral_alpha_minus_act_minus_r, diagonal_gain):
    """[11] Eq. 5. Integration and gain must be provided by the missing adaptation."""
    check(diagonal_gain is not None and integral_alpha_minus_act_minus_r is not None,
          "need the original tuned gain and the integrated feedback term")
    gain = np.asarray(diagonal_gain)
    check(gain.shape == (4,) and np.isfinite(gain).all() and np.all(gain > 0.), "invalid diagonal gain")
    check(np.shape(integral_alpha_minus_act_minus_r) == p.shape and np.shape(p0) == (4,),
          "invalid observer input")
    return gain*(p - p0 + integral_alpha_minus_act_minus_r)


def metrics(f, target, mask):
    if not mask.any():
        return dict(xyz_N=None, Fx_N=None, Fy_N=None, Fz_N=None, mean_norm_N=None, p95_norm_N=None)
    err = abs(f[mask] - target[mask])
    norm = np.linalg.norm(f[mask], axis=1)
    return dict(xyz_N=float(err.mean()), Fx_N=err[:, 0].mean(), Fy_N=err[:, 1].mean(),
                Fz_N=err[:, 2].mean(), mean_norm_N=norm.mean(), p95_norm_N=np.percentile(norm, 95))


def task_eval(inputs, dyn, group, task, rel, k, b, store):
    t, q, v, cur, ap, raw = load(inputs.path(rel))
    if group == "weight_all":
        category = "payload" if task in TASKS else "empty"
    else:
        category = "sensor_ref" if group == "force_sensor" else "free"
    old = inputs.r1(group, task, rel) if group not in FREE else None
    if old is not None:
        np.testing.assert_array_equal(old["force_gt"], np.where(raw[:-1] == -999., 0., raw[:-1]).astype("f4"))
    for window in (100, len(t)-1):
        s = slice(0, window)
        target = np.where(raw[s] == -999, 0., raw[s]).astype(np.float32)
        label = np.linalg.norm(target, axis=1) > .01
        if category != "payload":
            check(not label.any(), "a reference contains loading")
        # Each window is cut first: even the final one-sided derivative stays inside it.
        acc = np.gradient(v[s], t[s], axis=0)
        tau, jac, M, gravity = dyn.inverse(q[s], v[s], acc, ap[s], spatial=True)
        act = cur[s]*k + b
        f = cartesian(jac, tau-act)
        singular = np.linalg.svd(jac, compute_uv=False)
        has_rank = np.linalg.matrix_rank(jac) == 3
        horizon = "100" if window == 100 else "full"
        store["checks"].append(dict(group=group, task=task, horizon=horizon, steps=window,
            rank_deficient=int((~has_rank).sum()), min_singular=float(singular[:, -1].min()),
            max_condition=float(np.max(singular[:, 0]/singular[:, -1])),
            rms_qdd_rad_s2=float(np.sqrt(np.mean(acc**2))), rms_armature_Nm=float(np.sqrt(np.mean((acc*dyn.m.dof_armature[:4])**2))),
            rms_inertia_Nm=float(np.sqrt(np.mean(np.einsum("tij,tj->ti", M, acc)**2))),
            rms_linear_Nm=float(np.sqrt(np.mean(act**2)))))
        if horizon == "100" and category in ("payload", "empty"):
            p, alpha = dyn.momentum_inputs(q[s], v[s], ap[s], M, gravity)
            check(np.isfinite(p).all() and np.isfinite(alpha).all(), "invalid GMO inputs")
            for j in range(4):
                store["gmo"].append(dict(task=task, joint=j+1, steps=window, p0_Nms=p[0,j],
                    rms_p_Nms=np.sqrt(np.mean(p[:,j]**2)), rms_alpha_Nm=np.sqrt(np.mean(alpha[:,j]**2)),
                    rms_alpha_minus_act_Nm=np.sqrt(np.mean((alpha[:,j]-act[:,j])**2)), gain=None))
            for idx in range(window):
                store["prefix"].append(dict(task=task, index0=idx, seconds=t[idx], labeled=int(label[idx]),
                    ref_z_N=target[idx,2], ID_Fx_N=f[idx,0], ID_Fy_N=f[idx,1], ID_Fz_N=f[idx,2],
                    NA_Fx_N=old["force_pred"][idx,0], NA_Fy_N=old["force_pred"][idx,1],
                    NA_Fz_N=old["force_pred"][idx,2], NA_gate=old["gate"][idx]))
        for method, pred in [("ID-Linear", f)] + ([] if old is None else [("NeuralActuator", old["force_pred"][s])]):
            gate = None if method != "NeuralActuator" else old["gate"][s] > .5
            masks = {"all": np.ones(window, bool)}
            if category == "payload":
                masks.update(labeled=label, unmarked=~label)
            for segment, mask in masks.items():
                row = dict(group=group, category=category, task=task, horizon=horizon, method=method,
                           segment=segment, n=int(mask.sum()), label_pos=int(label[mask].sum()),
                           z_missing=int((raw[s][mask,2] == -999).sum()),
                           gate_open=None if gate is None else int(gate[mask].sum()),
                           **metrics(pred, target, mask))
                if not mask.any():
                    row["gate_open"] = None
                store["scores"].append(row)
                if mask.any() and ((category != "payload" and segment == "all") or segment == "unmarked"):
                    key = (category if segment == "all" else "unmarked", horizon, method)
                    store["zero"].setdefault(key, []).append((pred[mask], row["gate_open"]))


def paper_cells(scores):
    rows = []
    previous = {r["task"]: float(r["xyz_N"]) for r in tsv(PHASE/"r1/tasks.tsv")
                if r["group"] == "weight_all" and r["window"] == "100"}
    for method, refs in PAPER.items():
        values = {r["task"]: r["xyz_N"] for r in scores if r["category"] == "payload"
                  and r["method"] == method and r["horizon"] == "100" and r["segment"] == "all"}
        if values:
            check(set(values) == set(TASKS), "incomplete Table VII task set")
            if method == "NeuralActuator":
                for task in TASKS:
                    np.testing.assert_allclose(values[task], previous[task], atol=1e-7)
            values["mean"] = float(np.mean([values[task] for task in TASKS]))
        for task, ref in zip(TASKS+["mean"], refs):
            value = values.get(task)
            kind = ("official_R1" if method == "NeuralActuator" else
                    "paper_reconstruction" if method == "ID-Linear" else "missing_protocol")
            rows.append(dict(method=method, task=task, kind=kind, paper_N=ref, result_N=value,
                             result_minus_paper_N=None if value is None else value-ref))
    return rows


def run(src, dest):
    inputs = Pinned(src)
    out = inputs.new(dest)
    dyn = Dynamics(inputs)
    fit_rows, n, hashes = calibrate(inputs, dyn)
    k = np.array([r["Kt_Nm_A"] for r in fit_rows])
    b = np.array([r["b_Nm"] for r in fit_rows])
    store = dict(scores=[], prefix=[], checks=[], gmo=[], zero={})
    for group in ("weight_all", "force_sensor", *FREE):
        for task, rel in inputs.cfg(group)["test_datasets"].items():
            if group == "force_sensor" and not task.endswith("_ref"):
                continue
            check("/test/" in rel, "unknown split")
            task_eval(inputs, dyn, group, task, rel, k, b, store)
            check(inputs.files[rel] not in hashes, "test file reused in calibration")
    check(dyn.max_id_check < 1e-10, "inconsistent RNE dynamics")
    zero = []
    for (category, window, method), pieces in store.pop("zero").items():
        f = np.vstack([v[0] for v in pieces])
        opened = sum(v[1] for v in pieces) if method == "NeuralActuator" else None
        zero.append(dict(category=category, window=window, method=method, files=len(pieces),
                         steps=len(f), gate_open=opened, paper_false_positive_rate=None,
                         **metrics(f, np.zeros_like(f), np.ones(len(f), bool))))
    cells = paper_cells(store["scores"])
    for name, rows in {**store, "zero": zero, "cells": cells, "calibration": fit_rows}.items():
        write_tsv(out/(name+".tsv"), rows)
    result = dict(kind="paper_reconstruction", strict_replication=False,
                  author=REV, mujoco=mj.__version__, numpy=np.__version__,
                  source_data_sha256=inputs.files,
                  protocol=dict(calibration="all 80 free-motion train files, all frames, unconstrained per-axis OLS",
                                acceleration="np.gradient(measured_vel, timestamp) per file / evaluation window",
                                reference="end_effector_target", gravity_m_s2=dyn.m.opt.gravity.tolist(),
                                armature=dyn.m.dof_armature[:4].tolist(), damping_excluded=dyn.m.dof_damping[:4].tolist(),
                                classical_filter=None, classical_contact_threshold=None, friction_backlash=None,
                                auto_gain=None, pseudoinverse="numpy.linalg.pinv default, no damping",
                                observer_input="De Luca & Mattone (2005) Eq. 3-4, centered mass derivative with eps^(1/3)"),
                  n_calibration=n, negative_slopes=int((k < 0).sum()),
                  max_id_rne_diff_Nm=dyn.max_id_check, table_means=[r for r in cells if r["task"] == "mean"])
    write_json(out/"check.json", result)
    print("Table VII", n, k, b, result["table_means"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("new_output")
    args = parser.parse_args()
    run(args.source, args.new_output)
