"""Read-only verification using real observations and published model files."""
import os
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np
import pandas as pd

from common import Pinned
from force import Dynamics, cartesian, load, observer, with_friction


class PhysicalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Pinned(os.environ["NA_AUTHOR"])
        cls.dyn = Dynamics(src)
        cls.src = src
        rel = src.cfg("weight_all")["test_datasets"]["go_up_stay_400g"]
        t, q, v, current, ap, raw = load(src.path(rel))
        cls.q, cls.v, cls.ap = q[:100], v[:100], ap[:100]
        cls.labels = np.where(raw[:100] == -999., 0., raw[:100])
        cls.tau, cls.jac, cls.M, cls.gravity = cls.dyn.inverse(
            cls.q, cls.v, np.gradient(cls.v, t[:100], axis=0), cls.ap, spatial=True)

    def test_rne_cross_check(self):
        self.assertLess(self.dyn.max_id_check, 1.e-10)
        self.assertTrue((np.linalg.eigvalsh(self.M) > 0.).all())

    def test_jacobian_by_kinematic_difference(self):
        dyn = self.dyn
        m, d = dyn.m, dyn.d
        h = np.cbrt(np.finfo(float).eps)
        for t in (0, 49, 99):
            d.qpos[:4], d.qpos[4:] = self.q[t], self.ap[t]
            for j in range(4):
                pos = []
                for sign in (-1., 1.):
                    d.qpos[j] = self.q[t, j]+sign*h
                    mj.mj_kinematics(m, d)
                    pos.append(d.xpos[dyn.ee].copy())
                d.qpos[j] = self.q[t, j]
                np.testing.assert_allclose((pos[1]-pos[0])/(2*h), self.jac[t, :, j], atol=1.e-9)

    def test_dual_mapping_on_known_label(self):
        external = np.einsum("tij,ti->tj", self.jac, self.labels)
        np.testing.assert_allclose(cartesian(self.jac, external), self.labels, atol=1.e-10)

    def test_observer_inputs_without_acceleration(self):
        # Cross-check alpha = gravity - C^T v using velocity polarization
        # of the quadratic bias, independent of the mass derivative in force.py.
        p, alpha = self.dyn.momentum_inputs(self.q, self.v, self.ap, self.M, self.gravity)
        m, d = self.dyn.m, self.dyn.d
        for t in range(len(p)):
            d.qpos[:4], d.qpos[4:] = self.q[t], self.ap[t]
            mj.mj_fwdPosition(m, d)
            v = self.v[t]
            d.qvel[:4], d.qvel[4:] = v, 0.
            expected_p = np.empty(6)
            mj.mj_mulM(m, d, expected_p, d.qvel)
            np.testing.assert_allclose(p[t], expected_p[:4], atol=1.e-12)
            for j in range(4):
                terms = []
                for sign in (-1., 1.):
                    d.qvel[:4] = v + sign*np.eye(4)[j]
                    mj.mj_fwdVelocity(m, d)
                    terms.append(d.qfrc_bias[:4].copy())
                column = (terms[1]-terms[0])/4
                self.assertAlmostEqual(alpha[t, j], self.gravity[t, j]-column@v, places=9)

    def test_no_fabricated_parameters(self):
        with self.assertRaises(ValueError):
            with_friction(self.tau, self.tau, None)
        with self.assertRaises(ValueError):
            observer(self.v, self.v[0], None, None)


class ReportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(os.environ["NA_BASELINE_REPORT"])

    def test_missing_results_remain_unknown(self):
        cells = pd.read_csv(self.out / "vii/cells.tsv", sep="\t")
        for method in ["GMO", "ID-Friction"]:
            blocked = cells[cells.method == method]
            self.assertEqual(len(blocked), 8)
            self.assertTrue(blocked[["result_N", "result_minus_paper_N"]].isna().all().all())
        zero = pd.read_csv(self.out / "vii/zero.tsv", sep="\t")
        self.assertTrue(zero.paper_false_positive_rate.isna().all())

    def test_prefix_metrics(self):
        prefix = pd.read_csv(self.out / "vii/prefix.tsv", sep="\t")
        cells = pd.read_csv(self.out / "vii/cells.tsv", sep="\t")
        self.assertEqual(prefix.shape[0], 900)
        self.assertEqual(prefix.labeled.sum(), 300)
        for method, key in [("ID-Linear", "ID"), ("NeuralActuator", "NA")]:
            scores = cells[cells.method == method].set_index("task").result_N
            for task, target in scores.drop("mean").items():
                part = prefix[prefix.task == task]
                self.assertEqual(len(part), 100)
                ref = part.ref_z_N.to_numpy()
                pred = part[[f"{key}_F{j}_N" for j in "xyz"]].to_numpy()
                pred[:, 2] -= ref
                self.assertAlmostEqual(np.mean(abs(pred)), target, places=7)
            self.assertAlmostEqual(scores.drop("mean").mean(), scores["mean"], places=12)

    def test_figure_trial_identification(self):
        report = self.out/"fig10/reference"
        ranking = pd.read_csv(report/"current_match.tsv", sep="\t")
        traces = pd.read_csv(report/"trace.tsv", sep="\t")
        self.assertEqual(traces.shape[0], 1000)
        for half, task in (("upper", "force_x_minus"), ("lower", "force_y_minus")):
            part = ranking[(ranking.half == half) & (ranking.layout == "scale")]
            self.assertEqual(len(part), 35)
            self.assertTrue((part.points == 2000).all())
            self.assertEqual(part.iloc[0].file, f"data/force_sensor/{task}/test/001.csv")
            self.assertLess(part.iloc[0].max_px, 1.)
            self.assertGreater(part.iloc[1].mean_px, part.iloc[0].max_px)
            trial = traces[traces.task == task]
            self.assertEqual(trial.index0.to_list(), list(range(500)))
            source = pd.read_csv(Path(os.environ["NA_AUTHOR"])/part.iloc[0].file)
            for j in range(1, 5):
                np.testing.assert_allclose(trial[f"current{j}_mA"], source[f"current{j}"][:500])

    def test_native_granularity(self):
        files = pd.read_csv(self.out / "xi/files.tsv", sep="\t")
        windows = pd.read_csv(self.out / "xi/windows.tsv", sep="\t")
        test = files[files.split == "test"]
        self.assertEqual(files[files.split == "train"].windows.sum(), 601)
        self.assertEqual(test.nn_frames.sum(), 5062)
        self.assertEqual(test.windows.sum(), 152)
        self.assertEqual(len(windows), 152)
        self.assertTrue(((windows.end0_exclusive-windows.first0) == 64).all())
        self.assertTrue((windows.groupby("file").first0.diff().dropna() == 32).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
