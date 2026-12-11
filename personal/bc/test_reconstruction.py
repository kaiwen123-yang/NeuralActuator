"""Algebra and rejection tests only. Fixtures never contribute to reported metrics."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from .appendix_f import (INPUTS, GOALS, POS, force_statistic, make_pair, read_demo, sha256,
                         squared_error, trial_summary)
from .policy import Evidence, pair_loss, train_pair
from .visual import camera_pose, check_observations, render_sequence, terms


class BC(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({col: 20*i + np.arange(12) for i, col in enumerate(INPUTS)})
        self.f = np.arange(36).reshape(12, 3)

    def test_causal_alignment(self):
        for n in [11, 12]:
            x = make_pair(self.df, self.f[:n])
            self.assertEqual(x.position.reshape(n-7, -1).shape, (n-7, 40))
            self.assertEqual(x.force.reshape(n-7, -1).shape, (n-7, 64))
            for i, t in enumerate(x.rows):
                np.testing.assert_array_equal(x.position[i], self.df[POS].to_numpy()[t-7:t+1])
                np.testing.assert_array_equal(x.command[i], self.df[GOALS].to_numpy()[t])
                np.testing.assert_array_equal(x.force[i, -1, -3:], self.f[t])

    def test_reject_missing_command_time_or_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"probe.csv"
            self.df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_demo(path, "0"*64)
            for bad in [self.df.drop(columns="goal_aperture"), self.df.drop(columns="goal_pos2"),
                        self.df.assign(timestamp=0), self.df.assign(goal_pos4=np.nan),
                        self.df.assign(goal_pos3=-999)]:
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    read_demo(path, sha256(path))

    def test_reject_partial_or_leaky_force(self):
        for invalid in (self.f[:7], self.f[:, :2], np.ones((13, 3)), self.f*float("nan")):
            with self.assertRaises(ValueError):
                make_pair(self.df, invalid)

    def test_bc_loss_and_eq31(self):
        np.testing.assert_array_equal(squared_error(np.ones((2, 5)), np.zeros((2, 5))), [5, 5])
        self.assertEqual(force_statistic([[3, 4, 0], [0, 0, 1]]), 13)
        with self.assertRaises(ValueError):
            squared_error(np.ones((2, 4)), np.zeros((2, 4)))

    def test_gradient_stops_before_frontend(self):
        def loss(x, p):
            b = SimpleNamespace(force=x, command=jnp.zeros((2, 5)))
            def apply(params, obs, key):
                return params*obs[:, -1, -1:] * jnp.ones((2, 5))
            return pair_loss(apply, p, b, "force", None, jnp.sum)
        dx, dp = jax.grad(loss, argnums=(0, 1))(jnp.ones((2, 8, 8)), 1.)
        np.testing.assert_array_equal(dx, np.zeros_like(dx))
        self.assertGreater(float(dp), 0.)

    def test_refuse_incomplete_training(self):
        data = Evidence({"0"*64: 500}, "", "", "", None, "", "", "", "", ())
        with self.assertRaisesRegex(ValueError, "missing original BC payloads"):
            train_pair(data, None, None, None, None, None)

    def test_reject_missing_duplicate_nonhardware_trials(self):
        k = "a"*64
        row = dict(trial_id="a", variant="force", grams=500, task="pick_place",
                   hardware=True, criterion_sha256=k, success=False)
        for records in ([], [row], [row, row], [dict(row, hardware=False)], [dict(row, grams=400)]):
            with self.assertRaises(ValueError):
                trial_summary(records, k)


class Visual(unittest.TestCase):
    def test_analytical_soft_iou_and_reduction(self):
        obs = jnp.array([[[1, 0]], [[1, 1]]])
        pred = jnp.array([[[.5, .5]], [[1., 1.]]])
        result = terms(pred, obs, 1., jnp.ones((2, 3)), 2., 3.)
        self.assertAlmostEqual(float(result["mask"]), .25)
        self.assertAlmostEqual(float(result["reg_q"]), 6.)
        self.assertAlmostEqual(float(result["total"]), 19.75)
        self.assertAlmostEqual(float(result["iou"]), (1/3+1)/2)
        d = jax.grad(lambda z: terms(z, obs, 1., None, None, 1.)["total"])(pred)
        np.testing.assert_allclose(d, pred-obs)

    def test_exponential_and_saturation(self):
        t = camera_pose(jnp.array([1., 2., 3., 0., 0., 0.]))
        np.testing.assert_allclose(t[:3, 3], [1, 2, 3], atol=1e-6)
        def fk(q):
            return jnp.broadcast_to(jnp.eye(4), (2, 4, 4))
        def render(links, k):
            return jnp.array([[[.7, .1]], [[.4, .2]]])
        m = render_sequence(jnp.zeros((1, 4)), None, jnp.zeros(6), jnp.eye(3)[None], fk, render)
        np.testing.assert_allclose(m, [[[1, .3]]])

    def test_six_frames_need_real_geometry(self):
        idx = np.arange(6)*4
        k = np.repeat(np.eye(3)[None], 6, axis=0)
        valid = np.ones((6, 2, 2))
        check_observations(idx, idx, valid, k, np.eye(4))
        for indices, m in [(np.arange(6), valid), (idx, valid*.5), (idx, valid*0)]:
            with self.assertRaises(ValueError):
                check_observations(idx, indices, m, k, np.eye(4))


if __name__ == "__main__":
    unittest.main()
