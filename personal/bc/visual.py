"""Appendix C, equations 22–30. Requires external synchronized visual assets.

The functions expose the computation graph, without choosing a sequence,
renderer, camera calibration, loss weights or optimizer.
"""
import jax
import jax.numpy as jnp
import numpy as np
from .appendix_f import require


def check_observations(control_indices, video_indices, masks, intrinsics, T_cb0):
    """Only the reported six nonconsecutive images are eligible for the comparison."""
    for idx in (np.asarray(control_indices), np.asarray(video_indices)):
        require(idx.shape == (6,) and np.issubdtype(idx.dtype, np.integer)
                and np.all(idx >= 0) and np.all(np.diff(idx) > 0), "unknown six-frame mapping")
    require(np.all(np.diff(video_indices) > 1), "expected nonconsecutive video frames")
    m, k, t = map(np.asarray, (masks, intrinsics, T_cb0))
    require(m.ndim == 3 and len(m) == 6 and np.isin(m, (0, 1)).all()
            and m.any((1, 2)).all(), "six nonempty binary silhouettes required")
    require(k.shape == (6, 3, 3) and np.isfinite(k).all() and
            np.all(k[:, [0, 1], [0, 1]] > 0), "calibrated intrinsics required")
    require(t.shape == (4, 4) and np.allclose(t[-1], [0, 0, 0, 1])
            and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(t[:3, :3]), 1), "bad camera-from-base pose")


def camera_pose(xi):
    """Eq. 22. Internal six-vector order is translation twist, rotation twist."""
    require(xi.shape == (6,), "need one twist")
    x, y, z = xi[3:]
    w = jnp.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    hat = jnp.zeros((4, 4)).at[:3, :3].set(w).at[:3, 3].set(xi[:3])
    return jax.scipy.linalg.expm(hat)


def render_sequence(q_sim, delta_q, xi, intrinsics, fk, render_links):
    """Eqs. 23–25. fk(q) returns link-to-base matrices, render_links returns L x H x W."""
    T_cb = camera_pose(xi)
    q = q_sim if delta_q is None else q_sim + delta_q

    def one(config, k):
        T_bl = fk(config)
        link_masks = render_links(T_cb @ T_bl, jax.lax.stop_gradient(k))
        return jnp.minimum(1., link_masks.sum(axis=0))

    return jax.vmap(one)(q, intrinsics)


def terms(rendered, observed, trajectory_loss, delta_q, lambda_q, lambda_visual):
    """Eqs. 26–30. Sum squared pixel error, then average over frames."""
    require(rendered.ndim == 3 and rendered.shape == observed.shape and len(rendered) > 0,
            "expected matching I x H x W masks")
    require(lambda_visual > 0, "unknown visual weight")
    obs = jax.lax.stop_gradient(observed)
    mask = ((rendered - obs)**2).sum((1, 2)).mean()
    regularizer = 0.
    if delta_q is not None:
        require(delta_q.ndim == 2 and len(delta_q) == len(rendered)
                and lambda_q > 0, "unknown correction weight or shape")
        regularizer = lambda_q * (delta_q**2).sum(1).mean()
    per_frame = (obs * rendered).sum((1, 2)) / (obs + rendered - obs * rendered).sum((1, 2))
    visual = mask + regularizer
    return {"mask": mask, "reg_q": regularizer, "visual": visual,
            "total": trajectory_loss + lambda_visual * visual,
            "iou": per_frame.mean(), "per_frame_iou": per_frame}
