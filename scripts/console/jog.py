"""Incremental Cartesian targets for the centre between the OMX fingers."""

import numpy as np

from understudy import arm, pickup


def grasp(chain, angles):
    return np.array(chain.point_in_tip_frame(angles, pickup.GRASP_POINT_FROM_TIP))


def jog(chain, angles, offset):
    """Move the centre between the claws. Keep pitch and roll, including near the desk."""
    q = np.array(angles, dtype=float)
    target = grasp(chain, q) + offset
    # Changes to the three parallel pitch joints sum to zero.
    basis = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, -1.0, 0], [0, 0, 1.0, -1.0, 0]])
    for _ in range(12):
        p = grasp(chain, q)
        if np.linalg.norm(target - p) < 0.00025 and np.allclose(arm.clamp_to_limits(q), q):
            return q.tolist()
        jac = np.array([(grasp(chain, q + b * 1e-5) - p) / 1e-5 for b in basis]).T
        change = np.linalg.lstsq(jac, target - p, rcond=1e-4)[0]
        q += np.clip(change, -0.12, 0.12) @ basis
    raise ValueError("Outside joint range. Try a smaller step or change the wrist angle.")
