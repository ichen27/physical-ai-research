"""OMX-F geometry for the simulator's position editor. All lengths are in metres."""

import math

import numpy as np

from understudy import arm, pickup
from understudy.kinematics import Chain


def grasp(chain, angles):
    return np.array(chain.point_in_tip_frame(angles, pickup.GRASP_POINT_FROM_TIP))


CHAIN = Chain()
CENTRES = CHAIN.neutral_origins()
SHOULDER = np.array(CENTRES["joint2"])
ELBOW = np.array(CENTRES["joint3"])
WRIST = np.array(CENTRES["joint4"])
TOOL = grasp(CHAIN, [0.] * 5) - WRIST
UPPER = float(np.linalg.norm(ELBOW - SHOULDER))
FOREARM = float(np.linalg.norm(WRIST - ELBOW))
TILT = math.atan2(ELBOW[2] - SHOULDER[2], ELBOW[0] - SHOULDER[0])
SPAN = float(UPPER + FOREARM + TOOL[0])
MAX_HEIGHT_MM = round(1000 * (SHOULDER[2] + SPAN))
# Align the bent upper link, forearm and gripper with the vertical, then sweep past it.
VERTICAL = (0., math.degrees(TILT) - 90., -math.degrees(TILT), 0., 0.)
PAST_VERTICAL = (0., VERTICAL[1] - 25., *VERTICAL[2:])


def position_pose(reach, side, height, *, seed=None):
    """Fit a setup position, or solve a small move from the current joint angles.

    Rotation about the base puts the three pitch axes in one vertical plane.
    For each possible pitch the remaining shoulder and elbow form a two-link
    triangle. Check both elbow configurations against the published limits.
    """
    x, y, z = np.array([reach, side, height]) / 1000 - SHOULDER
    roll = seed[4] if seed is not None else 0.
    lateral, vertical = TOOL[1]*math.cos(roll), TOOL[1]*math.sin(roll)
    radial = math.sqrt(max(0., x*x + y*y - lateral*lateral))
    if seed is None:
        # Keep the requested height when the draft would exceed the arm's length.
        z = min(z, SPAN)
        radial = min(radial, math.sqrt(max(0., SPAN**2 - z**2)))
        swivel = math.atan2(y, x) - math.atan2(lateral, radial) if radial > 1e-7 else 0.
        swivel = math.remainder(swivel, math.tau)
        preferred = sum(pickup.START_POSE[1:4])
    else:
        # The tool may be behind the shoulder. Keep the current turn of the base.
        if x*math.cos(seed[0]) + y*math.sin(seed[0]) < 0:
            radial = -radial
        yaw = math.atan2(y, x) - math.atan2(lateral, radial) if abs(radial) > 1e-7 else seed[0]
        swivel = seed[0] + math.remainder(yaw - seed[0], math.tau)
        lo, hi = arm.OMX_F_RADIANS[0]
        if not lo - 1e-9 <= swivel <= hi + 1e-9:
            raise ValueError("Base limit reached.")
        swivel = min(hi, max(lo, swivel))
        preferred = sum(seed[1:4])
    # Include the straight, fully extended solution even between pitch samples.
    pitch = np.r_[preferred, math.atan2(-z, radial), np.linspace(-math.pi, math.pi, 1441)]
    dx = radial - TOOL[0] * np.cos(pitch) - vertical * np.sin(pitch)
    dz = z + TOOL[0] * np.sin(pitch) - vertical * np.cos(pitch)
    cosine = (dx**2 + dz**2 - UPPER**2 - FOREARM**2) / (2 * UPPER * FOREARM)
    options = []
    for sign in (1, -1):
        bend = sign * np.arccos(np.clip(cosine, -1., 1.))
        shoulder = TILT + np.arctan2(-dz, dx) - np.arctan2(FOREARM*np.sin(bend), UPPER + FOREARM*np.cos(bend))
        shoulder = (shoulder + math.pi) % math.tau - math.pi
        elbow = bend - TILT
        wrist = (pitch - shoulder - elbow + math.pi) % math.tau - math.pi
        feasible = np.abs(cosine) <= 1. + 1e-9
        for values, (lo, hi) in zip((shoulder, elbow, wrist), arm.OMX_F_RADIANS[1:4]):
            feasible &= (values >= lo) & (values <= hi)
        if feasible.any():
            cost = np.abs(pitch - preferred) if seed is None else (
                (shoulder - seed[1])**2 + (elbow - seed[2])**2 + (wrist - seed[3])**2)
            score = np.where(feasible, cost, np.inf)
            i = np.argmin(score)
            options.append((score[i], (swivel, float(shoulder[i]), float(elbow[i]), float(wrist[i]), roll)))
    if not options:
        raise ValueError("No solution at this position. Adjust reach or use joint angles.")
    return min(options, key=lambda pair: pair[0])[1]
