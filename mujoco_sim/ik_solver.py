"""Damped Least-Squares 6-DoF IK solver for Elfin5 using MuJoCo's site Jacobian."""

from __future__ import annotations

import math
import mujoco
import numpy as np

from mujoco_sim.scene_builder import ARM_JOINT_NAMES, DEFAULT_HOME_JOINTS_DEG


# Software joint limits from elfin5_vla_bridge/robot/safety.py (radians)
JOINT_LIMITS_RAD = np.deg2rad(
    np.array(
        [
            [-178.0, 178.0],
            [-132.0, 132.0],
            [-147.0, 147.0],
            [-178.0, 178.0],
            [-144.0, 144.0],
            [-178.0, 178.0],
        ],
        dtype=np.float64,
    )
)


def desired_topdown_mat(yaw_rad: float = 0.0) -> np.ndarray:
    """Rotation matrix for elfin_end_link pointing straight down (+Z_end = -Z_world).

    At yaw_rad = 0, matches the real Elfin5 dataset convention:
      +X_end = [0, -1, 0] (wrist cam UP toward iFixit tray)
      +Y_end = [-1, 0, 0] (gripper fingers open along world +/-X)
      +Z_end = [0, 0, -1] (pointing straight down)
    """
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    base_rot = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return rz @ base_rot


def _rotation_error(target_mat: np.ndarray, current_mat: np.ndarray) -> np.ndarray:
    """Compute 3-D axis-angle orientation error in world frame (rad)."""
    r_err = target_mat @ current_mat.T
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, r_err.ravel())
    if quat[0] < 0.0:
        quat = -quat
    vel = np.zeros(3, dtype=np.float64)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


class Elfin5IKSolver:
    """Iterative damped least-squares IK solver targeting `grasp_site`."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "grasp_site") -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Site {site_name!r} not found in model")

        self.qpos_ids = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        self.dof_ids = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        self.home_rad = np.deg2rad(np.asarray(DEFAULT_HOME_JOINTS_DEG, dtype=np.float64))

    def solve(
        self,
        target_pos: np.ndarray | list[float] | tuple[float, float, float],
        yaw_rad: float = 0.0,
        seed_deg: np.ndarray | list[float] | tuple[float, ...] | None = None,
        max_iters: int = 120,
        pos_tol: float = 5e-4,
        rot_tol: float = 5e-3,
        damping: float = 1e-2,
    ) -> tuple[np.ndarray, bool, float]:
        """Solve 6-DoF IK for `grasp_site`.

        Returns (joints_deg, converged, pos_error_m).
        """
        target_p = np.asarray(target_pos, dtype=np.float64)
        target_R = desired_topdown_mat(yaw_rad)

        if seed_deg is None:
            q = self.home_rad.copy()
        else:
            q = np.deg2rad(np.asarray(seed_deg, dtype=np.float64)).copy()

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        reg_eye = (damping ** 2) * np.eye(6, dtype=np.float64)

        pos_err_norm = float("inf")
        converged = False
        for _ in range(max_iters):
            self.data.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            cur_p = self.data.site_xpos[self.site_id]
            cur_R = self.data.site_xmat[self.site_id].reshape(3, 3)

            err_p = target_p - cur_p
            err_r = _rotation_error(target_R, cur_R)
            pos_err_norm = float(np.linalg.norm(err_p))
            rot_err_norm = float(np.linalg.norm(err_r))
            if pos_err_norm <= pos_tol and rot_err_norm <= rot_tol:
                converged = True
                break

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, self.dof_ids], jacr[:, self.dof_ids]])  # (6, 6)
            err = np.concatenate([err_p, 0.7 * err_r])

            # Damped least-squares step + mild pull toward home branch
            dq = J.T @ np.linalg.solve(J @ J.T + reg_eye, err)
            dq += 0.002 * (self.home_rad - q)

            # Cap step magnitude for smooth convergence
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm

            q = np.clip(q + dq, JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1])

        return np.rad2deg(q), converged, pos_err_norm
