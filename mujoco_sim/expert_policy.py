"""Physics-verified scripted pick-and-place expert for Elfin5 synthetic data generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from mujoco_sim.ik_solver import Elfin5IKSolver
from mujoco_sim.scene_builder import (
    CONTROL_HZ,
    DEFAULT_HOME_JOINTS_DEG,
    DEFAULT_OPEN_GRIPPER_MM,
    PHYSICS_SUBSTEPS,
    SceneConfig,
    command_robot,
    compile_scene,
    make_render_options,
    read_robot_state,
    sample_randomized_config,
    set_robot_state,
)


TASK_TEXT = "Move the yellow object from the mat to the paper"


@dataclass
class EpisodeResult:
    """Recorded trajectory and verification metrics for one synthetic episode."""

    success: bool
    reason: str
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    top_frames: list[np.ndarray] = field(default_factory=list)
    wrist_frames: list[np.ndarray] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _smoothstep(t: float) -> float:
    """C1-smooth minimum-jerk-like profile s(t) in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _interp_segment(
    q_start: np.ndarray,
    q_end: np.ndarray,
    g_start: float,
    g_end: float,
    num_steps: int,
) -> list[tuple[np.ndarray, float]]:
    """Interpolate arm joints (deg) and gripper (mm) smoothly over num_steps frames."""
    n = max(1, int(num_steps))
    out: list[tuple[np.ndarray, float]] = []
    for i in range(1, n + 1):
        s = _smoothstep(i / n)
        q = q_start + s * (q_end - q_start)
        g = g_start + s * (g_end - g_start)
        out.append((q, float(g)))
    return out


def _is_duck_on_paper(
    duck_xy: np.ndarray,
    cfg: SceneConfig,
    margin_m: float = 0.008,
) -> bool:
    """Check whether duck center lies inside the rotated white paper rectangle."""
    px, py = cfg.paper_center
    dx = float(duck_xy[0]) - px
    dy = float(duck_xy[1]) - py
    c = math.cos(-cfg.paper_yaw_rad)
    s = math.sin(-cfg.paper_yaw_rad)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    half_x = cfg.paper_size[0] * 0.5 - margin_m
    half_y = cfg.paper_size[1] * 0.5 - margin_m
    return abs(lx) <= half_x and abs(ly) <= half_y


def run_synthetic_episode(
    rng: np.random.Generator,
    cfg: SceneConfig | None = None,
    domain_rand: bool = True,
    render: bool = True,
    gripper_obs_mode: str = "commanded",
) -> EpisodeResult:
    """Simulate and physically verify one complete pick-and-place episode at 15 Hz.

    Args:
        rng: NumPy random generator for pose/timing/visual variation.
        cfg: Optional explicit SceneConfig; if None, calls sample_randomized_config.
        domain_rand: Enable visual, lighting, camera, and physical randomization.
        render: Render 640x480 RGB `top` and `wrist` frames at every 15 Hz step.
        gripper_obs_mode: "commanded" (matches real Elfin5 bridge reporting last target)
            or "measured" (true MuJoCo finger gap in mm).
    """
    if cfg is None:
        cfg = sample_randomized_config(rng, domain_rand=domain_rand)

    model, data = compile_scene(cfg)
    ik = Elfin5IKSolver(model, site_name="grasp_site")

    # Randomize starting arm pose symmetrically over the mat so start pose never leaks paper side
    start_x = float(rng.uniform(-0.15, -0.02))
    start_y = float(rng.uniform(-0.24, -0.17))
    start_z = float(rng.uniform(0.085, 0.115))
    start_yaw = float(rng.uniform(-0.18, 0.18))
    open_mm = float(rng.uniform(90.0, 106.0))
    grasp_mm = float(rng.uniform(28.0, 36.0))  # firm pinch on ~46 mm wide rubber duck

    q_start, ok_start, _ = ik.solve([start_x, start_y, start_z], yaw_rad=start_yaw, seed_deg=DEFAULT_HOME_JOINTS_DEG)
    if not ok_start:
        q_start = np.asarray(DEFAULT_HOME_JOINTS_DEG, dtype=np.float64)

    # Set initial robot pose & let duck settle cleanly on the blue mat
    set_robot_state(model, data, q_start, open_mm)
    mujoco.mj_forward(model, data)
    for _ in range(120):
        mujoco.mj_step(model, data)

    # Read settled duck grasp site in world frame
    duck_grasp_xyz = data.site("duck_grasp_site").xpos.copy()
    duck_init_pos = data.body("yellow_duck").xpos.copy()
    mat_top_z = cfg.table_top_z + cfg.mat_size[2]
    paper_top_z = mat_top_z + cfg.paper_size[2]

    # Target placement spot on the white paper (slightly randomized inside safe interior)
    local_dx = float(rng.uniform(-0.022, 0.022))
    local_dy = float(rng.uniform(-0.028, 0.028))
    cy, sy = math.cos(cfg.paper_yaw_rad), math.sin(cfg.paper_yaw_rad)
    place_x = cfg.paper_center[0] + cy * local_dx - sy * local_dy
    place_y = cfg.paper_center[1] + sy * local_dx + cy * local_dy

    # Compute smooth, continuous IK waypoints (chained seeds stay in same elbow branch)
    pick_yaw = float(rng.uniform(-0.15, 0.15))
    place_yaw = float(rng.uniform(-0.15, 0.15))
    hover_z = mat_top_z + float(rng.uniform(0.105, 0.125))
    grasp_z = float(duck_grasp_xyz[2]) + 0.002  # right at duck body center (~0.029 m)
    place_z = paper_top_z + 0.029

    wp_specs = [
        ("hover_pick", [duck_grasp_xyz[0], duck_grasp_xyz[1], hover_z], pick_yaw),
        ("grasp_pose", [duck_grasp_xyz[0], duck_grasp_xyz[1], grasp_z], pick_yaw),
        ("lift_pose", [duck_grasp_xyz[0], duck_grasp_xyz[1], hover_z + 0.015], pick_yaw),
        ("hover_place", [place_x, place_y, hover_z + 0.015], place_yaw),
        ("place_pose", [place_x, place_y, place_z], place_yaw),
        ("retract_pose", [place_x, place_y, hover_z], place_yaw),
    ]
    waypoints: dict[str, np.ndarray] = {}
    seed = q_start.copy()
    for name, xyz, yaw in wp_specs:
        q_wp, ok, err = ik.solve(xyz, yaw_rad=yaw, seed_deg=seed)
        if not ok or err > 0.005:
            return EpisodeResult(
                success=False,
                reason=f"IK failed for waypoint {name} (err={err:.4f} m)",
            )
        waypoints[name] = q_wp
        seed = q_wp

    # Assemble smooth 15 Hz action plan with randomized human-like pacing (~165-225 frames)
    speed_scale = float(rng.uniform(0.88, 1.18))

    def _steps(base: int) -> int:
        return max(4, int(round(base * speed_scale)))

    plan: list[tuple[np.ndarray, float]] = []
    # Brief initial pause (3-5 frames)
    plan.extend(_interp_segment(q_start, q_start, open_mm, open_mm, int(rng.integers(3, 6))))
    # Move above duck
    plan.extend(_interp_segment(q_start, waypoints["hover_pick"], open_mm, open_mm, _steps(26)))
    # Descend around duck
    plan.extend(_interp_segment(waypoints["hover_pick"], waypoints["grasp_pose"], open_mm, open_mm, _steps(22)))
    # Close gripper firmly around duck + hold briefly
    plan.extend(_interp_segment(waypoints["grasp_pose"], waypoints["grasp_pose"], open_mm, grasp_mm, _steps(12)))
    plan.extend(_interp_segment(waypoints["grasp_pose"], waypoints["grasp_pose"], grasp_mm, grasp_mm, _steps(6)))
    # Lift straight up
    plan.extend(_interp_segment(waypoints["grasp_pose"], waypoints["lift_pose"], grasp_mm, grasp_mm, _steps(24)))
    # Transport over white paper
    plan.extend(_interp_segment(waypoints["lift_pose"], waypoints["hover_place"], grasp_mm, grasp_mm, _steps(32)))
    # Lower duck gently onto white paper
    plan.extend(_interp_segment(waypoints["hover_place"], waypoints["place_pose"], grasp_mm, grasp_mm, _steps(24)))
    # Release gripper + brief settle
    plan.extend(_interp_segment(waypoints["place_pose"], waypoints["place_pose"], grasp_mm, open_mm, _steps(10)))
    plan.extend(_interp_segment(waypoints["place_pose"], waypoints["place_pose"], open_mm, open_mm, _steps(6)))
    # Retract cleanly above paper
    plan.extend(_interp_segment(waypoints["place_pose"], waypoints["retract_pose"], open_mm, open_mm, _steps(20)))
    # Hold at final pose briefly
    plan.extend(_interp_segment(waypoints["retract_pose"], waypoints["retract_pose"], open_mm, open_mm, 6))

    # Execute trajectory in physics, recording (obs_t, action_t) at 15 Hz
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    top_frames: list[np.ndarray] = []
    wrist_frames: list[np.ndarray] = []

    peak_duck_z = float(duck_init_pos[2])
    last_cmd_gripper_mm = open_mm
    opt = make_render_options(show_collisions=False, show_sites=False)

    renderer_ctx = mujoco.Renderer(model, height=cfg.offheight, width=cfg.offwidth) if render else None
    try:
        if renderer_ctx is not None:
            renderer_ctx.__enter__()

        for q_target_deg, g_target_mm in plan:
            # 1. Capture observation BEFORE applying action_t (standard LeRobot convention)
            cmd_g = last_cmd_gripper_mm if gripper_obs_mode == "commanded" else None
            obs_state = read_robot_state(model, data, commanded_gripper_mm=cmd_g)
            act_vec = np.asarray([*q_target_deg.tolist(), float(g_target_mm)], dtype=np.float32)

            if renderer_ctx is not None:
                renderer_ctx.update_scene(data, camera="top", scene_option=opt)
                top_rgb = renderer_ctx.render().copy()
                renderer_ctx.update_scene(data, camera="wrist", scene_option=opt)
                wrist_rgb = renderer_ctx.render().copy()
                top_frames.append(top_rgb)
                wrist_frames.append(wrist_rgb)

            states.append(obs_state)
            actions.append(act_vec)

            # 2. Command actuators and step 1/15 s of MuJoCo physics (30 substeps)
            command_robot(model, data, q_target_deg, g_target_mm)
            last_cmd_gripper_mm = float(g_target_mm)
            for _ in range(PHYSICS_SUBSTEPS):
                mujoco.mj_step(model, data)
                dz = float(data.body("yellow_duck").xpos[2])
                if dz > peak_duck_z:
                    peak_duck_z = dz
    finally:
        if renderer_ctx is not None:
            renderer_ctx.__exit__(None, None, None)

    # Post-release settle check (0.5 s = 225 steps) to ensure duck doesn't roll off
    for _ in range(225):
        mujoco.mj_step(model, data)

    duck_final_pos = data.body("yellow_duck").xpos.copy()
    duck_final_vel = np.linalg.norm(data.joint("yellow_duck_freejoint").qvel[:3])
    duck_lift_m = peak_duck_z - float(duck_init_pos[2])
    on_paper = _is_duck_on_paper(duck_final_pos[:2], cfg, margin_m=0.008)
    settled_height_ok = (paper_top_z - 0.005) <= float(duck_final_pos[2]) <= (paper_top_z + 0.025)
    settled_speed_ok = float(duck_final_vel) < 0.03
    lifted_ok = duck_lift_m >= 0.055

    metrics = {
        "num_frames": len(states),
        "duration_sec": round(len(states) / CONTROL_HZ, 2),
        "duck_init_xyz": np.round(duck_init_pos, 4).tolist(),
        "duck_final_xyz": np.round(duck_final_pos, 4).tolist(),
        "duck_lift_m": round(float(duck_lift_m), 4),
        "duck_final_speed_mps": round(float(duck_final_vel), 4),
        "on_paper": bool(on_paper),
        "lifted_ok": bool(lifted_ok),
        "settled_height_ok": bool(settled_height_ok),
        "settled_speed_ok": bool(settled_speed_ok),
    }

    if not lifted_ok:
        return EpisodeResult(False, f"Duck was not lifted cleanly (lift={duck_lift_m:.3f} m)", metrics=metrics)
    if not on_paper:
        return EpisodeResult(False, f"Duck did not land on white paper (final={duck_final_pos[:2].round(3)})", metrics=metrics)
    if not (settled_height_ok and settled_speed_ok):
        return EpisodeResult(False, f"Duck did not settle stably (z={duck_final_pos[2]:.3f}, v={duck_final_vel:.3f})", metrics=metrics)

    return EpisodeResult(
        success=True,
        reason="ok",
        states=states,
        actions=actions,
        top_frames=top_frames,
        wrist_frames=wrist_frames,
        metrics=metrics,
    )
