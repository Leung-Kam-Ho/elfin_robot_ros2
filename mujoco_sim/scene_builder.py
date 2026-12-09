"""Programmatic MuJoCo scene builder for the Elfin5 + Robotiq 2F-140 tabletop workspace.

Builds a physically calibrated MjSpec matching the real Elfin5 cell and LeRobot dataset:
  - Exact Elfin5 URDF kinematics and link inertias with real STL visual meshes
  - Articulated Robotiq 2F-140 parallel gripper with high-friction grasping pads
  - Black worktable, textured blue iFixit project mat + raised parts tray,
    textured white Rhodia notepad, and dynamic yellow rubber duck (<freejoint/>)
  - Calibrated `top` and `wrist` RGB cameras (640x480)
  - Optional visual & physical domain randomization for synthetic VLA data generation
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mujoco_sim.assets.generate_textures import TEX_DIR, generate_all


REPO_ROOT = Path(__file__).resolve().parents[1]
ELFIN5_MESH_DIR = REPO_ROOT / "elfin_description" / "meshes" / "elfin5"

ARM_JOINT_NAMES = (
    "elfin_joint1",
    "elfin_joint2",
    "elfin_joint3",
    "elfin_joint4",
    "elfin_joint5",
    "elfin_joint6",
)
GRIPPER_JOINT_NAMES = (
    "gripper_left_finger_joint",
    "gripper_right_finger_joint",
)

# Real dataset defaults (degrees / mm) matching ep0 start pose
DEFAULT_HOME_JOINTS_DEG = (74.1, -33.7, -129.5, -0.1, -84.7, -16.8)
DEFAULT_OPEN_GRIPPER_MM = 95.0

# Physics timestep: 1/450 s -> exactly 30 substeps per 15 Hz control step (zero drift)
CONTROL_HZ = 15.0
PHYSICS_SUBSTEPS = 30
PHYSICS_TIMESTEP = 1.0 / (CONTROL_HZ * PHYSICS_SUBSTEPS)


@dataclass
class SceneConfig:
    """Configuration for building and randomizing the Elfin5 MuJoCo scene."""

    # Workspace layout (meters, in Elfin5 base frame)
    table_top_z: float = 0.0
    mat_center: tuple[float, float] = (-0.085, -0.215)
    mat_size: tuple[float, float, float] = (0.31, 0.21, 0.003)  # full (L_x, W_y, H_z)
    paper_center: tuple[float, float] = (-0.032, -0.200)
    paper_size: tuple[float, float, float] = (0.125, 0.145, 0.002)
    paper_yaw_rad: float = 0.03

    # Dynamic yellow duck initial pose on the mat
    duck_pos: tuple[float, float, float] = (-0.150, -0.198, 0.004)
    duck_yaw_rad: float = 0.35
    duck_scale: float = 1.0
    duck_mass_kg: float = 0.048

    # Camera calibration (640x480)
    top_cam_pos: tuple[float, float, float] = (-0.42, 0.16, 0.55)
    top_cam_target: tuple[float, float, float] = (-0.14, -0.30, 0.02)
    top_cam_fovy: float = 52.0
    wrist_cam_pos: tuple[float, float, float] = (0.064, 0.0, 0.092)
    wrist_cam_pitch_deg: float = -10.0  # tilts slightly back toward fingertips
    wrist_cam_fovy: float = 62.0

    # Visual appearance & lighting
    duck_rgba: tuple[float, float, float, float] = (0.98, 0.84, 0.06, 1.0)
    mat_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    paper_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    desk_tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    key_light_pos: tuple[float, float, float] = (-0.20, 0.20, 1.35)
    key_light_diffuse: tuple[float, float, float] = (0.78, 0.78, 0.76)
    fill_light_pos: tuple[float, float, float] = (0.55, -0.60, 1.10)
    fill_light_diffuse: tuple[float, float, float] = (0.42, 0.43, 0.45)
    headlight_ambient: tuple[float, float, float] = (0.34, 0.34, 0.34)
    headlight_diffuse: tuple[float, float, float] = (0.42, 0.42, 0.42)

    # Offscreen framebuffer size
    offwidth: int = 640
    offheight: int = 480

    # Extra metadata stored by randomizer
    extra: dict[str, Any] = field(default_factory=dict)


def _lookat_xyaxes(pos: tuple[float, float, float], target: tuple[float, float, float]) -> list[float]:
    """Compute MuJoCo camera xyaxes=[rx, ry, rz, ux, uy, uz] looking from pos to target."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    forward = t - p
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return [*right.tolist(), *up.tolist()]


def _quat_from_z_yaw(yaw_rad: float) -> list[float]:
    return [math.cos(yaw_rad * 0.5), 0.0, 0.0, math.sin(yaw_rad * 0.5)]


def _ensure_textures() -> None:
    expected = ("ifixit_mat.png", "rhodia_paper.png", "desk_black.png", "office_floor.png")
    if not all((TEX_DIR / name).exists() for name in expected):
        generate_all(TEX_DIR)


def _add_arm_and_gripper(spec: mujoco.MjSpec, cfg: SceneConfig, vis_cls: Any, col_cls: Any) -> None:
    """Add Elfin5 arm (exact URDF kinematics) + Robotiq 2F-140 gripper + wrist camera."""
    # Load Elfin5 visual STL meshes
    mesh_files = [
        ("elfin_base_mesh", "elfin_base.STL"),
        ("elfin_link1_mesh", "elfin_link1.STL"),
        ("elfin_link2_mesh", "elfin_link2.STL"),
        ("elfin_link3_mesh", "elfin_link3.STL"),
        ("elfin_link4_mesh", "elfin_link4.STL"),
        ("elfin_link5_mesh", "elfin_link5.STL"),
        ("elfin_link6_mesh", "elfin_link6.STL"),
    ]
    for mesh_name, filename in mesh_files:
        m = spec.add_mesh(name=mesh_name, file=str(ELFIN5_MESH_DIR / filename))
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

    # Robot materials
    mat_white = spec.add_material(
        name="elfin_white",
        rgba=[0.88, 0.89, 0.90, 1.0],
        specular=0.35,
        shininess=0.45,
        roughness=0.35,
        metallic=0.1,
    )
    mat_silver = spec.add_material(
        name="elfin_silver",
        rgba=[0.66, 0.68, 0.71, 1.0],
        specular=0.5,
        shininess=0.6,
        roughness=0.28,
        metallic=0.55,
    )
    mat_blue_ring = spec.add_material(
        name="elfin_blue_ring",
        rgba=[0.08, 0.25, 0.65, 1.0],
        specular=0.3,
        shininess=0.4,
        roughness=0.35,
    )
    mat_gripper_black = spec.add_material(
        name="robotiq_black",
        rgba=[0.11, 0.11, 0.12, 1.0],
        specular=0.25,
        shininess=0.35,
        roughness=0.45,
        metallic=0.15,
    )
    mat_gripper_pad = spec.add_material(
        name="robotiq_pad",
        rgba=[0.07, 0.07, 0.08, 1.0],
        specular=0.12,
        shininess=0.15,
        roughness=0.80,
    )
    mat_gripper_silver = spec.add_material(
        name="robotiq_silver",
        rgba=[0.74, 0.76, 0.78, 1.0],
        specular=0.6,
        shininess=0.7,
        roughness=0.22,
        metallic=0.75,
    )
    del mat_blue_ring

    # Base body at world origin (z=0 sits flush on black worktable)
    base = spec.worldbody.add_body(name="elfin_base", pos=[0.0, 0.0, 0.0])
    base.add_geom(
        vis_cls,
        name="elfin_base_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_base_mesh",
        material=mat_white.name,
    )
    base.add_geom(
        col_cls,
        name="elfin_base_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.036],
        size=[0.078, 0.036, 0.0],
        mass=0.97,
        rgba=[0.20, 0.75, 0.35, 0.45],
    )

    # Link 1
    link1 = base.add_body(
        name="elfin_link1",
        pos=[0.0, 0.0, 0.22],
        quat=[1.0, 0.0, 0.0, 0.0],
    )
    link1.mass = 3.25128
    link1.ipos = [2.74e-6, -0.00431, -0.03575]
    link1.fullinertia = [0.013114, 0.012386, 0.007123, 1.54e-7, 4.15e-7, 0.002406]
    link1.add_joint(
        name="elfin_joint1",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-3.14, 3.14],
        damping=2.0,
        armature=0.08,
    )
    link1.add_geom(
        vis_cls,
        name="elfin_link1_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link1_mesh",
        material=mat_white.name,
    )
    link1.add_geom(
        col_cls,
        name="elfin_link1_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, -0.11, 0.0, 0.0, 0.04],
        size=[0.060, 0.0, 0.0],
        mass=0.0,
        density=0.0,
    )

    # Link 2 (exact URDF quat for rpy=(pi/2, 0, 0))
    link2 = link1.add_body(
        name="elfin_link2",
        pos=[0.0, 0.0, 0.0],
        quat=[0.70710678, 0.70710678, 0.0, 0.0],
    )
    link2.mass = 2.80251
    link2.ipos = [-4.61e-6, 0.15917, 0.12768]
    link2.fullinertia = [0.047200, 0.002794, 0.047876, -3.78e-6, 2.96e-7, 0.001542]
    link2.add_joint(
        name="elfin_joint2",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-2.35, 2.35],
        damping=2.0,
        armature=0.08,
    )
    link2.add_geom(
        vis_cls,
        name="elfin_link2_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link2_mesh",
        material=mat_white.name,
    )
    link2.add_geom(
        col_cls,
        name="elfin_link2_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.02, 0.128, 0.0, 0.37, 0.128],
        size=[0.052, 0.0, 0.0],
        mass=0.0,
        density=0.0,
    )

    # Link 3 (exact URDF quat for rpy=(pi, 0, pi/2))
    link3 = link2.add_body(
        name="elfin_link3",
        pos=[0.0, 0.38, 0.0],
        quat=[0.0, 0.70710678, 0.70710678, 0.0],
    )
    link3.mass = 1.98577
    link3.ipos = [0.02901, 8.22e-6, -0.00397]
    link3.fullinertia = [0.003252, 0.005946, 0.005280, -2.70e-7, -0.001145, 7.01e-7]
    link3.add_joint(
        name="elfin_joint3",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-2.61, 2.61],
        damping=1.5,
        armature=0.06,
    )
    link3.add_geom(
        vis_cls,
        name="elfin_link3_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link3_mesh",
        material=mat_white.name,
    )
    link3.add_geom(
        col_cls,
        name="elfin_link3_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.02, 0.0, 0.0, 0.10, 0.0, 0.0],
        size=[0.048, 0.0, 0.0],
        mass=0.0,
        density=0.0,
    )

    # Link 4 (exact URDF quat for rpy=(pi/2, 0, pi/2))
    link4 = link3.add_body(
        name="elfin_link4",
        pos=[0.0, 0.0, 0.0],
        quat=[0.5, 0.5, 0.5, 0.5],
    )
    link4.mass = 1.39666
    link4.ipos = [-3.37e-5, -0.05925, 0.24871]
    link4.fullinertia = [0.014642, 0.012839, 0.003114, -1.73e-6, 6.28e-6, 0.003856]
    link4.add_joint(
        name="elfin_joint4",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-3.14, 3.14],
        damping=1.0,
        armature=0.04,
    )
    link4.add_geom(
        vis_cls,
        name="elfin_link4_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link4_mesh",
        material=mat_white.name,
    )
    link4.add_geom(
        col_cls,
        name="elfin_link4_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, -0.04, 0.14, 0.0, -0.02, 0.41],
        size=[0.044, 0.0, 0.0],
        mass=0.0,
        density=0.0,
    )

    # Link 5 (exact URDF quat for rpy=(-pi/2, 0, 0))
    link5 = link4.add_body(
        name="elfin_link5",
        pos=[0.0, 0.0, 0.42],
        quat=[0.70710678, -0.70710678, 0.0, 0.0],
    )
    link5.mass = 1.18718
    link5.ipos = [-1.05e-6, -0.02199, -0.00314]
    link5.fullinertia = [0.002236, 0.001352, 0.001932, 7.70e-8, 1.87e-7, 0.000421]
    link5.add_joint(
        name="elfin_joint5",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-2.56, 2.56],
        damping=0.8,
        armature=0.03,
    )
    link5.add_geom(
        vis_cls,
        name="elfin_link5_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link5_mesh",
        material=mat_silver.name,
    )
    link5.add_geom(
        col_cls,
        name="elfin_link5_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, -0.02, 0.0],
        size=[0.045, 0.0, 0.0],
        mass=0.0,
        density=0.0,
    )

    # Link 6 (exact URDF quat for rpy=(pi/2, 0, 0))
    link6 = link5.add_body(
        name="elfin_link6",
        pos=[0.0, 0.0, 0.0],
        quat=[0.70710678, 0.70710678, 0.0, 0.0],
    )
    link6.mass = 0.28176
    link6.ipos = [-1.60e-5, -0.00034, 0.12892]
    link6.fullinertia = [0.000142, 0.000145, 0.000252, -3.27e-8, 7.39e-8, -8.86e-8]
    link6.add_joint(
        name="elfin_joint6",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-3.14, 3.14],
        damping=0.5,
        armature=0.02,
    )
    link6.add_geom(
        vis_cls,
        name="elfin_link6_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="elfin_link6_mesh",
        material=mat_silver.name,
    )
    link6.add_geom(
        col_cls,
        name="elfin_link6_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.128],
        size=[0.040, 0.028, 0.0],
        mass=0.0,
        density=0.0,
    )

    # End link (flange at z=0.1565) + Robotiq 2F-140 gripper housing + wrist camera
    end_link = link6.add_body(name="elfin_end_link", pos=[0.0, 0.0, 0.1565])
    end_link.mass = 0.75
    end_link.ipos = [0.0, 0.0, 0.060]
    end_link.inertia = [0.0012, 0.0012, 0.0009]

    # Gripper body visual geometry (Robotiq 2F-140 proportions)
    end_link.add_geom(
        vis_cls,
        name="gripper_coupler_visual",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.010],
        size=[0.039, 0.010, 0.0],
        material=mat_gripper_black.name,
    )
    end_link.add_geom(
        vis_cls,
        name="gripper_housing_cyl_visual",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.058],
        size=[0.037, 0.038, 0.0],
        material=mat_gripper_black.name,
    )
    end_link.add_geom(
        vis_cls,
        name="gripper_knuckle_base_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.106],
        size=[0.024, 0.044, 0.020],
        material=mat_gripper_black.name,
    )
    end_link.add_geom(
        vis_cls,
        name="gripper_knuckle_trim_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.116],
        size=[0.025, 0.018, 0.008],
        material=mat_gripper_silver.name,
    )
    end_link.add_geom(
        col_cls,
        name="gripper_housing_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.062],
        size=[0.038, 0.056, 0.0],
        mass=0.0,
        density=0.0,
        rgba=[0.25, 0.55, 0.90, 0.45],
    )

    # Wrist camera housing + optical camera mounted on +X_end side
    # looking down (+Z_end) and slightly back (-X_end) so fingers enter from bottom
    end_link.add_geom(
        vis_cls,
        name="wrist_cam_housing_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cfg.wrist_cam_pos[0], cfg.wrist_cam_pos[1], cfg.wrist_cam_pos[2] - 0.008],
        size=[0.014, 0.024, 0.012],
        material=mat_gripper_black.name,
    )
    pitch = math.radians(cfg.wrist_cam_pitch_deg)
    # Optical axis (-Z_cam) = [sin(pitch), 0, cos(pitch)] in end_link frame
    # Right (+X_cam) = [0, 1, 0] (+Y_end); Up (+Y_cam) = (-forward) x (+X_cam)
    fwd = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float64)
    cam_x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_y = np.cross(-fwd, cam_x)
    cam_y /= np.linalg.norm(cam_y)
    end_link.add_camera(
        name="wrist",
        pos=list(cfg.wrist_cam_pos),
        xyaxes=[*cam_x.tolist(), *cam_y.tolist()],
        fovy=cfg.wrist_cam_fovy,
    )

    # Grasp midpoint site (group 4, visible semi-transparent coral)
    # Sits right between the two rubber finger pads at z=0.250 from elfin_end_link
    end_link.add_site(
        name="grasp_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.250],
        size=[0.008, 0.0, 0.0],
        rgba=[0.95, 0.25, 0.25, 0.40],
    )

    # Articulated Robotiq 2F-140 fingers (prismatic along +/-Y_end, 0..0.070 m each -> 0..140 mm gap)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        finger = end_link.add_body(name=f"gripper_{side}_finger", pos=[0.0, 0.0, 0.0])
        finger.mass = 0.09
        finger.ipos = [0.0, sign * 0.018, 0.195]
        finger.inertia = [0.00012, 0.00012, 0.00004]
        finger.add_joint(
            name=f"gripper_{side}_finger_joint",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0.0, sign, 0.0],
            range=[0.0, 0.070],
            damping=3.0,
            armature=0.01,
        )
        # Visual outer parallel bar (mimics Robotiq 2F-140 dual linkage in wrist view)
        finger.add_geom(
            vis_cls,
            name=f"gripper_{side}_outer_bar_visual",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, sign * 0.026, 0.165],
            size=[0.010, 0.006, 0.052],
            material=mat_gripper_black.name,
        )
        finger.add_geom(
            vis_cls,
            name=f"gripper_{side}_inner_bar_visual",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, sign * 0.013, 0.178],
            size=[0.009, 0.005, 0.044],
            material=mat_gripper_black.name,
        )
        # Silver knuckle hinge detail visible in real wrist view
        finger.add_geom(
            vis_cls,
            name=f"gripper_{side}_knuckle_pin_visual",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, sign * 0.017, 0.214],
            quat=[0.70710678, 0.0, 0.70710678, 0.0],
            size=[0.006, 0.012, 0.0],
            material=mat_gripper_silver.name,
        )
        # Flat black rubber grasping finger pad: inner face sits at y = 0 when q = 0
        finger.add_geom(
            vis_cls,
            name=f"gripper_{side}_pad_visual",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, sign * 0.0055, 0.246],
            size=[0.0115, 0.0055, 0.028],
            material=mat_gripper_pad.name,
        )
        # High-friction grasping collision pad (group 3, gold semi-transparent)
        pad_col = finger.add_geom(
            col_cls,
            name=f"gripper_{side}_pad_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, sign * 0.0055, 0.246],
            size=[0.0115, 0.0055, 0.028],
            mass=0.0,
            density=0.0,
            condim=4,
            friction=[1.8, 0.06, 0.002],
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            priority=1,
            rgba=[0.90, 0.80, 0.15, 0.55],
        )
        del pad_col
        finger.add_geom(
            col_cls,
            name=f"gripper_{side}_bar_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, sign * 0.022, 0.172],
            size=[0.010, 0.010, 0.045],
            mass=0.0,
            density=0.0,
            rgba=[0.95, 0.55, 0.15, 0.45],
        )

    # Exclude adjacent arm link and gripper-base self-collisions
    adjacent_pairs = [
        ("elfin_base", "elfin_link1"),
        ("elfin_link1", "elfin_link2"),
        ("elfin_link2", "elfin_link3"),
        ("elfin_link3", "elfin_link4"),
        ("elfin_link4", "elfin_link5"),
        ("elfin_link5", "elfin_link6"),
        ("elfin_link6", "elfin_end_link"),
        ("elfin_end_link", "gripper_left_finger"),
        ("elfin_end_link", "gripper_right_finger"),
    ]
    for b1, b2 in adjacent_pairs:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # Position servos for the 6 arm joints (matched to implicitfast)
    arm_gains = [
        ("elfin_joint1", 1200.0, 350.0, (-3.14, 3.14)),
        ("elfin_joint2", 1400.0, 350.0, (-2.35, 2.35)),
        ("elfin_joint3", 1000.0, 200.0, (-2.61, 2.61)),
        ("elfin_joint4", 600.0, 150.0, (-3.14, 3.14)),
        ("elfin_joint5", 500.0, 80.0, (-2.56, 2.56)),
        ("elfin_joint6", 350.0, 69.0, (-3.14, 3.14)),
    ]
    for jname, kp, flim, crange in arm_gains:
        act = spec.add_actuator(
            name=f"act_{jname}",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=kp, dampratio=1.0)
        act.forcelimited = True
        act.forcerange = [-flim, flim]
        act.ctrllimited = True
        act.ctrlrange = list(crange)

    # Force-limited position servos for left & right Robotiq fingers
    for side in ("left", "right"):
        act = spec.add_actuator(
            name=f"act_gripper_{side}",
            target=f"gripper_{side}_finger_joint",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=280.0, dampratio=1.0)
        act.forcelimited = True
        act.forcerange = [-28.0, 28.0]
        act.ctrllimited = True
        act.ctrlrange = [0.0, 0.070]


def _add_workspace_and_duck(spec: mujoco.MjSpec, cfg: SceneConfig, vis_cls: Any, col_cls: Any) -> None:
    """Add desk, blue iFixit mat, white Rhodia paper, office backdrop, and dynamic yellow duck."""
    _ensure_textures()

    # Textures & materials
    tex_mat = spec.add_texture(
        name="ifixit_mat_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(TEX_DIR / "ifixit_mat.png"),
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    tex_paper = spec.add_texture(
        name="rhodia_paper_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(TEX_DIR / "rhodia_paper.png"),
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    tex_desk = spec.add_texture(
        name="desk_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(TEX_DIR / "desk_black.png"),
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    tex_floor = spec.add_texture(
        name="floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(TEX_DIR / "office_floor.png"),
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    del tex_mat, tex_paper, tex_desk, tex_floor

    mat_desk = spec.add_material(
        name="desk_material",
        rgba=list(cfg.desk_tint),
        specular=0.12,
        shininess=0.20,
        roughness=0.72,
    )
    mat_desk.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "desk_tex"
    mat_desk.texrepeat = [2.0, 2.0]

    mat_floor = spec.add_material(
        name="floor_material",
        rgba=[0.95, 0.94, 0.91, 1.0],
        specular=0.15,
        shininess=0.25,
        roughness=0.60,
    )
    mat_floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    mat_floor.texrepeat = [6.0, 6.0]

    mat_ifixit = spec.add_material(
        name="ifixit_mat_material",
        rgba=list(cfg.mat_tint),
        specular=0.25,
        shininess=0.35,
        roughness=0.42,
    )
    mat_ifixit.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ifixit_mat_tex"

    mat_tray = spec.add_material(
        name="ifixit_tray_material",
        rgba=[0.10, 0.10, 0.11, 1.0],
        specular=0.20,
        shininess=0.30,
        roughness=0.55,
    )

    mat_paper = spec.add_material(
        name="rhodia_paper_material",
        rgba=list(cfg.paper_tint),
        specular=0.05,
        shininess=0.08,
        roughness=0.88,
    )
    mat_paper.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "rhodia_paper_tex"

    mat_duck = spec.add_material(
        name="yellow_duck_material",
        rgba=list(cfg.duck_rgba),
        specular=0.28,
        shininess=0.38,
        roughness=0.38,
    )
    mat_beak = spec.add_material(
        name="duck_beak_material",
        rgba=[0.95, 0.36, 0.05, 1.0],
        specular=0.25,
        shininess=0.35,
        roughness=0.40,
    )
    mat_eye = spec.add_material(
        name="duck_eye_material",
        rgba=[0.04, 0.04, 0.05, 1.0],
        specular=0.70,
        shininess=0.85,
        roughness=0.15,
    )

    # Office floor below the table (realistic lab depth in top camera view)
    spec.worldbody.add_geom(
        vis_cls,
        name="office_floor_visual",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.74],
        size=[4.0, 4.0, 0.1],
        material=mat_floor.name,
    )

    # Black worktable top (surface at z = cfg.table_top_z = 0.0)
    table_thickness = 0.045
    table_body = spec.worldbody.add_body(
        name="worktable",
        pos=[0.02, -0.10, cfg.table_top_z - table_thickness * 0.5],
    )
    table_body.add_geom(
        vis_cls,
        name="worktable_top_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.28, table_thickness * 0.5],
        material=mat_desk.name,
    )
    # Table legs / frame for realism in top view
    for lx in (-0.25, 0.25):
        for ly in (-0.25, 0.25):
            table_body.add_geom(
                vis_cls,
                name=f"worktable_leg_{int(lx*100)}_{int(ly*100)}_visual",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[lx, ly, -0.37],
                size=[0.02, 0.02, 0.35],
                material=mat_tray.name,
            )
    table_body.add_geom(
        col_cls,
        name="worktable_top_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.28, table_thickness * 0.5],
        condim=4,
        friction=[0.9, 0.02, 0.002],
        rgba=[0.20, 0.75, 0.35, 0.35],
    )

    # Blue iFixit magnetic project mat + black raised parts tray along back (-Y) edge
    mx, my = cfg.mat_center
    ml, mw, mh = cfg.mat_size
    mat_z = cfg.table_top_z + mh * 0.5
    mat_body = spec.worldbody.add_body(name="blue_mat", pos=[mx, my, mat_z])
    # Rotate mat 180 deg around Z so footer strip faces +Y (robot base / bottom of wrist cam)
    mat_body.add_geom(
        vis_cls,
        name="blue_mat_surface_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        quat=[0.0, 0.0, 0.0, 1.0],
        size=[ml * 0.5, mw * 0.5, mh * 0.5],
        material=mat_ifixit.name,
    )
    # Black raised iFixit parts tray along far edge (-Y side) matching real_top_start.jpg
    tray_w = 0.055
    mat_body.add_geom(
        vis_cls,
        name="blue_mat_tray_base_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -(mw * 0.5 + tray_w * 0.5), 0.001],
        size=[ml * 0.5 + 0.012, tray_w * 0.5, 0.0025],
        material=mat_tray.name,
    )
    # Compartment divider ribs inside the raised black tray
    for k in range(-3, 4):
        mat_body.add_geom(
            vis_cls,
            name=f"blue_mat_tray_rib_{k+3}_visual",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[k * (ml / 6.0), -(mw * 0.5 + tray_w * 0.5), 0.0055],
            size=[0.003, tray_w * 0.46, 0.004],
            material=mat_tray.name,
        )
    # Outer rim around tray
    mat_body.add_geom(
        vis_cls,
        name="blue_mat_tray_rim_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -(mw * 0.5 + tray_w), 0.0055],
        size=[ml * 0.5 + 0.012, 0.004, 0.004],
        material=mat_tray.name,
    )
    mat_body.add_geom(
        col_cls,
        name="blue_mat_surface_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[ml * 0.5, mw * 0.5, mh * 0.5],
        condim=4,
        friction=[1.0, 0.03, 0.003],
        rgba=[0.25, 0.55, 0.90, 0.45],
    )

    # White Rhodia paper pad target on top of the blue mat
    px, py = cfg.paper_center
    pl, pw, ph = cfg.paper_size
    paper_z = cfg.table_top_z + mh + ph * 0.5
    paper_body = spec.worldbody.add_body(
        name="white_paper",
        pos=[px, py, paper_z],
        quat=_quat_from_z_yaw(cfg.paper_yaw_rad),
    )
    paper_body.add_geom(
        vis_cls,
        name="white_paper_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        quat=[0.0, 0.0, 0.0, 1.0],
        size=[pl * 0.5, pw * 0.5, ph * 0.5],
        material=mat_paper.name,
    )
    paper_body.add_geom(
        col_cls,
        name="white_paper_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[pl * 0.5, pw * 0.5, ph * 0.5],
        condim=4,
        friction=[0.95, 0.03, 0.003],
        rgba=[0.95, 0.95, 0.95, 0.40],
    )
    paper_body.add_site(
        name="paper_target_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.008],
        size=[pl * 0.42, pw * 0.42, 0.005],
        rgba=[0.15, 0.80, 0.85, 0.30],
    )

    # Dynamic yellow rubber duck (movable freejoint body!)
    s = float(cfg.duck_scale)
    duck = spec.worldbody.add_body(
        name="yellow_duck",
        pos=list(cfg.duck_pos),
        quat=_quat_from_z_yaw(cfg.duck_yaw_rad),
    )
    duck.add_freejoint(name="yellow_duck_freejoint")

    # Visual parts: smooth rubber duck silhouette (base z=0 flush with resting surface)
    duck.add_geom(
        vis_cls,
        name="duck_body_visual",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.0, 0.0, 0.017 * s],
        size=[0.029 * s, 0.024 * s, 0.017 * s],
        material=mat_duck.name,
    )
    duck.add_geom(
        vis_cls,
        name="duck_tail_visual",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[-0.024 * s, 0.0, 0.025 * s],
        quat=[0.9239, 0.0, -0.3827, 0.0],
        size=[0.011 * s, 0.009 * s, 0.007 * s],
        material=mat_duck.name,
    )
    duck.add_geom(
        vis_cls,
        name="duck_head_visual",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.011 * s, 0.0, 0.038 * s],
        size=[0.0165 * s, 0.0, 0.0],
        material=mat_duck.name,
    )
    duck.add_geom(
        vis_cls,
        name="duck_beak_visual",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.027 * s, 0.0, 0.036 * s],
        size=[0.0075 * s, 0.0065 * s, 0.0038 * s],
        material=mat_beak.name,
    )
    for eside, esign in (("left", 1.0), ("right", -1.0)):
        duck.add_geom(
            vis_cls,
            name=f"duck_eye_{eside}_visual",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0225 * s, esign * 0.0085 * s, 0.043 * s],
            size=[0.0024 * s, 0.0, 0.0],
            material=mat_eye.name,
        )

    # Collision geoms: flat-bottomed cylinder + rounded body + head so duck stands
    # stably upright on the mat AND grasps cleanly between parallel 2F-140 finger pads
    total_mass = float(cfg.duck_mass_kg)
    duck.add_geom(
        col_cls,
        name="duck_base_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.012 * s],
        size=[0.0235 * s, 0.012 * s, 0.0],
        mass=total_mass * 0.65,
        condim=4,
        friction=[1.1, 0.04, 0.004],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        rgba=[0.98, 0.84, 0.06, 0.45],
    )
    duck.add_geom(
        col_cls,
        name="duck_body_col",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.0, 0.0, 0.019 * s],
        size=[0.028 * s, 0.0235 * s, 0.015 * s],
        mass=total_mass * 0.20,
        condim=4,
        friction=[1.1, 0.04, 0.004],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        rgba=[0.98, 0.84, 0.06, 0.45],
    )
    duck.add_geom(
        col_cls,
        name="duck_head_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.011 * s, 0.0, 0.038 * s],
        size=[0.016 * s, 0.0, 0.0],
        mass=total_mass * 0.15,
        condim=4,
        friction=[1.1, 0.04, 0.004],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        rgba=[0.95, 0.55, 0.15, 0.45],
    )
    duck.add_site(
        name="duck_grasp_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.003 * s, 0.0, 0.024 * s],
        size=[0.008, 0.0, 0.0],
        rgba=[0.95, 0.25, 0.25, 0.40],
    )

    # Overhead / side `top` camera calibrated to match real_top_start.jpg
    spec.worldbody.add_camera(
        name="top",
        pos=list(cfg.top_cam_pos),
        xyaxes=_lookat_xyaxes(cfg.top_cam_pos, cfg.top_cam_target),
        fovy=cfg.top_cam_fovy,
    )


def build_scene_spec(cfg: SceneConfig | None = None) -> mujoco.MjSpec:
    """Construct and return the complete Elfin5 tabletop MuJoCo MjSpec."""
    cfg = cfg or SceneConfig()
    spec = mujoco.MjSpec()
    spec.modelname = "elfin5_vla_tabletop"
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    # Physics tuning (mujoco-spec-editing baseline overrides)
    spec.option.timestep = PHYSICS_TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.gravity = [0.0, 0.0, -9.81]

    # Single consolidated <visual> settings
    spec.visual.global_.offwidth = cfg.offwidth
    spec.visual.global_.offheight = cfg.offheight
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = list(cfg.headlight_ambient)
    spec.visual.headlight.diffuse = list(cfg.headlight_diffuse)
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]
    spec.visual.rgba.haze = [0.85, 0.87, 0.89, 1.0]

    # Skybox backdrop so top camera background looks clean like an office room
    spec.add_texture(
        name="office_skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.85, 0.84],
        rgb2=[0.74, 0.75, 0.73],
        width=256,
        height=256,
    )

    # Default classes: visual (group 2, zero mass) & collision (group 3, semi-transparent)
    vis_cls = spec.add_default("visual", spec.default)
    vis_cls.geom.group = 2
    vis_cls.geom.contype = 0
    vis_cls.geom.conaffinity = 0
    vis_cls.geom.density = 0.0
    vis_cls.geom.mass = 0.0

    col_cls = spec.add_default("collision", spec.default)
    col_cls.geom.group = 3
    col_cls.geom.contype = 1
    col_cls.geom.conaffinity = 1
    col_cls.geom.condim = 4
    col_cls.geom.friction = [0.9, 0.03, 0.003]
    col_cls.geom.solref = [0.005, 1.0]
    col_cls.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    col_cls.geom.rgba = [0.20, 0.75, 0.35, 0.45]

    # Overhead lights
    spec.worldbody.add_light(
        name="key_light",
        pos=list(cfg.key_light_pos),
        dir=[0.1, -0.25, -1.0],
        diffuse=list(cfg.key_light_diffuse),
        specular=[0.22, 0.22, 0.22],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=list(cfg.fill_light_pos),
        dir=[-0.35, 0.35, -1.0],
        diffuse=list(cfg.fill_light_diffuse),
        specular=[0.08, 0.08, 0.08],
        castshadow=False,
    )

    # Declare robot (hub body) first, then workspace & dynamic duck
    _add_arm_and_gripper(spec, cfg, vis_cls, col_cls)
    _add_workspace_and_duck(spec, cfg, vis_cls, col_cls)
    return spec


def compile_scene(cfg: SceneConfig | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build and compile the scene into (MjModel, MjData) initialized at home pose."""
    spec = build_scene_spec(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    set_robot_state(model, data, DEFAULT_HOME_JOINTS_DEG, DEFAULT_OPEN_GRIPPER_MM)
    mujoco.mj_forward(model, data)
    return model, data


def set_robot_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints_deg: tuple[float, ...] | list[float] | np.ndarray,
    gripper_mm: float,
) -> None:
    """Set robot joint positions (deg) + gripper opening (mm) and matching actuator ctrl."""
    for i, jname in enumerate(ARM_JOINT_NAMES):
        rad = math.radians(float(joints_deg[i]))
        data.joint(jname).qpos[0] = rad
        data.joint(jname).qvel[0] = 0.0
        data.actuator(f"act_{jname}").ctrl[0] = rad

    clamped_mm = max(0.0, min(140.0, float(gripper_mm)))
    finger_m = clamped_mm / 2000.0
    for side in ("left", "right"):
        data.joint(f"gripper_{side}_finger_joint").qpos[0] = finger_m
        data.joint(f"gripper_{side}_finger_joint").qvel[0] = 0.0
        data.actuator(f"act_gripper_{side}").ctrl[0] = finger_m


def command_robot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints_deg: tuple[float, ...] | list[float] | np.ndarray,
    gripper_mm: float,
) -> None:
    """Set actuator targets for arm joints (deg) and gripper opening (mm)."""
    for i, jname in enumerate(ARM_JOINT_NAMES):
        data.actuator(f"act_{jname}").ctrl[0] = math.radians(float(joints_deg[i]))
    clamped_mm = max(0.0, min(140.0, float(gripper_mm)))
    finger_m = clamped_mm / 2000.0
    data.actuator("act_gripper_left").ctrl[0] = finger_m
    data.actuator("act_gripper_right").ctrl[0] = finger_m


def read_robot_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    commanded_gripper_mm: float | None = None,
) -> np.ndarray:
    """Read 7-D state [j1..j6 (deg), gripper_pos_mm] matching LeRobot Elfin5 schema."""
    q_deg = [math.degrees(float(data.joint(jname).qpos[0])) for jname in ARM_JOINT_NAMES]
    if commanded_gripper_mm is not None:
        g_mm = float(commanded_gripper_mm)
    else:
        left_m = float(data.joint("gripper_left_finger_joint").qpos[0])
        right_m = float(data.joint("gripper_right_finger_joint").qpos[0])
        g_mm = (left_m + right_m) * 1000.0
    return np.asarray([*q_deg, g_mm], dtype=np.float32)


def make_render_options(show_collisions: bool = False, show_sites: bool = False) -> mujoco.MjvOption:
    """Create standard MjvOption showing visual geoms (group 2) and hiding colliders (group 3)."""
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0] = True
    opt.geomgroup[1] = True
    opt.geomgroup[2] = True
    opt.geomgroup[3] = bool(show_collisions)
    opt.sitegroup[:] = False
    opt.sitegroup[4] = bool(show_sites)
    return opt


def sample_randomized_config(
    rng: np.random.Generator,
    domain_rand: bool = True,
) -> SceneConfig:
    """Sample a randomized SceneConfig for diverse synthetic pick-and-place episodes."""
    cfg = SceneConfig()

    # Randomize white paper across the entire blue mat (both left and right sides,
    # matching real dataset sessions where the paper & duck swap sides).
    mx, my = cfg.mat_center
    ml, mw, _ = cfg.mat_size
    pl, pw, _ = cfg.paper_size

    if domain_rand:
        # Randomly choose left half or right half of the blue mat (50/50) so the
        # policy must visually locate the white paper rather than memorizing one side.
        if rng.random() < 0.5:
            paper_x = float(rng.uniform(-0.058, 0.002))   # left half (near robot base)
        else:
            paper_x = float(rng.uniform(-0.172, -0.112))  # right half (far from base)
        paper_y = float(rng.uniform(-0.240, -0.184))
        paper_yaw = float(rng.uniform(-0.24, 0.24))
    else:
        paper_x, paper_y, paper_yaw = -0.032, -0.200, 0.03

    cfg.paper_center = (paper_x, paper_y)
    cfg.paper_yaw_rad = paper_yaw

    # Sample yellow duck on any open area of the blue mat strictly outside the
    # rotated paper footprint (+3.8 cm clearance for duck radius & gripper pads).
    c_inv, s_inv = math.cos(-paper_yaw), math.sin(-paper_yaw)
    clear_x = pl * 0.5 + 0.038
    clear_y = pw * 0.5 + 0.038
    duck_x_min, duck_x_max = mx - ml * 0.5 + 0.030, mx + ml * 0.5 - 0.030
    duck_y_min, duck_y_max = my - mw * 0.5 + 0.032, my + mw * 0.5 - 0.032

    duck_x, duck_y = -0.150, -0.198
    for _ in range(120):
        cand_x = float(rng.uniform(duck_x_min, duck_x_max))
        cand_y = float(rng.uniform(duck_y_min, duck_y_max))
        # Transform candidate into paper's local rotated frame
        dx = cand_x - paper_x
        dy = cand_y - paper_y
        lx = c_inv * dx - s_inv * dy
        ly = s_inv * dx + c_inv * dy
        if abs(lx) > clear_x or abs(ly) > clear_y:
            duck_x, duck_y = cand_x, cand_y
            break
    cfg.duck_pos = (duck_x, duck_y, cfg.table_top_z + cfg.mat_size[2] + 0.001)
    cfg.duck_yaw_rad = float(rng.uniform(-math.pi, math.pi))

    if domain_rand:
        cfg.duck_scale = float(rng.uniform(0.92, 1.08))
        cfg.duck_mass_kg = float(rng.uniform(0.035, 0.065))

        # Subtle camera pose & FOV jitter (simulates mounting / calibration variance)
        cfg.top_cam_pos = (
            cfg.top_cam_pos[0] + float(rng.uniform(-0.025, 0.025)),
            cfg.top_cam_pos[1] + float(rng.uniform(-0.025, 0.025)),
            cfg.top_cam_pos[2] + float(rng.uniform(-0.020, 0.020)),
        )
        cfg.top_cam_target = (
            cfg.top_cam_target[0] + float(rng.uniform(-0.015, 0.015)),
            cfg.top_cam_target[1] + float(rng.uniform(-0.015, 0.015)),
            cfg.top_cam_target[2] + float(rng.uniform(-0.008, 0.008)),
        )
        cfg.top_cam_fovy = float(cfg.top_cam_fovy + rng.uniform(-2.0, 2.0))
        cfg.wrist_cam_pos = (
            cfg.wrist_cam_pos[0] + float(rng.uniform(-0.004, 0.004)),
            cfg.wrist_cam_pos[1] + float(rng.uniform(-0.004, 0.004)),
            cfg.wrist_cam_pos[2] + float(rng.uniform(-0.004, 0.004)),
        )
        cfg.wrist_cam_pitch_deg = float(cfg.wrist_cam_pitch_deg + rng.uniform(-2.0, 2.0))
        cfg.wrist_cam_fovy = float(cfg.wrist_cam_fovy + rng.uniform(-2.0, 2.0))

        # Lighting & color domain randomization
        kd = float(rng.uniform(0.62, 0.92))
        warmth = float(rng.uniform(-0.04, 0.04))
        cfg.key_light_diffuse = (kd + warmth, kd, kd - warmth)
        cfg.key_light_pos = (
            float(rng.uniform(-0.45, 0.15)),
            float(rng.uniform(-0.05, 0.45)),
            float(rng.uniform(1.10, 1.55)),
        )
        fd = float(rng.uniform(0.30, 0.54))
        cfg.fill_light_diffuse = (fd, fd, fd + 0.02)
        ha = float(rng.uniform(0.26, 0.42))
        cfg.headlight_ambient = (ha, ha, ha)

        # Slight tint variations on duck, mat, paper, desk
        cfg.duck_rgba = (
            float(np.clip(0.98 + rng.uniform(-0.05, 0.02), 0.0, 1.0)),
            float(np.clip(0.84 + rng.uniform(-0.08, 0.06), 0.0, 1.0)),
            float(np.clip(0.06 + rng.uniform(-0.04, 0.08), 0.0, 1.0)),
            1.0,
        )
        mt = float(rng.uniform(0.88, 1.06))
        cfg.mat_tint = (min(1.0, mt), min(1.0, mt), min(1.0, mt), 1.0)
        pt = float(rng.uniform(0.92, 1.0))
        cfg.paper_tint = (pt, pt, min(1.0, pt + float(rng.uniform(-0.02, 0.02))), 1.0)

    return cfg
