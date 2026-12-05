#!/usr/bin/env python3
"""Gazebo <-> HansRobot ASCII TCP + HTTP MJPEG bridge for off-site Elfin5 VLA testing.

Runs inside the ROS 2 Foxy container alongside ``elfin5_vla_sim.launch.py`` and
exposes Gazebo through the exact interfaces used by ``elfin5_vla_bridge``:
  - HansRobot ASCII TCP protocol (default 0.0.0.0:10004)
  - Dual MJPEG camera streams + reset/status HTTP API (default 0.0.0.0:6082)
"""

import json
import math
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray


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
# Software limits from elfin5_vla_bridge/robot/safety.py (degrees)
JOINT_LIMITS_DEG = (
    (-180.0, 180.0),
    (-134.6, 134.6),
    (-149.5, 149.5),
    (-180.0, 180.0),
    (-146.7, 146.7),
    (-180.0, 180.0),
)


def _rot_rpy(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _tf_xyz_rpy(xyz, rpy):
    mat = np.eye(4)
    mat[:3, :3] = _rot_rpy(*rpy)
    mat[:3, 3] = xyz
    return mat


def _tf_rz(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    mat = np.eye(4)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    return mat


def elfin5_fk_mm_deg(joints_deg):
    """Compute Elfin5 end-link pose [X, Y, Z, RX, RY, RZ] in mm and degrees."""
    q = [math.radians(float(v)) for v in joints_deg]
    mat = (
        _tf_xyz_rpy((0.0, 0.0, 0.22), (0.0, 0.0, 0.0))
        @ _tf_rz(q[0])
        @ _tf_xyz_rpy((0.0, 0.0, 0.0), (1.5708, 0.0, 0.0))
        @ _tf_rz(q[1])
        @ _tf_xyz_rpy((0.0, 0.38, 0.0), (3.1416, 0.0, 1.5708))
        @ _tf_rz(q[2])
        @ _tf_xyz_rpy((0.0, 0.0, 0.0), (1.5708, 0.0, 1.5708))
        @ _tf_rz(q[3])
        @ _tf_xyz_rpy((0.0, 0.0, 0.42), (-1.5708, 0.0, 0.0))
        @ _tf_rz(q[4])
        @ _tf_xyz_rpy((0.0, 0.0, 0.0), (1.5708, 0.0, 0.0))
        @ _tf_rz(q[5])
        @ _tf_xyz_rpy((0.0, 0.0, 0.1565), (0.0, 0.0, 0.0))
    )
    x_mm, y_mm, z_mm = (float(mat[i, 3]) * 1000.0 for i in range(3))
    r = mat[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        rx = math.atan2(r[2, 1], r[2, 2])
        ry = math.atan2(-r[2, 0], sy)
        rz = math.atan2(r[1, 0], r[0, 0])
    else:
        rx = math.atan2(-r[1, 2], r[1, 1])
        ry = math.atan2(-r[2, 0], sy)
        rz = 0.0
    return [
        x_mm,
        y_mm,
        z_mm,
        math.degrees(rx),
        math.degrees(ry),
        math.degrees(rz),
    ]


class CameraBuffer:
    """Thread-safe latest JPEG buffer for one ROS image topic."""

    def __init__(self, name, jpeg_quality=85):
        self.name = name
        self.jpeg_quality = int(jpeg_quality)
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._stamp = None

    def update_from_ros_image(self, msg):
        height = int(msg.height)
        width = int(msg.width)
        encoding = (msg.encoding or "").lower()
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if encoding == "rgb8":
            frame = data.reshape((height, width, 3))
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif encoding == "bgr8":
            bgr = data.reshape((height, width, 3))
        elif encoding == "rgba8":
            frame = data.reshape((height, width, 4))
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        else:
            return
        if bgr.shape[1] != 640 or bgr.shape[0] != 480:
            bgr = cv2.resize(bgr, (640, 480))
        ok, encoded = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            return
        jpeg_bytes = encoded.tobytes()
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._stamp = time.monotonic()
            self._cond.notify_all()

    def latest_jpeg(self):
        with self._cond:
            return self._jpeg, self._seq, self._stamp

    def wait_next(self, last_seq, timeout=1.0):
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait_for(
                    lambda: self._seq > last_seq, timeout=max(0.0, timeout)
                )
            return self._jpeg, self._seq, self._stamp

    def status(self):
        with self._cond:
            age = (
                round(time.monotonic() - self._stamp, 3)
                if self._stamp is not None
                else None
            )
            return {
                "camera": self.name,
                "frames": self._seq,
                "last_frame_age_sec": age,
            }


class GazeboVlaBridgeNode(Node):
    """Bridges Gazebo ros2_control & cameras to HansRobot TCP + HTTP MJPEG."""

    def __init__(self, initial_joints_deg=None, initial_gripper_mm=90.0):
        super().__init__("elfin_gazebo_vla_bridge")
        self._lock = threading.RLock()
        self._arm_positions_deg = [0.0] * 6
        self._joint_state_received = False
        self._last_joint_stamp = None
        self._servo_active = False
        self._gripper_target_mm = float(initial_gripper_mm)
        self._gripper_moving_until = 0.0
        self._initial_pose_applied = False
        self._initial_joints_deg = (
            [float(x) for x in initial_joints_deg]
            if initial_joints_deg is not None
            else None
        )
        self._commanded_arm_deg = None

        self.cameras = {
            "top": CameraBuffer("top"),
            "wrist": CameraBuffer("wrist"),
        }

        self._arm_pub = self.create_publisher(
            Float64MultiArray, "/elfin_arm_position_controller/commands", 10
        )
        self._gripper_pub = self.create_publisher(
            Float64MultiArray, "/elfin_gripper_position_controller/commands", 10
        )

        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 20)
        self.create_subscription(
            Image,
            "/sim_cameras/top/image_raw",
            lambda msg: self.cameras["top"].update_from_ros_image(msg),
            5,
        )
        self.create_subscription(
            Image,
            "/sim_cameras/wrist/image_raw",
            lambda msg: self.cameras["wrist"].update_from_ros_image(msg),
            5,
        )

        # Periodically apply initial pose once controllers are ready and keep
        # holding the last commanded pose smoothly.
        self._startup_timer = self.create_timer(0.25, self._on_startup_tick)
        self.get_logger().info("Gazebo VLA bridge node initialized")

    def _on_startup_tick(self):
        with self._lock:
            if not self._joint_state_received:
                return
            if not self._initial_pose_applied and self._initial_joints_deg is not None:
                if (
                    self._arm_pub.get_subscription_count() > 0
                    and self._gripper_pub.get_subscription_count() > 0
                ):
                    self._publish_arm_deg(self._initial_joints_deg)
                    self._publish_gripper_mm(self._gripper_target_mm)
                    self._initial_pose_applied = True
                    self.get_logger().info(
                        "Applied initial Gazebo sim pose: joints_deg={} gripper_mm={}".format(
                            [round(v, 2) for v in self._initial_joints_deg],
                            round(self._gripper_target_mm, 1),
                        )
                    )

    def _on_joint_state(self, msg):
        name_to_pos = dict(zip(msg.name, msg.position))
        if not all(name in name_to_pos for name in ARM_JOINT_NAMES):
            return
        positions_deg = [
            math.degrees(float(name_to_pos[name])) for name in ARM_JOINT_NAMES
        ]
        with self._lock:
            self._arm_positions_deg = positions_deg
            self._joint_state_received = True
            self._last_joint_stamp = time.monotonic()

    def _publish_arm_deg(self, positions_deg):
        msg = Float64MultiArray()
        msg.data = [math.radians(float(v)) for v in positions_deg]
        self._arm_pub.publish(msg)
        self._commanded_arm_deg = [float(v) for v in positions_deg]

    def _publish_gripper_mm(self, position_mm):
        clamped = max(0.0, min(140.0, float(position_mm)))
        finger_m = clamped / 2000.0  # each finger moves 0..0.07 m -> 0..140 mm opening
        msg = Float64MultiArray()
        msg.data = [finger_m, finger_m]
        self._gripper_pub.publish(msg)
        self._gripper_target_mm = clamped

    def get_joints_deg(self, max_age_sec=5.0):
        with self._lock:
            fresh = (
                self._joint_state_received
                and self._last_joint_stamp is not None
                and (time.monotonic() - self._last_joint_stamp) <= max_age_sec
            )
            return list(self._arm_positions_deg), fresh

    def start_servo(self):
        with self._lock:
            _, fresh = self.get_joints_deg()
            if not fresh:
                raise RuntimeError("No fresh /joint_states received from Gazebo")
            if self._arm_pub.get_subscription_count() < 1:
                raise RuntimeError("Gazebo arm position controller is not subscribed yet")
            self._servo_active = True

    def push_servo_j(self, positions_deg):
        if len(positions_deg) != 6 or not all(
            math.isfinite(float(v)) for v in positions_deg
        ):
            raise ValueError("PushServoJ requires 6 finite values")
        for idx, (val, bounds) in enumerate(zip(positions_deg, JOINT_LIMITS_DEG)):
            if not bounds[0] - 1.0 <= float(val) <= bounds[1] + 1.0:
                raise ValueError(
                    "Joint {} value {} outside limits {}".format(idx + 1, val, bounds)
                )
        with self._lock:
            if not self._servo_active:
                raise RuntimeError("Servo mode not started")
            self._publish_arm_deg(positions_deg)

    def stop_servo(self):
        with self._lock:
            self._servo_active = False
            if self._joint_state_received:
                self._publish_arm_deg(self._arm_positions_deg)

    def set_gripper_mm(self, position_mm):
        clamped = max(0.0, min(140.0, float(position_mm)))
        with self._lock:
            changed = abs(clamped - self._gripper_target_mm) > 0.5
            self._publish_gripper_mm(clamped)
            if changed:
                self._gripper_moving_until = time.monotonic() + 0.25

    def is_gripper_moving(self):
        with self._lock:
            return time.monotonic() < self._gripper_moving_until

    def reset_pose(self, joints_deg, gripper_mm=None, timeout_sec=3.0):
        """Move Gazebo arm (and optional gripper) directly to a start pose."""
        if len(joints_deg) != 6 or not all(math.isfinite(float(v)) for v in joints_deg):
            raise ValueError("joints_deg must contain 6 finite values")
        target = [float(v) for v in joints_deg]
        with self._lock:
            if self._arm_pub.get_subscription_count() < 1:
                raise RuntimeError("Gazebo arm position controller is not subscribed")
            self._servo_active = False
            self._publish_arm_deg(target)
            if gripper_mm is not None:
                self._publish_gripper_mm(gripper_mm)
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while time.monotonic() < deadline:
            current, ready = self.get_joints_deg()
            if ready and max(abs(a - b) for a, b in zip(current, target)) < 0.5:
                return current
            with self._lock:
                self._publish_arm_deg(target)
            time.sleep(0.05)
        current, _ = self.get_joints_deg()
        return current

    def status_dict(self):
        with self._lock:
            age = (
                round(time.monotonic() - self._last_joint_stamp, 3)
                if self._last_joint_stamp is not None
                else None
            )
            return {
                "joint_state_received": self._joint_state_received,
                "joint_state_age_sec": age,
                "joints_deg": [round(v, 4) for v in self._arm_positions_deg],
                "gripper_target_mm": round(self._gripper_target_mm, 2),
                "servo_active": self._servo_active,
                "arm_controller_subscribers": self._arm_pub.get_subscription_count(),
                "gripper_controller_subscribers": self._gripper_pub.get_subscription_count(),
                "cameras": {
                    name: buf.status() for name, buf in self.cameras.items()
                },
            }

    def handle_tcp_command(self, raw_command):
        """Parse and execute one semicolon-terminated HansRobot ASCII command."""
        text = raw_command.strip()
        if text.endswith(";"):
            text = text[:-1]
        parts = [part.strip() for part in text.split(",") if part.strip() != ""]
        if not parts:
            return "Unknown,Fail,1,;"
        cmd = parts[0]
        try:
            if cmd == "ReadDCSStatus":
                return "ReadDCSStatus,OK,10,;"

            if cmd == "ReadRobotState":
                with self._lock:
                    moving = 1 if self._servo_active else 0
                # Format: moving, power, error, ... (at least 8 ints)
                return "ReadRobotState,OK,{},1,0,0,0,0,0,0,;".format(moving)

            if cmd == "ReadAcsActualPos":
                joints, ready = self.get_joints_deg()
                if not ready:
                    return "ReadAcsActualPos,Fail,1001,;"
                formatted = ",".join("{:.6f}".format(v) for v in joints)
                return "ReadAcsActualPos,OK,{},;".format(formatted)

            if cmd == "ReadPcsActualPos":
                joints, ready = self.get_joints_deg()
                if not ready:
                    return "ReadPcsActualPos,Fail,1001,;"
                pose = elfin5_fk_mm_deg(joints)
                formatted = ",".join("{:.6f}".format(v) for v in pose)
                return "ReadPcsActualPos,OK,{},;".format(formatted)

            if cmd == "StartServo":
                self.start_servo()
                return "StartServo,OK,;"

            if cmd == "PushServoJ":
                # PushServoJ,<robot_id>,j1,j2,j3,j4,j5,j6
                if len(parts) < 8:
                    return "PushServoJ,Fail,2,;"
                values = [float(v) for v in parts[2:8]]
                self.push_servo_j(values)
                return "PushServoJ,OK,;"

            if cmd == "SetRobotiq":
                # SetRobotiq,<position_mm>,<speed>,<force>
                if len(parts) < 2:
                    return "SetRobotiq,Fail,2,;"
                self.set_gripper_mm(float(parts[1]))
                return "SetRobotiq,OK,;"

            if cmd == "RobotiqStatus":
                if self.is_gripper_moving():
                    return "RobotiqStatus,OK,0,3,1,1,;"
                return "RobotiqStatus,OK,3,3,1,1,;"

            if cmd == "RobotIQReset":
                self.set_gripper_mm(0.0)
                return "RobotIQReset,OK,;"

            if cmd == "GrpStop":
                self.stop_servo()
                return "GrpStop,OK,;"

            if cmd == "SetOverride":
                return "SetOverride,OK,;"

            if cmd == "SimResetPose":
                # SimResetPose,<robot_id>,j1..j6[,gripper_mm]
                if len(parts) < 8:
                    return "SimResetPose,Fail,2,;"
                joints = [float(v) for v in parts[2:8]]
                gripper = float(parts[8]) if len(parts) >= 9 else None
                self.reset_pose(joints, gripper_mm=gripper)
                return "SimResetPose,OK,;"

            return "{},Fail,999,;".format(cmd)
        except Exception as exc:
            self.get_logger().warning("TCP command {!r} failed: {}".format(cmd, exc))
            return "{},Fail,500,;".format(cmd)


class HansRobotSimTcpServer:
    """Multi-client TCP server speaking the HansRobot ASCII protocol."""

    def __init__(self, node, host="0.0.0.0", port=10004):
        self.node = node
        self.host = host
        self.port = int(port)
        self._stop = threading.Event()
        self._server_sock = None
        self._thread = None

    def start(self):
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(8)
        self._server_sock.settimeout(0.5)
        self._thread = threading.Thread(
            target=self._accept_loop, name="sim-hansrobot-tcp", daemon=True
        )
        self._thread.start()
        self.node.get_logger().info(
            "Sim HansRobot TCP server listening on {}:{}".format(self.host, self.port)
        )

    def stop(self):
        self._stop.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            worker = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                name="sim-tcp-client-{}".format(addr[1]),
                daemon=True,
            )
            worker.start()

    def _handle_client(self, conn, addr):
        self.node.get_logger().info("Sim TCP client connected: {}:{}".format(*addr))
        buf = bytearray()
        conn.settimeout(1.0)
        try:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    idx = buf.find(b";")
                    if idx < 0:
                        break
                    raw = bytes(buf[: idx + 1]).decode("ascii", errors="ignore")
                    del buf[: idx + 1]
                    reply = self.node.handle_tcp_command(raw)
                    conn.sendall(reply.encode("ascii"))
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            self.node.get_logger().info("Sim TCP client disconnected: {}:{}".format(*addr))


def make_http_server(node, host="0.0.0.0", port=6082):
    """Build a ThreadingHTTPServer exposing MJPEG camera streams and sim reset/status."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Keep logs quiet for high-rate MJPEG/status requests
            return

        def _send_json(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/status", "/healthz"):
                self._send_json(200, node.status_dict())
                return

            if path in ("/top.jpg", "/wrist.jpg"):
                cam_name = "top" if path == "/top.jpg" else "wrist"
                jpeg, _seq, _stamp = node.cameras[cam_name].latest_jpeg()
                if jpeg is None:
                    self._send_json(503, {"error": f"{cam_name} camera not ready yet"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return

            if path in ("/top.mjpg", "/wrist.mjpg"):
                cam_name = "top" if path == "/top.mjpg" else "wrist"
                buf = node.cameras[cam_name]
                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                seq = 0
                try:
                    while True:
                        jpeg, new_seq, _stamp = buf.wait_next(seq, timeout=1.0)
                        if jpeg is None or new_seq == seq:
                            # Re-send latest frame on idle so OpenCV doesn't stall
                            if jpeg is None:
                                continue
                        else:
                            seq = new_seq
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: "
                            + str(len(jpeg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/sim/reset":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                joints = payload["joints_deg"]
                gripper = payload.get("gripper_mm")
                timeout = float(payload.get("timeout_sec", 3.0))
                settled = node.reset_pose(joints, gripper_mm=gripper, timeout_sec=timeout)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "joints_deg": settled,
                        "gripper_mm": node.status_dict()["gripper_target_mm"],
                    },
                )
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.daemon_threads = True
    return server


def _parse_initial_joints(raw):
    if not raw:
        return None
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if len(values) != 6:
        raise ValueError("SIM_INITIAL_JOINTS_DEG must have 6 comma-separated degrees")
    return values


def main():
    tcp_host = os.environ.get("SIM_TCP_HOST", "0.0.0.0")
    tcp_port = int(os.environ.get("SIM_TCP_PORT", "10004"))
    http_host = os.environ.get("SIM_HTTP_HOST", "0.0.0.0")
    http_port = int(os.environ.get("SIM_HTTP_PORT", "6082"))
    default_pose = "74.09,-33.68,-129.51,-0.07,-84.70,-16.76"
    initial_joints = _parse_initial_joints(
        os.environ.get("SIM_INITIAL_JOINTS_DEG", default_pose)
    )
    initial_gripper_mm = float(os.environ.get("SIM_INITIAL_GRIPPER_MM", "90.0"))

    rclpy.init()
    node = GazeboVlaBridgeNode(
        initial_joints_deg=initial_joints,
        initial_gripper_mm=initial_gripper_mm,
    )
    tcp_server = HansRobotSimTcpServer(node, host=tcp_host, port=tcp_port)
    tcp_server.start()
    http_server = make_http_server(node, host=http_host, port=http_port)
    http_thread = threading.Thread(
        target=http_server.serve_forever, name="sim-mjpeg-http", daemon=True
    )
    http_thread.start()
    node.get_logger().info(
        "Sim camera/status HTTP server listening on http://{}:{}".format(
            http_host, http_port
        )
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        http_server.shutdown()
        tcp_server.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
