"""MoveIt FollowJointTrajectory action adapter for the Elfin TCP protocol.

This is not a hard-real-time servo interface. It maps trajectory waypoints to
the protocol's MoveBJ command and must only be enabled after validating the
robot configuration and TCP mode on the physical system.
"""

import json
import math
import threading
import time
import uuid

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from elfin_robot_msgs.srv import SetFloat64, SetRobotiq

from elfin_tcp_driver.protocol import (
    HansRobotTcpClient,
    ProtocolError,
    clamp,
    format_robotiq_command,
    format_robot_speed_override,
    parse_robotiq_moving,
)


JOINT_NAMES = [
    "elfin_joint1",
    "elfin_joint2",
    "elfin_joint3",
    "elfin_joint4",
    "elfin_joint5",
    "elfin_joint6",
]

# These are the software limits in the Elfin5 xacro, represented in degrees.
JOINT_LIMITS_DEG = [
    (-180.0, 180.0),
    (-134.6, 134.6),
    (-149.5, 149.5),
    (-180.0, 180.0),
    (-146.7, 146.7),
    (-180.0, 180.0),
]


class ElfinTcpAdapter(Node):
    def __init__(self):
        super().__init__("elfin_tcp_adapter")
        self.declare_parameter("robot_ip", "192.168.1.63")
        self.declare_parameter("robot_port", 10003)
        self.declare_parameter("robot_id", 0)
        self.declare_parameter("allow_motion", False)
        self.declare_parameter("allow_gripper", False)
        self.declare_parameter("gripper_speed", 250)
        self.declare_parameter("gripper_default_force", 10)
        self.declare_parameter("gripper_motion_timeout_sec", 15.0)
        self.declare_parameter("connect_timeout_sec", 3.0)
        self.declare_parameter("response_timeout_sec", 2.0)
        self.declare_parameter("state_publish_rate_hz", 20.0)
        self.declare_parameter("motion_timeout_sec", 120.0)
        self.declare_parameter("max_waypoint_lateness_sec", 0.5)
        self.declare_parameter("move_state_poll_period_sec", 0.1)

        self.robot_id = int(self.get_parameter("robot_id").value)
        self.allow_motion = bool(self.get_parameter("allow_motion").value)
        self.allow_gripper = bool(self.get_parameter("allow_gripper").value)
        self.gripper_speed = float(self.get_parameter("gripper_speed").value)
        self.gripper_default_force = float(
            self.get_parameter("gripper_default_force").value
        )
        self.gripper_motion_timeout_sec = float(
            self.get_parameter("gripper_motion_timeout_sec").value
        )
        if (
            not math.isfinite(self.gripper_motion_timeout_sec)
            or self.gripper_motion_timeout_sec <= 0
        ):
            raise ValueError("gripper_motion_timeout_sec must be positive and finite")
        self.motion_timeout_sec = float(
            self.get_parameter("motion_timeout_sec").value
        )
        self.max_waypoint_lateness_sec = float(
            self.get_parameter("max_waypoint_lateness_sec").value
        )
        self.move_state_poll_period_sec = float(
            self.get_parameter("move_state_poll_period_sec").value
        )
        self.client = HansRobotTcpClient(
            self.get_parameter("robot_ip").value,
            self.get_parameter("robot_port").value,
            connect_timeout=self.get_parameter("connect_timeout_sec").value,
            response_timeout=self.get_parameter("response_timeout_sec").value,
        )

        self._action_group = ReentrantCallbackGroup()
        self._active_goal_lock = threading.Lock()
        self._active_goal = False
        self._active_gripper_command = False
        self._active_speed_command = False
        self._last_state_error = None
        self.joint_state_pub = self.create_publisher(JointState, "/joint_states", 10)
        # Telemetry only: never used to make motion decisions.
        self._motion_event_pub = self.create_publisher(String, "/elfin/trajectory_events", 1000)
        self._motion_event_instance = uuid.uuid4().hex
        self._motion_event_seq = 0
        self._motion_event_lock = threading.Lock()
        self._action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "elfin_arm_controller/follow_joint_trajectory",
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._action_group,
        )
        self._gripper_move_service = self.create_service(
            SetRobotiq,
            "elfin_gripper/move",
            self.move_gripper_callback,
            callback_group=self._action_group,
        )
        self._arm_speed_service = self.create_service(
            SetFloat64,
            "elfin_arm/set_speed",
            self.set_arm_speed_callback,
            callback_group=self._action_group,
        )
        self._gripper_reset_service = self.create_service(
            Trigger,
            "elfin_gripper/reset",
            self.reset_gripper_callback,
            callback_group=self._action_group,
        )

        state_rate = max(
            0.2, float(self.get_parameter("state_publish_rate_hz").value)
        )
        self._state_timer = self.create_timer(1.0 / state_rate, self.publish_state)

        if self.allow_motion:
            self.get_logger().warning(
                "TCP motion is ENABLED. No servo/power-on command is sent by this node."
            )
        else:
            self.get_logger().warning(
                "Read-only mode: FollowJointTrajectory goals are rejected. "
                "Set allow_motion:=true only after validating the setup."
            )
        if self.allow_gripper:
            self.get_logger().warning(
                "TCP Robotiq gripper control is ENABLED. Verify the gripper is "
                "connected before sending commands."
            )
        else:
            self.get_logger().info(
                "Robotiq gripper control is disabled; set allow_gripper:=true "
                "after completing the safety checks."
            )
        self.get_logger().info(
            "Elfin TCP adapter targeting "
            f"{self.get_parameter('robot_ip').value}:"
            f"{self.get_parameter('robot_port').value}"
        )

    def destroy_node(self):
        self.client.close()
        return super().destroy_node()

    def goal_callback(self, goal_request):
        if not self.allow_motion:
            self.get_logger().error("Rejecting motion goal: allow_motion is false")
            return GoalResponse.REJECT
        try:
            self._validate_trajectory(goal_request.trajectory)
        except ValueError as exc:
            self.get_logger().error(f"Rejecting invalid trajectory: {exc}")
            return GoalResponse.REJECT
        with self._active_goal_lock:
            if (
                self._active_goal
                or self._active_gripper_command
                or self._active_speed_command
            ):
                self.get_logger().warning(
                    "Rejecting goal: another arm or gripper command is active"
                )
                return GoalResponse.REJECT
            self._active_goal = True
        return GoalResponse.ACCEPT

    def set_arm_speed_callback(self, request, response):
        if not self.allow_motion:
            response.success = False
            response.message = "Arm speed control is disabled (allow_motion is false)"
            return response
        if not math.isfinite(request.data) or not 1 <= request.data <= 100:
            response.success = False
            response.message = "Robot speed must be between 1 and 100 percent"
            return response

        with self._active_goal_lock:
            if (
                self._active_goal
                or self._active_gripper_command
                or self._active_speed_command
            ):
                response.success = False
                response.message = "Robot is executing another arm or gripper command"
                return response
            self._active_speed_command = True

        try:
            self.client.request(
                format_robot_speed_override(self.robot_id, request.data)
            )
            response.success = True
            response.message = f"Robot speed override set to {request.data:g}%"
        except (ProtocolError, OSError, ValueError) as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(f"Could not set robot speed override: {exc}")
        finally:
            with self._active_goal_lock:
                self._active_speed_command = False
        return response

    def move_gripper_callback(self, request, response):
        if not self.allow_gripper:
            response.success = False
            response.message = "Gripper control is disabled (allow_gripper is false)"
            return response
        if not all(
            math.isfinite(value)
            for value in (request.position, request.speed, request.force)
        ):
            response.success = False
            response.message = "Gripper position, speed, and force must be finite"
            return response

        with self._active_goal_lock:
            if (
                self._active_goal
                or self._active_gripper_command
                or self._active_speed_command
            ):
                response.success = False
                response.message = "Robot is executing another arm or gripper command"
                return response
            self._active_gripper_command = True
        motion_started = False
        try:
            target_position = clamp(request.position, 0, 140)
            requested_speed = request.speed if request.speed > 0 else self.gripper_speed
            requested_force = (
                request.force if request.force > 0 else self.gripper_default_force
            )
            speed = clamp(requested_speed, 30, 250)
            force = clamp(requested_force, 10, 125)
            self.client.request(format_robotiq_command(target_position, speed, force))
            motion_started = True

            deadline = time.monotonic() + self.gripper_motion_timeout_sec
            while time.monotonic() < deadline:
                moving = parse_robotiq_moving(self.client.request("RobotiqStatus,;"))
                if not moving:
                    response.success = True
                    response.message = (
                        "Robotiq stopped; commanded target was "
                        f"{target_position:g} mm (position feedback is disabled)"
                    )
                    return response
                time.sleep(self.move_state_poll_period_sec)

            raise ProtocolError("Timed out waiting for Robotiq motion to complete")
        except (ProtocolError, OSError, ValueError) as exc:
            response.success = False
            self.get_logger().error(
                f"Robotiq command failed: {exc}"
                + (
                    " Gripper may still be moving; the protocol has no stop command."
                    if motion_started
                    else ""
                )
            )
            response.message = str(exc)
            return response
        finally:
            with self._active_goal_lock:
                self._active_gripper_command = False

    def reset_gripper_callback(self, _request, response):
        if not self.allow_gripper:
            response.success = False
            response.message = "Gripper control is disabled (allow_gripper is false)"
            return response
        with self._active_goal_lock:
            if (
                self._active_goal
                or self._active_gripper_command
                or self._active_speed_command
            ):
                response.success = False
                response.message = "Robot is executing another arm or gripper command"
                return response
            self._active_gripper_command = True
        try:
            self.client.request("RobotIQReset,;")
            response.success = True
            response.message = "Robotiq reset command sent"
        except (ProtocolError, OSError, ValueError) as exc:
            response.success = False
            response.message = str(exc)
        finally:
            with self._active_goal_lock:
                self._active_gripper_command = False
        return response

    def cancel_callback(self, _goal_handle):
        return CancelResponse.ACCEPT

    def _validate_trajectory(self, trajectory):
        if not trajectory.points:
            raise ValueError("trajectory contains no points")
        if len(trajectory.joint_names) != len(JOINT_NAMES):
            raise ValueError("trajectory must contain exactly the six Elfin5 joints")
        if set(trajectory.joint_names) != set(JOINT_NAMES):
            raise ValueError("trajectory joint names do not match the Elfin5 joints")

        joint_index = {name: index for index, name in enumerate(trajectory.joint_names)}
        previous_time = -1.0
        for point_number, point in enumerate(trajectory.points):
            if len(point.positions) != len(JOINT_NAMES):
                raise ValueError(f"point {point_number} must have six positions")
            point_time = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
            if not math.isfinite(point_time) or point_time < previous_time:
                raise ValueError("trajectory point times must be finite and ordered")
            previous_time = point_time
            for joint_number, joint_name in enumerate(JOINT_NAMES):
                position = point.positions[joint_index[joint_name]]
                if not math.isfinite(position):
                    raise ValueError(f"point {point_number} contains a non-finite position")
                position_deg = math.degrees(position)
                lower, upper = JOINT_LIMITS_DEG[joint_number]
                if position_deg < lower or position_deg > upper:
                    raise ValueError(
                        f"point {point_number} exceeds the {joint_name} software limits"
                    )

    def _joint_positions_deg(self, trajectory, point):
        joint_index = {name: index for index, name in enumerate(trajectory.joint_names)}
        return [
            math.degrees(point.positions[joint_index[name]]) for name in JOINT_NAMES
        ]

    def _check_robot_ready(self):
        dcs = self.client.request("ReadDCSStatus,;")
        if len(dcs) != 1 or int(dcs[0]) != 10:
            raise ProtocolError(f"DCS is not normal (ReadDCSStatus={dcs})")

        state = self.client.request(f"ReadRobotState,{self.robot_id},;")
        if len(state) < 8:
            raise ProtocolError(f"Malformed ReadRobotState response: {state}")
        moving_state = int(state[0])
        power_state = int(state[1])
        error_state = int(state[2])
        if moving_state != 0:
            raise ProtocolError("Robot is already moving; refusing a new trajectory")
        if power_state != 1:
            raise ProtocolError(
                "Robot servos are not enabled; enable them using the teach pendant "
                "after completing the safety checks"
            )
        if error_state != 0:
            raise ProtocolError(f"Robot reports an error (ReadRobotState={state})")

    def _publish_motion_event(self, kind, goal_id, **data):
        """Publish best-effort telemetry without changing robot control behavior."""
        try:
            with self._motion_event_lock:
                self._motion_event_seq += 1
                event = {
                    "version": 1,
                    "source_instance": self._motion_event_instance,
                    "sequence": self._motion_event_seq,
                    "time_unix_ns": time.time_ns(),
                    "kind": kind,
                    "goal_id": goal_id,
                    **data,
                }
                message = String()
                message.data = json.dumps(event, allow_nan=False, separators=(",", ":"))
                self._motion_event_pub.publish(message)
        except Exception as exc:
            self.get_logger().error(f"Trajectory telemetry could not be published: {exc}")

    def execute_callback(self, goal_handle):
        result = FollowJointTrajectory.Result()
        result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
        trajectory = goal_handle.request.trajectory
        motion_started = False
        outcome = "aborted"
        goal_id = bytes(goal_handle.goal_id.uuid).hex()
        self._publish_motion_event(
            "goal_started", goal_id, joint_names=list(trajectory.joint_names),
            points=[{"positions_rad": list(point.positions),
                     "time_from_start_sec": point.time_from_start.sec + point.time_from_start.nanosec * 1e-9}
                    for point in trajectory.points],
        )
        try:
            self._check_robot_ready()
            actual_deg = self.client.request(
                f"ReadAcsActualPos,{self.robot_id},;"
            )
            if len(actual_deg) != len(JOINT_NAMES):
                raise ProtocolError(
                    f"Expected six joint positions, received {actual_deg}"
                )
            actual_deg = [float(value) for value in actual_deg]
            start_time = time.monotonic()
            command_number = 0

            for point_index, point in enumerate(trajectory.points):
                target_time = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
                while True:
                    if goal_handle.is_cancel_requested:
                        if motion_started:
                            self._best_effort_stop()
                        goal_handle.canceled()
                        outcome = "canceled"
                        result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                        result.error_string = "Trajectory cancelled"
                        return result
                    remaining = start_time + target_time - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(remaining, 0.02))
                lateness = time.monotonic() - (start_time + target_time)
                if lateness > self.max_waypoint_lateness_sec:
                    raise ProtocolError(
                        "TCP adapter fell behind the trajectory by "
                        f"{lateness:.3f}s; aborting rather than sending stale waypoints"
                    )

                joints_deg = self._joint_positions_deg(trajectory, point)
                if command_number == 0 and max(
                    abs(target - current)
                    for target, current in zip(joints_deg, actual_deg)
                ) < 0.1:
                    # MoveIt commonly includes the measured start state as its
                    # first point. Skip that no-op so the first real target can
                    # start a MoveJ; following points retarget it with MoveBJ.
                    continue

                command_name = "MoveJ" if command_number == 0 else "MoveBJ"
                command = "{},{},{},{},{},{},{},{},;".format(
                    command_name,
                    self.robot_id,
                    *[f"{position:.6f}" for position in joints_deg]
                )
                sent_at_ns = time.time_ns()
                try:
                    self.client.request(command)
                except (ProtocolError, OSError, ValueError):
                    self._publish_motion_event(
                        "waypoint_unconfirmed", goal_id, point_index=point_index,
                        command=command_name, sent_at_unix_ns=sent_at_ns,
                        positions_rad=[math.radians(float(f"{value:.6f}")) for value in joints_deg],
                        joint_names=JOINT_NAMES,
                    )
                    raise
                self._publish_motion_event(
                    "waypoint_acknowledged", goal_id, point_index=point_index,
                    command=command_name, sent_at_unix_ns=sent_at_ns,
                    positions_rad=[math.radians(float(f"{value:.6f}")) for value in joints_deg],
                    joint_names=JOINT_NAMES,
                )
                motion_started = True
                command_number += 1

            if not motion_started:
                self.publish_state()
                goal_handle.succeed()
                outcome = "succeeded"
                result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                result.error_string = "Trajectory already at the requested position"
                return result

            deadline = time.monotonic() + self.motion_timeout_sec
            while time.monotonic() < deadline:
                if goal_handle.is_cancel_requested:
                    if motion_started:
                        self._best_effort_stop()
                    goal_handle.canceled()
                    outcome = "canceled"
                    result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                    result.error_string = "Trajectory cancelled"
                    return result
                move_state = self.client.request(
                    f"ReadMoveState,{self.robot_id},;"
                )
                if not move_state:
                    raise ProtocolError("ReadMoveState returned no state")
                state_value = int(move_state[0])
                if state_value == 0:
                    self.publish_state()
                    goal_handle.succeed()
                    outcome = "succeeded"
                    result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                    result.error_string = ""
                    return result
                if state_value not in (1009, 1013):
                    raise ProtocolError(f"Robot entered motion state {state_value}")
                time.sleep(self.move_state_poll_period_sec)

            raise ProtocolError("Timed out waiting for robot motion to complete")
        except (ProtocolError, OSError, ValueError) as exc:
            if motion_started:
                self._best_effort_stop()
            self.get_logger().error(f"Trajectory failed: {exc}")
            goal_handle.abort()
            result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
            result.error_string = str(exc)
            return result
        finally:
            self._publish_motion_event(
                "goal_finished", goal_id, outcome=outcome,
                error_code=int(result.error_code), error_string=result.error_string,
                motion_started=motion_started,
            )
            with self._active_goal_lock:
                self._active_goal = False

    def _best_effort_stop(self):
        try:
            self.client.request(f"GrpStop,{self.robot_id},;")
        except ProtocolError as exc:
            self.get_logger().error(f"Could not send TCP stop command: {exc}")

    def publish_state(self):
        try:
            positions_deg = self.client.request(
                f"ReadAcsActualPos,{self.robot_id},;"
            )
            if len(positions_deg) != len(JOINT_NAMES):
                raise ProtocolError(
                    f"Expected six joint positions, received {positions_deg}"
                )
            message = JointState()
            message.header.stamp = self.get_clock().now().to_msg()
            message.name = list(JOINT_NAMES)
            message.position = [math.radians(float(value)) for value in positions_deg]
            self.joint_state_pub.publish(message)
            self._last_state_error = None
        except (ProtocolError, OSError, ValueError) as exc:
            error = str(exc)
            if error != self._last_state_error:
                self.get_logger().warning(f"TCP state read failed: {error}")
                self._last_state_error = error


def main(args=None):
    rclpy.init(args=args)
    node = ElfinTcpAdapter()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
