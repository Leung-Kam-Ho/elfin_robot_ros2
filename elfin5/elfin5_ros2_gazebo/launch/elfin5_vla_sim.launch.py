#!/usr/bin/python3
"""Launch Elfin5 in Gazebo Classic with VLA sim controllers, gripper, and cameras."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    gui_arg = DeclareLaunchArgument(
        "gui",
        default_value="true",
        description="Start Gazebo GUI client (set false for headless mode)",
    )

    gazebo_pkg = get_package_share_directory("elfin5_ros2_gazebo")
    world_file = os.path.join(gazebo_pkg, "worlds", "elfin5_vla.world")
    controller_yaml = os.path.join(
        gazebo_pkg, "config", "elfin_vla_sim_controller.yaml"
    )
    xacro_file = os.path.join(gazebo_pkg, "urdf", "elfin5.urdf.xacro")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("gazebo_ros"),
                "launch",
                "gazebo.launch.py",
            )
        ),
        launch_arguments={
            "world": world_file,
            "gui": LaunchConfiguration("gui"),
        }.items(),
    )

    robot_description_config = Command(
        [
            FindExecutable(name="xacro"),
            " ",
            xacro_file,
            " use_fake_hardware:=false",
            " use_real_hardware:=false",
            " enable_vla_sim:=true",
            " controller_config:=",
            controller_yaml,
        ]
    )

    node_robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[
            {
                "robot_description": ParameterValue(
                    robot_description_config, value_type=str
                )
            }
        ],
    )

    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=[
            "-topic",
            "robot_description",
            "-entity",
            "elfin5",
            "-x",
            "0.0",
            "-y",
            "0.0",
            "-z",
            "0.0",
        ],
        output="screen",
    )

    load_joint_state_controller = ExecuteProcess(
        cmd=["ros2", "control", "load_start_controller", "joint_state_controller"],
        output="screen",
    )
    load_arm_position_controller = ExecuteProcess(
        cmd=[
            "ros2",
            "control",
            "load_start_controller",
            "elfin_arm_position_controller",
        ],
        output="screen",
    )
    load_gripper_position_controller = ExecuteProcess(
        cmd=[
            "ros2",
            "control",
            "load_start_controller",
            "elfin_gripper_position_controller",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            gui_arg,
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=spawn_entity,
                    on_exit=[load_joint_state_controller],
                )
            ),
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=load_joint_state_controller,
                    on_exit=[load_arm_position_controller],
                )
            ),
            RegisterEventHandler(
                event_handler=OnProcessExit(
                    target_action=load_arm_position_controller,
                    on_exit=[load_gripper_position_controller],
                )
            ),
            gazebo,
            node_robot_state_publisher,
            spawn_entity,
        ]
    )
