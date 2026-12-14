from pathlib import Path
import json
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('t701_moveit_config'))
    config = share / 'config'
    registry = yaml.safe_load((config / 'planners.yaml').read_text())
    enabled = [name for name, settings in registry['pipelines'].items() if settings.get('enabled')]
    parameters = {
        'robot_description': (config / 't701.urdf').read_text(),
        'robot_description_semantic': (config / 't701.srdf').read_text(),
        'robot_description_kinematics': {
            side + '_arm': {'kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
                           'kinematics_solver_timeout': .1} for side in ('left', 'right')},
        'planning_pipelines': enabled, 'default_planning_pipeline': registry['default_pipeline'],
        'allow_trajectory_execution': False,
        'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
        'moveit_simple_controller_manager': {
            'controller_names': ['t701_dual_controller'],
            't701_dual_controller': {'type': 'FollowJointTrajectory', 'default': True,
                'action_ns': 'follow_joint_trajectory',
                'joints': json.loads((config / 'joint_names.json').read_text())}},
        'publish_robot_description_semantic': True,
        'planning_scene_monitor_options': {'publish_planning_scene': True,
                                          'publish_geometry_updates': True,
                                          'publish_state_updates': True,
                                          'publish_transforms_updates': True},
    }
    for pipeline in enabled:
        parameters[pipeline] = yaml.safe_load((config / f'{pipeline}_planning.yaml').read_text())
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': parameters['robot_description']}]),
        Node(package='moveit_ros_move_group', executable='move_group', output='screen', parameters=[parameters]),
    ])
