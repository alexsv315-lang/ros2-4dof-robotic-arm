from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_path = get_package_share_directory('poten_angulo')
    urdf_path = os.path.join(pkg_path, 'urdf', 'brazo.urdf')
    rviz_path = os.path.join(pkg_path, 'rviz', 'robot.rviz')

    with open(urdf_path, 'r') as f:
        robot_description = f.read()

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),

        # Este nodo publica /joint_states para RViz y /servo_angles con 5 valores:
        # [servo1, servo2, servo3, servo4, garra].
        Node(
            package='poten_angulo',
            executable='trayectoria_nueve_puntos_sim',
            name='trayectoria_nueve_puntos_sim',
            output='screen',
            parameters=[{
                'segment_time': 5.0,
                'rate_hz': 20.0,
                'log_intermediate_points': True,
                'log_every_n_samples': 10,
                'hold_start': 1.0,
                'hold_waypoint': 0.5,
                'hold_end': 1.5,
                'gripper_wait': 1.0,
                'loop_path': False,
                'phi_efector_deg': -10.0,
                'garra_abierta_deg': 80.0,
                'garra_cerrada_deg': 20.0,
                'garra_inicia_abierta': True,
            }],
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_path],
            output='screen',
        ),
    ])
