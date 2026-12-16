import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    world = os.path.join(get_package_share_directory('follower_bot'),
                         'worlds', 'follow_world.sdf')
    gui = LaunchConfiguration('gui')

    sim_gui = ExecuteProcess(
        cmd=['ign', 'gazebo', '--render-engine', 'ogre', '-r', world],
        output='screen', condition=IfCondition(gui))
    sim_headless = ExecuteProcess(
        cmd=['ign', 'gazebo', '--render-engine', 'ogre', '-r', '-s', world],
        output='screen', condition=UnlessCondition(gui))

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/follow_world/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
        output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        sim_gui, sim_headless, bridge,
    ])
