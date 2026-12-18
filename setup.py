import os
from glob import glob
from setuptools import setup

package_name = 'follower_bot'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'models'), glob('models/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='dami',
    maintainer_email='dami@example.com',
    description='Neural object follower',
    license='MIT',
    entry_points={'console_scripts': [
        'hsv_follower = follower_bot.hsv_follower:main',
        'nn_follower = follower_bot.nn_follower:main',
    ]},
)
