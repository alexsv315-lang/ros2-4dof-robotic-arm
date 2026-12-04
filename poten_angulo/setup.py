import os
from glob import glob
from setuptools import setup, find_packages

package_name = 'poten_angulo'

setup(
    name=package_name,
    version='0.0.0',

    # mejor práctica (evita errores de importación)
    packages=find_packages(exclude=['test']),

    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),

        # urdf files
        (os.path.join('share', package_name, 'urdf'),
            glob('urdf/*')),

        # rviz files
        (os.path.join('share', package_name, 'rviz'),
            glob('rviz/*')),
    ],

    install_requires=['setuptools'],
    zip_safe=True,

    maintainer='alex',
    maintainer_email='alex@todo.todo',
    description='Brazo robotico usando URDF en ROS2',
    license='Apache-2.0',

    tests_require=['pytest'],

    entry_points={
        'console_scripts': [
            'nodo_1 = poten_angulo.nodo1:main',
            'potentiometer_node = poten_angulo.potentiometer_node:main',
            'potentiometer_avg_node = poten_angulo.potentiometer_avg_node:main',
            'servo_controller = poten_angulo.servo_controller:main',
            'servo_controller_garra = poten_angulo.servo_controller_garra:main',
            'trayectoria_puntos = poten_angulo.trayectoria_puntos_quintica:main',
            'trayectoria_dos_puntos_ik = poten_angulo.trayectoria_dos_puntos_ik:main',
            'trayectoria_cuatro_puntos_ik = poten_angulo.trayectoria_cuatro_puntos_ik:main',
            'trayectoria_nueve_puntos_sim = poten_angulo.trayectoria_nueve_puntos_sim:main',
            'trayectoria_ocho_puntos_sim = poten_angulo.trayectoria_ocho_puntos_sim:main',
            'trayectoria_ocho_puntos_esp32 = poten_angulo.trayectoria_ocho_puntos_esp32:main',

        ],
    },
)
