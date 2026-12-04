# 4-DOF Robotic Arm: Kinematics, C² Spline Trajectory Planning & ROS 2 Control

A ROS 2 (`ament_python`) package for modeling, simulating, and controlling a 4-DOF robotic arm with a gripper end-effector. This project integrates analytical Denavit-Hartenberg (DH) forward kinematics, numerical Damped Least Squares (DLS) inverse kinematics, C² global cubic spline trajectory planning in RViz2, and Hardware-in-the-Loop (HIL) interfacing with an ESP32 microcontroller.

| RViz2 Kinematic Simulation | Physical 4-DOF Prototype |
| :---: | :---: |
| ![RViz2 Simulation](docs/rviz_simulation.png) | ![Physical Prototype](docs/physical_prototype.jpeg) |
| *Custom URDF & C² trajectory planning in RViz2* | *Hardware implementation with ESP32 & servo actuators* |

---


## 🎯 Project Overview & Motivation
The objective of this prototype is to bridge theoretical robot kinematics with practical embedded control. Rather than relying solely on pre-built motion planners, the kinematic solvers, workspace limits, and trajectory interpolations were implemented from scratch in Python to validate mathematical models in simulation before deploying commands to physical servo actuators.

### Key Features
* **URDF Modeling & Visualization:** Custom 4-DOF robot description (`brazo.urdf`) configured for real-time visualization and joint state publishing in RViz2.
* **Custom Kinematics & Workspace Constraints:**
  * **Forward Kinematics (`cinematica_directa.py`):** Based on physical link dimensions (D₁ = 11.8 cm, D₂ = 20.0 cm, D₃ = 14.3 cm, D₄ = 11.0 cm) and mechanical joint offsets (φ₁ = 77°, φ₂ = 62°).
  * **Inverse Kinematics (`cinematica_inversa.py`):** Numerical solver using adaptive Damped Least Squares (DLS) with Jacobian step-limiting.
  * **Safety Limits (`restricciones.py`):** Joint angle clamping ($[-90^\circ, +90^\circ]$ in DH space) and geometric workspace boundary validation.
* **Smooth Trajectory Planning:** Multi-waypoint trajectory generators (`2`, `4`, `8`, and `9` waypoints) utilizing **Global C² Cubic Spline** interpolation in joint space to ensure continuous position, velocity, and acceleration profiles.
* **Hardware-in-the-Loop (HIL) Safety Handshake:** Verifies initial potentiometer feedback from all 4 joints via ESP32 topics prior to motion execution to prevent sudden actuator jumps.

---

## 🏗️ System Architecture

```text
+-------------------------------------------------------------------+

|                        ROS 2 Workspace (PC)                       |
|                                                                   |
|  [DLS IK & C² Spline] ---> [Joint Constraints] ---> [URDF / RViz2]|
|            |                                                      |
|            v                                                      |
|  [ESP32 Hardware Interface / Servo & Gripper Controller]          |
+-------------------------------------------------------------------+
                                 |
                    [Serial / Micro-ROS Topics]
                                 v
+-------------------------------------------------------------------+

|                   Embedded Layer (ESP32)                          |
|   [4x PWM Servos + Gripper] <--- [4x Analog Potentiometers]       |
+-------------------------------------------------------------------+
```

### Repository Structure
```text
├── poten_angulo/                   # Main ROS 2 package (ament_python)
│   ├── launch/                     # Launch files for simulation and HIL modes
│   ├── poten_angulo/               # Python nodes (FK, IK, splines, hardware interface)
│   ├── rviz/                       # Saved RViz2 visual configuration
│   ├── urdf/                       # Robotic arm URDF model
│   ├── package.xml                 # Package dependencies
│   └── setup.py                    # Entry points and build configuration
├── docs/                           # Media captures and demo animations
├── .gitignore
└── README.md

```
> [!NOTE]
> **Repository Scope:** This repository currently contains only the **PC-side ROS 2 workspace** (kinematics, URDF simulation, and trajectory planning nodes). The embedded ESP32 firmware (Arduino / micro-ROS agent scripts) required for full physical deployment is kept separately and will be uploaded in a future update.

---


## 🛠️ Hardware & Software Stack
* **Framework:** ROS 2 (Humble)
* **Language:** Python 3 (`rclpy`, `numpy`, `matplotlib`)
* **Visualization:** RViz2 (`robot_state_publisher`, `joint_state_publisher`)
* **Microcontroller:** ESP32
* **Actuators & Sensors:** 4-DOF Servo Actuators + End-Effector Gripper, 4x Analog Potentiometers

---

## 🚀 Installation & Usage

### 1. Clone and Build
```bash
# Navigate to your ROS 2 workspace src folder
cd ~/ros2_ws/src
git clone https://github.com/alexsv315-lang/ros2-4dof-robotic-arm.git

# Build the package
cd ~/ros2_ws
colcon build --packages-select poten_angulo
source install/setup.bash
```

### 2. Execution Modes

#### Mode 1: Pure Simulation (No Hardware Required)
Executes the IK solver and runs a 9-waypoint trajectory directly in RViz2:
```bash
ros2 launch poten_angulo trayectoria_nueve_puntos_sim.launch.py
```

#### Mode 2: Hardware-in-the-Loop (HIL) & ESP32 Execution
Executes an 8-waypoint pick-and-place sequence with gripper actuation while maintaining a constant end-effector pitch ($\phi = -10^\circ$). 
*(Note: Requires active ESP32 potentiometer feedback topics within 15 seconds of startup).*
```bash
ros2 launch poten_angulo trayectoria_ocho_puntos_sim.launch.py
```

#### Mode 3: Manual Potentiometer Teleoperation
```bash
ros2 launch poten_angulo display.launch.py
```

---

## 📊 Validation, Limitations & Future Work

### Kinematic & Trajectory Validation Results
During simulated trajectory validation across 8 spatial waypoints (including coordinated gripper open/close events), the DLS IK solver achieved:
* **Positioning Error (IK vs. FK):** `0.232 cm – 0.313 cm` across a `30–35 cm` radial workspace.
* **End-Effector Orientation Error:** `< 0.03°` deviation from the target pitch angle ($\phi = -10^\circ$).
* **Control Loop Rate:** `10 Hz – 20 Hz` trajectory sampling with smooth C² joint transitions.

### Known Limitations
* **Open-Loop Physical Actuation:** Hobby servo motors lack integrated high-resolution encoders, introducing mechanical backlash and load-dependent deflection during physical hardware runs.
* **Experimental Benchmarking:** Physical validation focused on functional pipeline integration (kinematics-to-ESP32 actuation); formal repeatability metrics under varying payloads have not yet been characterized.

### Future Work
* Integrate magnetic rotary encoders on each joint for closed-loop PID/computed-torque control.
* Migrate motion planning to MoveIt 2 for collision-aware 3D workspace path planning.
* Conduct formal ISO 9283 repeatability and path-accuracy experiments on the physical prototype.
* **Embedded Firmware Release:** Upload and document the ESP32 firmware (Arduino / micro-ROS nodes) to provide a complete end-to-end deployment package.

---

## 🙏 Acknowledgments & Design Attribution
* **Mechanical CAD / 3D Printed Chassis:** The physical 3D-printed structure and mechanical assembly design were adapted from the open-source *"3D Printed Robot Arm Assembly"* project:
  * **Assembly Video Tutorial:** [3D Printed Robot Arm Assembly (YouTube)](https://www.youtube.com/watch?v=CHV36hu9z3E)
  * **3D Printable STL Files:** [Robotic Arm with Servo & Arduino (MakerWorld)](https://makerworld.com/en/models/1134925-robotic-arm-with-servo-arduino#profileId-1135927)
* **Author's Engineering Contributions:** While the mechanical chassis uses the referenced open-source 3D design, all software, mathematical modeling, and embedded integration in this repository were developed independently—including the custom URDF description, Denavit-Hartenberg forward kinematics, Damped Least Squares (DLS) inverse kinematics solver, C² global cubic spline trajectory planning in ROS 2, and ESP32 Hardware-in-the-Loop (HIL) control architecture.
