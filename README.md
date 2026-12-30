# DOPAMINE RoboRacer

**ROS 2 Jazzy–based 1/10-scale autonomous racing system**

True to our name, DOPAMINE pursues **dopamine-fueled racing**. We strive for more than speed alone: by balancing bold driving with precise control, we aim to bring out the excitement and dynamism of racing on ever-changing tracks.

To achieve this, we are developing an autonomous driving system that estimates the vehicle's position, perceives its surroundings, and continuously plans feasible driving trajectories. This repository integrates perception, localization, path planning, state management, and vehicle control into a unified racing workspace centered on **rolling replanning for obstacle avoidance**.

Rather than simply following a predefined raceline, our goal is to continuously reassess the remaining path and choose a safe trajectory when static obstacles appear or track conditions change. The same racing architecture is designed for both the F1TENTH simulator and a physical vehicle.

## Competition & Team

🏆 **RoboRacer G-NEX Championship — Champion (1st Place)**

- **Team:** DOPAMINE
- **Members:** Sangkyu Shin, Dabin Hwang, Dongjae Jo, Haeun Kim, Suyeong Jeong

## Race Demo

https://github.com/user-attachments/assets/d4cfdb43-6e57-46bd-81b5-4ae4170bf8ac

## Key Features

| Feature | Description |
| --- | --- |
| **Rolling Replan** | Continuously evaluates the active avoidance trajectory for potential collisions and replans the unexecuted segment when needed. |
| **Static Obstacle Avoidance** | Generates candidate trajectories on both sides of an obstacle in the Frenet coordinate system and evaluates obstacle clearance, track boundaries, and path curvature. |
| **Dynamic Obstacle Handling** | Supports opponent tracking, trajectory prediction, following, and lane changes, with optional prediction-based dynamic rolling replanning. |
| **Adaptive Driving Control** | Pure Pursuit–based path tracking, speed- and curvature-aware control, and LiDAR-based gap-following avoidance. |
| **State Management** | Switches between raceline tracking, obstacle avoidance, gap following, start, and recovery modes according to driving conditions. |
| **Simulation & Real Vehicle** | Supports F1TENTH Gym, RViz visualization, obstacle placement, driving metrics logging, and real-vehicle LiDAR and VESC interfaces. |

## System Architecture

```mermaid
flowchart TD
    L["LiDAR / Vehicle State"] --> P["Perception & Tracking"]
    L --> X["Localization"]
    M["Track Map & Global Raceline"] --> X
    M --> R["Rolling Replan / Local Planner"]
    P --> R
    X --> R
    P --> S["State Machine"]
    X --> S
    R --> S
    S --> C["Pure Pursuit / Racing GAP Controller"]
    L --> C
    C --> A["Steering & Speed Command"]
    A --> V["F1TENTH Simulator / VESC"]
```

### Rolling Replan

1. **Environment Perception** — Determine the planning horizon based on the vehicle's current position, raceline, and obstacles ahead.
2. **Avoidance Candidate Generation** — Generate multiple candidate trajectories in the Frenet coordinate system, accounting for obstacle positions and track boundaries.
3. **Trajectory Selection** — Check for collisions and evaluate obstacle clearance, boundary margins, curvature, and path-switching costs.
4. **Continuous Replanning** — Retain the existing trajectory while it remains valid and repair the remaining segment when a new obstacle or potential conflict arises.
5. **Fallback and Rejoining** — If no valid path is found, slow down, continue searching for a trajectory, or use gap-following avoidance depending on the driving state. Rejoin the raceline once the required conditions are met.

Related implementations: [Rolling Static Avoidance Planner](src/dopamine-racing-stack/planner/spliner/spliner/rolling_static_avoidance_node.py) · [Controller](src/dopamine-racing-stack/controller) · [State Machine](src/dopamine-racing-stack/state_machine)

## Repository Structure

```text
dopamine-roboracer-ws/
└── src/dopamine-racing-stack/
    ├── controller/          # Path tracking and GAP control
    ├── perception/          # Obstacle detection and tracking
    ├── planner/             # Global waypoints, local planning, rolling replan
    ├── prediction/          # Opponent trajectory prediction
    ├── state_machine/       # Driving state and control mode management
    ├── state_estimation/    # PF, Cartographer, KISS, and other localization methods
    ├── sensor/              # LiDAR, VESC, and other hardware interfaces
    ├── race_utils/          # F1TENTH Gym, Raycaster, and shared utilities
    ├── stack_master/        # Launch files, configuration, and track maps
    └── dopamine.sh          # Development environment and workspace activation
```

## Getting Started

### 1. Installation

The workspace is designed for Linux with a Miniforge/conda-based [RoboStack](https://robostack.github.io/) ROS 2 Jazzy environment.

```bash
cd ~
git clone https://github.com/sangkyu-shin/dopamine-roboracer-ws.git
cd dopamine-roboracer-ws/src/dopamine-racing-stack

# Install and build the simulation environment
bash setup_conda_onLaptop.sh

# For the real-vehicle environment, run this instead
# bash setup_conda_onCar.sh

source dopamine.sh
```

The installation script configures the `dopamine_rolling` conda environment and a shell alias of the same name. We recommend installing in a new terminal without sourcing another ROS workspace.

### 2. Simulation

```bash
source ~/dopamine-roboracer-ws/src/dopamine-racing-stack/dopamine.sh

ros2 launch stack_master race.launch.xml \
  sim:=true map:=cat5 rviz:=true keyboard_teleop:=false
```

The default track is `cat5`, with the simulated vehicle initialized at raceline waypoint 20. When selecting another track, use **2D Pose Estimate** in RViz to set the initial pose.

| Launch argument | Description |
| --- | --- |
| `map:=cat5` | Select the racing track. |
| `rviz:=false` | Run in headless mode. |
| `dynamic_static_avoidance_enabled:=true` | Enable prediction-based dynamic rolling replanning. |
| `metrics:=true` | Record driving metrics to CSV. |
| `metrics_out:=/tmp/rolling_metrics.csv` | Specify the metrics output path. |
| `static_obstacles:='x1,y1;x2,y2'` | Specify static obstacle positions in the simulator. |

### 3. Real Vehicle

Before running on a physical vehicle, check the sensor IP addresses and ports, TF configuration, and VESC calibration in the [CAR configuration](src/dopamine-racing-stack/stack_master/config/CAR). Verify emergency-stop functionality and low-speed operation on a controlled track before conducting driving tests.

```bash
ros2 launch stack_master race.launch.xml \
  sim:=false map:=cat5 localization:=pf virtual:=false \
  rviz:=false keyboard_teleop:=false
```

The `cat5` map does not include a Cartographer pbstream file, so use Particle Filter localization.

## Configuration

| Configuration file | Purpose |
| --- | --- |
| [rolling_static_avoidance_params.yaml](src/dopamine-racing-stack/stack_master/config/rolling_static_avoidance_params.yaml) | Planning horizon, obstacle avoidance, and raceline rejoining parameters |
| [rolling_static_state_machine_params.yaml](src/dopamine-racing-stack/stack_master/config/rolling_static_state_machine_params.yaml) | Rolling replanning state transitions and fallback behavior |
| [static_score_params.yaml](src/dopamine-racing-stack/stack_master/config/static_score_params.yaml) | Evaluation criteria for candidate avoidance trajectories |
| [controller.yaml](src/dopamine-racing-stack/stack_master/config/controller.yaml) | Path tracking and vehicle control parameters |
| [maps/](src/dopamine-racing-stack/stack_master/maps/) | Track maps, racelines, and sector-specific speed settings |

## Verification

The original workspace verification records document successful builds of 37 ROS 2 packages, 92 passing tests, and a successful F1TENTH simulator startup. These checks were performed on the code snapshot before renaming. They do not establish race completion, obstacle avoidance performance, or real-vehicle validation.

See the [Verification Notes](src/dopamine-racing-stack/docs/VERIFICATION.md) for the detailed validation scope and limitations.

## Acknowledgements

This project builds on the [HMCL-UNIST / UNICORN Racing Stack](https://github.com/HMCL-UNIST/unicorn-racing-stack) and incorporates code from the following external projects:

- [UNICORN Gym](https://github.com/jeongsang-ryu/unicorn-gym) — F1TENTH simulation
- [2D RayCaster](https://github.com/jeongsang-ryu/2D-RayCaster) — LiDAR simulation and raycasting
- [KISS-ICP Localization](https://github.com/freshleesh/kiss_icp_localization) — Localization

The original code provenance, source commits, and external licenses have been preserved. See [SOURCE_ORIGINS.json](src/dopamine-racing-stack/docs/SOURCE_ORIGINS.json) for individual source origins and [EXPORT_SCOPE.md](src/dopamine-racing-stack/docs/EXPORT_SCOPE.md) for details on the included components.
