# Verification Record — 2026-12-30

> This record documents verification of the original workspace before renaming. The paths and results below reflect the original tests, not a new ROS 2 execution test performed after renaming the workspace to DOPAMINE.

## Results

- ROS `package.xml` / colcon discovery: 41 packages.
- 37 packages were successfully built using separate build and install directories.
- Four packages were excluded from this build: Cartographer, cartographer_ros, cartographer_rviz, and KISS. Their source code is included.
- The existing unicorn conda dependency environment was used, without sourcing the original workspace's install directory. A fresh conda installation on a new computer was not repeated during this verification.
- Existing rolling planner, controller, and state-machine tests: **92 passed**.
- Python syntax for all included files, stack_master XML syntax, static launch paths, and map image references were checked.
- `race.launch.xml --show-args` succeeded. Defaults: `map=cat5`, `localization=pf`.
- The existing rolling planner and base classes, controller, and state-machine code were retained unchanged in the copy.
- A Git dry run confirmed that the main sources, maps, and COLCON_IGNORE files were included. No original Git metadata or external symbolic links were present.

## Simulation Smoke Check

The simulation ran for 25 seconds using ROS domain 217, localhost discovery, and no RViz.
It used the Gym and raycaster sources included in the workspace. No tracebacks, ERROR messages, or unexpected node terminations were observed before the shutdown request.
The map, raceline, sector, perception, state machine, controller, and rolling planner nodes initialized successfully.
The metrics file contained 467 rows, with a final distance traveled of **10.50 m**.
As a stationary period was observed after movement, **this confirms startup and system connectivity, not race completion or obstacle avoidance performance**.
Real-vehicle operation, the RViz display, other operating systems, and a fresh conda installation were not verified.
After 25 seconds, the test was terminated by the timeout command's SIGINT; exit code 124 was expected.

```bash
ros2 launch stack_master race.launch.xml \
  sim:=true map:=cat5 rviz:=false keyboard_teleop:=false \
  metrics:=true metrics_out:=/tmp/unicorn_rolling_validation/metrics.csv
```

Defaults: `min_speed=1.5`, `rolling_static_score_fallback_on_empty=false`,
`dynamic_static_avoidance_enabled=false`, `accel_boost_enabled=false`.
The simulation starts at global waypoint 20 on `cat5`.

## Build Procedure

At the time of verification, the workspace source was located at `/home/dopamine/unicorn_rolling_ws/src`, with generated outputs separated under `/tmp/unicorn_rolling_validation`.

```bash
colcon --log-base /tmp/unicorn_rolling_validation/log build \
  --base-paths /home/dopamine/unicorn_rolling_ws/src \
  --build-base /tmp/unicorn_rolling_validation/build \
  --install-base /tmp/unicorn_rolling_validation/install \
  --symlink-install --parallel-workers 3 \
  --packages-ignore cartographer cartographer_ros cartographer_rviz kiss_icp_localization \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
```

This build included sensor driver and PF sources, but hardware operation was not tested.
There were stderr warnings, including CMake deprecation warnings, but no final build failures.
A missing `gb_optimizer._tph_compat` import identified during the initial workspace extraction was resolved by including it and rebuilding.
Tests were aligned with the new internal launch filename, and tests specific to excluded wall-guard experiments were omitted from distribution.

## Original Verification Artifacts (Local Machine)

- /tmp/unicorn_rolling_build.log
- /tmp/unicorn_rolling_publisher_build.log
- /tmp/unicorn_rolling_tests.log
- /tmp/unicorn_rolling_smoke.log
- /tmp/unicorn_rolling_validation/metrics.csv

Build artifacts and runtime logs were not included in the distributed workspace.
