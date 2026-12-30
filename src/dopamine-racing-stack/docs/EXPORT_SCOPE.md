# Workspace Scope

This source snapshot includes modified files and untracked runtime files from the original working tree.
The original `.git` and `.gitmodules` metadata were excluded, while the actual submodule sources were included.
Each external project's LICENSE/COPYING files and copyright notices were preserved.

## Included Components

- Rolling static replanning and optional dynamic rolling replanning.
- Scored/static base classes retained as inheritance dependencies of the rolling planner; standalone entry points excluded.
- Start and recovery planning, default dynamic lane changes, and opponent prediction as supporting functions of the existing rolling workflow.
- Perception, control, state machine, Frenet/velocity/sector utilities, simulation, virtual perception, and pitwall.
- Sensor drivers and localization sources for PF, PF+IMU, Cartographer, and KISS.
- Only the runtime publisher that reads existing `global_waypoints.json` files from `gb_optimizer`.

## Excluded Components

- Experimental launch files for local/obstacle racelines, corridor, gap-only, wall-guard, and standalone static-score modes.
- SQP/spliner_planner, map and raceline generation workflows, TODOs, historical issue logs, recordings, and measurement results.
- Build/install/log directories, caches, platform-specific compilation outputs, and original Git history.

## Changes Specific to This Workspace

- `race.launch.xml` is an alias for the rolling entry point, and the shared launch graph is `race_runtime.launch.xml`.
- Legacy and scored static planner selection branches were removed from the shared launch graph.
- Defaults: `map=cat5`, `localization=pf`, `virtual=$(var sim)`, and `accel_boost_enabled=false`. The original rolling wrapper enabled acceleration boost by default; the opt-in argument remains available.
- The conda environment and installation alias were separated under the name `dopamine_rolling`.
- The remaining rolling planner, controller, state-machine algorithms, and parameter files were retained from the original snapshot.

## Maps

Included: cat, cat2, cat3, cat4, cat5, dog, dog2, dopamine, dopamine_2, dopamine_3, dopamine_f, dopamine_f2, dope, dope1, dope2, map2, tai.

Excluded due to missing required racing files: dabin, dabin2, dabin3, dope3, new_map_1230, testç.

Simulation uses Gym ground truth, while real-vehicle PF localization uses the map YAML and image files.
Cartographer requires a `.pbstream` file with the same name as the selected map.
The additional track map for KISS must be provided separately if that feature is enabled.
Because `cat5` does not include a `.pbstream` file, use the default PF localization or simulation.

- The `ros-jazzy-rmw-cyclonedds-cpp` dependency used by `dopamine.sh` was explicitly specified in the workspace environment.
- Deprecated Python 2 and plotting tools unrelated to runtime operation were excluded.
- Shared launch references in tests were updated to `race_runtime.launch.xml`; tests specific to excluded wall-guard configurations are not distributed.
- The ego vehicle's initial pose in `SIM/sim.yaml` was aligned with global waypoint 20 of the default `cat5` map. The previous shared starting point was close to a wall on `cat5`.
