# DOPAMINE Racing Stack

The ROS 2 Jazzy packages for DOPAMINE RoboRacer, covering perception, localization, path planning, driving state management, and vehicle control.

See the [workspace README](../../README.md) for the project overview, system architecture, installation, and operation instructions.

## Development

Build modified source code from the workspace root.

```bash
cd ~/dopamine-roboracer-ws
source src/dopamine-racing-stack/dopamine.sh
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- Simulation and real-vehicle launch: `stack_master/launch/race.launch.xml`
- Driving configuration: [stack_master/config/](stack_master/config/)
- Track configuration: [stack_master/maps/](stack_master/maps/)
- Original source code and external library provenance: [SOURCE_ORIGINS.json](docs/SOURCE_ORIGINS.json)
- Included components and verification records: [EXPORT_SCOPE.md](docs/EXPORT_SCOPE.md), [VERIFICATION.md](docs/VERIFICATION.md)
