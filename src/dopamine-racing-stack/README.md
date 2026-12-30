# DOPAMINE Racing Stack

ROS 2 Jazzy 기반 DOPAMINE RoboRacer의 인지, 위치 추정, 경로 계획, 주행 상태 관리 및 차량 제어 패키지입니다.

프로젝트 개요, 시스템 구조, 설치 및 실행 방법은 [워크스페이스 README](../../README.md)를 참고하세요.

## Development

워크스페이스 루트에서 변경된 소스를 빌드합니다.

```bash
cd ~/dopamine-roboracer-ws
source src/dopamine-racing-stack/dopamine.sh
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- 시뮬레이션 및 실차 실행: `stack_master/launch/race.launch.xml`
- 주행 설정: [stack_master/config/](stack_master/config/)
- 트랙 설정: [stack_master/maps/](stack_master/maps/)
- 원본 코드 및 외부 라이브러리 출처: [SOURCE_ORIGINS.json](docs/SOURCE_ORIGINS.json)
- 포함 범위 및 검증 기록: [EXPORT_SCOPE.md](docs/EXPORT_SCOPE.md), [VERIFICATION.md](docs/VERIFICATION.md)
