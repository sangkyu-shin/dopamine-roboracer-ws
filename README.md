# DOPAMINE RoboRacer – Rolling Replan Workspace

rolling replan 실행용으로 분리한 ROS 2 Jazzy 워크스페이스입니다.
`src/dopamine-racing-stack`에 실행 소스·설정·지도·외부 소스가 들어 있습니다.
기반 프로젝트: [UNICORN racing stack](https://github.com/HMCL-UNIST/unicorn-racing-stack). 원본 및 외부 코드의 출처와 라이선스는 유지합니다.
폴더 전체를 옮기세요. 원본 워크스페이스나 기존 Git submodule checkout은 필요하지 않습니다.

## 새 컴퓨터에서 설치

Linux + Miniforge/conda의 RoboStack 경로를 기준으로 합니다.
아래 예시는 이 폴더를 `~/dopamine-roboracer-ws`로 옮겼을 때입니다.
설치 시 인터넷 연결과 컴파일 도구 설치 공간이 필요합니다. conda/pip 패키지는 압축파일에 포함하지 않습니다.

```bash
cd ~/dopamine-roboracer-ws/src/dopamine-racing-stack
bash setup_conda_onLaptop.sh    # 시뮬레이션용 설치 + 빌드
# 실차 센서/위치추정까지 빌드하려면 대신:
# bash setup_conda_onCar.sh
source dopamine.sh
```

설치 스크립트는 `dopamine_rolling` conda 환경과 `dopamine_rolling` shell alias를 사용합니다.
기존 `unicorn` 환경과 독립적으로 사용합니다. 기존 ROS 워크스페이스를 source하지 않은 새 터미널에서 시작하세요.
기존 설치 스크립트의 시스템 socket buffer 설정 단계는 sudo를 요청할 수 있으며 실패해도 설치를 계속합니다.
설치와 빌드는 이동한 컴퓨터에서 수행해야 합니다. 기존 컴퓨터의 build/install은 포함하지 않았습니다.

## 실행

```bash
source ~/dopamine-roboracer-ws/src/dopamine-racing-stack/dopamine.sh
ros2 launch stack_master race_static_rolling_replan.launch.xml \
  sim:=true map:=cat5 rviz:=true keyboard_teleop:=false
```

이 분리본에서는 `race.launch.xml`도 같은 rolling replan을 실행합니다.
화면 없이 실행하려면 `rviz:=false`를 사용합니다.
기본 시뮬레이션 시작 위치는 cat5 레이스라인의 waypoint 20입니다. 다른 지도를 고르면 RViz의 2D Pose Estimate로 시작 위치를 지정하세요.
기존 rolling wrapper에서 사용하는 start/recovery, 동적 장애물 보조 처리, 인지/제어/state machine은 유지했습니다.
`scored_static_avoidance_node.py`와 `static_avoidance_node.py`는 rolling의 상속 기반 코드이므로 포함되지만 독립 실행 노드로 등록하지 않았습니다.

실차 설치 완료 후, 차량에 맞는 센서 IP/포트·VESC 보정·TF를 `config/CAR`에서 확인하고 실행합니다.

```bash
ros2 launch stack_master race_static_rolling_replan.launch.xml \
  sim:=false map:=cat5 localization:=pf virtual:=false \
  rviz:=false keyboard_teleop:=false
```

지도는 `src/dopamine-racing-stack/stack_master/maps/`에서 선택합니다.
`cat5`에는 pbstream이 없으므로 Cartographer 대신 기본 PF를 사용하세요.
시뮬레이션 위치추정은 gym ground truth입니다.

```bash
# 선택 기능
# 동적 장애물 rolling: dynamic_static_avoidance_enabled:=true
# 기록: metrics:=true metrics_out:=/tmp/rolling_metrics.csv
# 장애물 배치: 'static_obstacles:=x1,y1;x2,y2'
```

기본값은 `min_speed:=1.5`, `rolling_static_score_fallback_on_empty:=false`,
`dynamic_static_avoidance_enabled:=false`, `accel_boost_enabled:=false`입니다.
원본 rolling wrapper와 비교해 기본 map을 존재하는 cat5로 바꾸고,
실차 localization 인자를 노출했으며, virtual은 sim에 따르고 accel boost는 기본 비활성화했습니다.

## 튜닝과 재빌드

- rolling: `stack_master/config/rolling_static_avoidance_params.yaml`
- rolling 상태 전환: `stack_master/config/rolling_static_state_machine_params.yaml`
- 공유 후보 점수: `stack_master/config/static_score_params.yaml`
- 제어기: `stack_master/config/controller.yaml`
- 지도별 속도: `stack_master/maps/<map>/speed_scaling.yaml`

소스/launch 변경 후 워크스페이스 루트에서 빌드합니다.

```bash
cd ~/dopamine-roboracer-ws
source src/dopamine-racing-stack/dopamine.sh
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

맵/레이스라인 생성기는 포함하지 않았습니다. 새 지도는 별도 생성 후 이미지, 지도 YAML,
`global_waypoints.json`, `speed_scaling.yaml`, `ot_sectors.yaml`을 같은 이름의 폴더에 넣습니다.

## Git에 올리기

폴더를 원하는 위치로 옮긴 다음 워크스페이스 루트를 저장소로 만들 수 있습니다.

```bash
cd ~/dopamine-roboracer-ws
git init
git add .
git commit -m "Initial rolling replan workspace"
```

원격 저장소로 배포하려면 워크스페이스 루트 전체를 push하세요.
외부 소스는 일반 파일로 포함했으며 각 LICENSE/COPYING을 보존했습니다.
`.gitignore`가 build/install/log와 캐시를 제외합니다.
분리 범위: [EXPORT_SCOPE.md](src/dopamine-racing-stack/docs/EXPORT_SCOPE.md)
소스 출처: [SOURCE_ORIGINS.json](src/dopamine-racing-stack/docs/SOURCE_ORIGINS.json)
원본 검증 결과: [VERIFICATION.md](src/dopamine-racing-stack/docs/VERIFICATION.md)

### 이름 변경 후 확인

파일/폴더 이름, conda 환경 및 alias, 실행 경로를 DOPAMINE으로 변경했습니다. Python 구문, ROS package.xml 및 stack_master XML 구문, 주요 shell 스크립트 구문을 확인했습니다. ROS 2 런타임 빌드 및 실차 재검증은 별도로 필요합니다.
