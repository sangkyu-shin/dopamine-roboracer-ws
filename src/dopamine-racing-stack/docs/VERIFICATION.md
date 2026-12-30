# 검증 기록 — 2026-12-30

> 이름 변경 이전 원본 워크스페이스의 검증 기록입니다. 아래 경로와 결과는 실제 원본 시험 기록이며, DOPAMINE 이름 변경 후의 ROS2 실행을 검증한 결과가 아닙니다.

## 결과
- ROS package.xml / colcon discover: 41 packages.
- 별도 build/install 경로에서 37 packages 빌드 성공.
- Cartographer / cartographer_ros / cartographer_rviz / KISS 4개는 이번 빌드에서 제외했다. 소스는 포함한다.
- 기존 unicorn conda 의존성 환경을 사용하되 기존 워크스페이스 install은 source하지 않았다.
  새 컴퓨터에서 conda 환경을 새로 설치하는 단계는 이번에 재실행하지 않았다.
- rolling/controller/state-machine 관련 기존 테스트: **92 passed**.
- 전체 포함 Python 구문, stack_master XML 구문, 정적 launch 경로, 지도 이미지 참조 확인.
- race.launch.xml --show-args 성공. 기본 map=cat5, localization=pf.
- 기존 rolling planner와 기반 클래스, controller 및 state-machine 코드는 복사본 그대로 유지했다.
- Git dry-run에서 주요 소스·지도·COLCON_IGNORE가 포함되는 것을 확인. 기존 Git metadata와 외부 symlink 없음.

## Simulation smoke check
ROS domain 217, localhost discovery, RViz 없이 25초 실행했다.
분리본의 gym 소스와 raycaster를 사용했다. 종료 요청 전 Traceback/ERROR/node 비정상 종료 없음.
지도/레이스라인/sector/인지/상태머신/제어기/rolling 노드가 초기화됐다.
metrics 467행, 최종 이동 거리 **10.50 m**.
이동 후 정지 구간이 관측됐으므로 **기동·연결 확인이며 완주/회피 성능 검증은 아니다**.
실차 구동과 RViz 화면, 다른 OS 및 새 conda 설치는 검증하지 않았다.
25초 후 timeout의 SIGINT로 종료했고 반환값 124는 예정된 종료다.

```bash
ros2 launch stack_master race.launch.xml \
  sim:=true map:=cat5 rviz:=false keyboard_teleop:=false \
  metrics:=true metrics_out:=/tmp/unicorn_rolling_validation/metrics.csv
```

기본값: min_speed=1.5, rolling_static_score_fallback_on_empty=false,
dynamic_static_avoidance_enabled=false, accel_boost_enabled=false.
SIM 시작점은 cat5 global waypoint 20이다.

## 빌드 방법
검증 당시 workspace source는 /home/dopamine/unicorn_rolling_ws/src,
생성물은 /tmp/unicorn_rolling_validation 아래에 분리했다.

```bash
colcon --log-base /tmp/unicorn_rolling_validation/log build \
  --base-paths /home/dopamine/unicorn_rolling_ws/src \
  --build-base /tmp/unicorn_rolling_validation/build \
  --install-base /tmp/unicorn_rolling_validation/install \
  --symlink-install --parallel-workers 3 \
  --packages-ignore cartographer cartographer_ros cartographer_rviz kiss_icp_localization \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
```

이 빌드에는 센서 드라이버와 PF 소스도 포함되지만 하드웨어 실행은 하지 않았다.
CMake deprecation 등의 stderr 경고는 있었으며 최종 build 실패는 없었다.
초기 분리 중 발견한 gb_optimizer._tph_compat import 누락은 포함 후 재빌드해 해결했다.
테스트는 새 내부 launch 파일명에 맞추었고 제외한 wall-guard 실험의 전용 테스트는 배포에서 제외했다.

## 원시 검증 자료 (이 컴퓨터)
- /tmp/unicorn_rolling_build.log
- /tmp/unicorn_rolling_publisher_build.log
- /tmp/unicorn_rolling_tests.log
- /tmp/unicorn_rolling_smoke.log
- /tmp/unicorn_rolling_validation/metrics.csv

배포 폴더에는 빌드 산출물·런타임 로그를 포함하지 않았다.
