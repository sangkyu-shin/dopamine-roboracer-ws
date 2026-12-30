# 분리 범위

현재 working tree의 수정 파일과 미추적 runtime 파일까지 복사한 소스 스냅샷이다.
기존 .git/.gitmodules는 제외하고 submodule의 실제 소스를 포함했다.
각 외부 프로젝트의 LICENSE/COPYING과 저작권 표시는 유지했다.

## 포함
- rolling static replan과 선택적 dynamic rolling.
- scored/static 기반 클래스는 rolling의 상속 의존성으로 유지. 별도 실행 entry point는 제외.
- start/recovery, 기본 dynamic lane-change, opponent prediction은 기존 rolling 실행의 보조 기능.
- 인지/제어/state machine, Frenet/velocity/sector 유틸리티, simulator/virtual perception/pitwall.
- 센서 드라이버와 PF/PF+IMU/Cartographer/KISS 위치추정 소스.
- gb_optimizer는 기존 global_waypoints.json을 읽는 runtime publisher만 포함.

## 제외
- local/obstacle raceline, corridor, gap-only, wall-guard 전용 실험 launch, static-score 단독 launch.
- SQP/spliner_planner, 맵·레이스라인 생성 작업 흐름, TODO, 과거 문제 기록, 녹화/측정 결과.
- build/install/log, 캐시, 플랫폼별 컴파일 결과, 기존 Git 이력.

## 분리본에서만 변경
- race.launch.xml은 rolling entry point의 alias, 공통 실행 그래프는 race_runtime.launch.xml.
- 공통 그래프에서 legacy/scored static planner 선택 분기 제거.
- 기본 map=cat5, localization=pf, virtual=$(var sim), accel_boost_enabled=false.
  원래 rolling wrapper의 accel_boost_enabled=true와 다르며 opt-in 인자는 유지한다.
- conda 환경과 설치 alias는 dopamine_rolling으로 분리.
- 나머지 rolling/controller/state-machine 알고리즘과 파라미터 파일은 원본 그대로.

## 지도
포함: cat, cat2, cat3, cat4, cat5, dog, dog2, dopamine, dopamine_2, dopamine_3, dopamine_f, dopamine_f2, dope, dope1, dope2, map2, tai.

필수 race 파일이 없어 제외: dabin, dabin2, dabin3, dope3, new_map_1230, testç.

Simulation은 gym ground truth, 실차 PF는 지도 YAML/이미지를 사용한다.
Cartographer는 선택한 지도와 같은 이름의 .pbstream이 필요하다.
KISS의 추가 track map은 해당 기능을 활성화할 경우 별도로 필요하다.
cat5에는 .pbstream이 없으므로 기본 PF 또는 simulation을 사용한다.

- 분리본 환경에 dopamine.sh가 사용하는 ros-jazzy-rmw-cyclonedds-cpp 의존성을 명시했다.
- runtime과 무관한 Python 2 deprecated/plot 도구는 제외했다.

- 테스트의 공통 launch 참조를 race_runtime.launch.xml로 갱신하고, 제외된 wall-guard 전용 설정 테스트는 배포하지 않는다.

- SIM/sim.yaml의 ego 시작 위치를 기본 지도 cat5의 global waypoint 20에 맞췄다. 기존 공통 시작점은 cat5의 벽 근처였다.
