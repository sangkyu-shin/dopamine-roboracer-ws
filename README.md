# DOPAMINE RoboRacer

**ROS 2 Jazzy 기반 1/10 스케일 자율주행 레이싱 시스템**

DOPAMINE은 팀 이름처럼 **도파민 넘치는 레이싱**을 추구합니다. 단순히 빠르게 달리는 것을 넘어, 과감한 주행과 정교한 제어의 균형을 통해 변화하는 트랙 위에서 레이싱의 역동성과 짜릿함을 극대화하는 것이 우리의 목표입니다.

이를 위해 차량의 현재 위치와 주변 장애물을 인식하고, 주행 가능한 경로를 지속적으로 계획하는 자율주행 시스템을 개발하고 있습니다. 이 저장소는 **Rolling Replan 기반 장애물 회피**를 중심으로 인지, 위치 추정, 경로 계획, 상태 관리, 차량 제어를 통합한 주행 워크스페이스입니다.

고정된 레이스라인을 따라 달리는 것에서 나아가, 정적 장애물이 등장하거나 주행 환경이 변화할 때 남은 경로를 다시 평가하고 안전한 경로를 선택하는 것을 목표로 합니다. 동일한 주행 구조를 F1TENTH 시뮬레이터와 실차 환경에서 사용할 수 있도록 구성했습니다.

## Competition & Team

🏆 **RoboRacer G-NEX Championship — 우승 (Champion)**

- **팀명:** DOPAMINE
- **팀원:** 신상규, 황다빈, 조동재, 김하은, 정수영

## Race Demo



https://github.com/user-attachments/assets/d4cfdb43-6e57-46bd-81b5-4ae4170bf8ac



## 주요 기능

| 기능 | 설명 |
| --- | --- |
| **Rolling Replan** | 현재 주행 중인 회피 경로와 충돌 가능성을 지속적으로 확인하고, 필요한 경우 아직 주행하지 않은 구간을 재계획 |
| **Static Obstacle Avoidance** | Frenet 좌표계에서 장애물 양쪽의 후보 경로를 생성하고 장애물 이격 거리, 트랙 경계, 곡률 등을 고려하여 경로 선택 |
| **Dynamic Obstacle Handling** | 상대 차량 추적 및 궤적 예측, 추종·차선 변경 지원. 예측 기반 동적 Rolling Replan은 선택적으로 활성화 |
| **Adaptive Driving Control** | Pure Pursuit 기반 경로 추종, 속도 및 곡률을 고려한 제어, LiDAR 기반 GAP 회피 제어 |
| **State Management** | 일반 레이스라인 추종, 장애물 회피, GAP, 시작 및 복귀 등 상황에 맞는 주행 상태 전환 |
| **Simulation & Real Vehicle** | F1TENTH Gym, RViz 시각화, 장애물 배치, 주행 지표 기록 및 실차용 LiDAR·VESC 인터페이스 |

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

1. **주행 환경 인식** — 차량의 현재 위치, 레이스라인 및 전방 장애물 정보를 바탕으로 계획 구간을 결정합니다.
2. **회피 후보 생성** — 장애물의 위치와 트랙 경계를 고려하여 Frenet 좌표계상의 복수 후보 경로를 생성합니다.
3. **경로 선택** — 충돌 여부를 확인하고 장애물 이격 거리, 경계 여유, 곡률 및 경로 변경 비용 등을 평가합니다.
4. **연속 재계획** — 유효한 기존 경로는 유지하고, 새로운 장애물이나 충돌 가능성이 발생하면 남은 구간을 수정합니다.
5. **Fallback 및 복귀** — 유효한 경로를 찾지 못할 때 주행 상태에 따라 감속·경로 탐색 또는 GAP 회피를 수행하고, 조건을 만족하면 레이스라인으로 복귀합니다.

관련 구현: [Rolling Static Avoidance Planner](src/dopamine-racing-stack/planner/spliner/spliner/rolling_static_avoidance_node.py) · [Controller](src/dopamine-racing-stack/controller) · [State Machine](src/dopamine-racing-stack/state_machine)

## Repository Structure

```text
dopamine-roboracer-ws/
└── src/dopamine-racing-stack/
    ├── controller/          # 경로 추종 및 GAP 제어
    ├── perception/          # 장애물 검출 및 추적
    ├── planner/             # Global waypoint, local planning, rolling replan
    ├── prediction/          # 상대 차량 궤적 예측
    ├── state_machine/       # 주행 상태 및 제어 모드 관리
    ├── state_estimation/    # PF, Cartographer, KISS 등 위치 추정
    ├── sensor/              # LiDAR, VESC 등 하드웨어 인터페이스
    ├── race_utils/          # F1TENTH Gym, Raycaster, 공통 유틸리티
    ├── stack_master/        # Launch, 환경 설정, 트랙 지도
    └── dopamine.sh          # 개발 환경 및 워크스페이스 활성화
```

## Getting Started

### 1. Installation

Linux와 Miniforge/conda 기반 [RoboStack](https://robostack.github.io/) ROS 2 Jazzy 환경을 기준으로 합니다.

```bash
cd ~
git clone https://github.com/sangkyu-shin/dopamine-roboracer-ws.git
cd dopamine-roboracer-ws/src/dopamine-racing-stack

# 시뮬레이션 환경 설치 및 빌드
bash setup_conda_onLaptop.sh

# 실차 환경이 필요한 경우 위 명령 대신 실행
# bash setup_conda_onCar.sh

source dopamine.sh
```

설치 스크립트는 `dopamine_rolling` conda 환경과 동일한 이름의 shell alias를 구성합니다. 기존 ROS 워크스페이스를 활성화하지 않은 새 터미널에서 설치하는 것을 권장합니다.

### 2. Simulation

```bash
source ~/dopamine-roboracer-ws/src/dopamine-racing-stack/dopamine.sh

ros2 launch stack_master race.launch.xml \
  sim:=true map:=cat5 rviz:=true keyboard_teleop:=false
```

기본 트랙은 `cat5`이며, 시뮬레이션의 차량 초기 위치는 레이스라인 waypoint 20입니다. 다른 트랙을 선택할 때는 RViz의 **2D Pose Estimate**로 초기 위치를 지정할 수 있습니다.

| Launch argument | 설명 |
| --- | --- |
| `map:=cat5` | 주행 트랙 선택 |
| `rviz:=false` | Headless 실행 |
| `dynamic_static_avoidance_enabled:=true` | 예측 기반 동적 Rolling Replan 활성화 |
| `metrics:=true` | 주행 지표 CSV 기록 |
| `metrics_out:=/tmp/rolling_metrics.csv` | 지표 파일 저장 위치 |
| `static_obstacles:='x1,y1;x2,y2'` | 시뮬레이션 내 정적 장애물 위치 지정 |

### 3. Real Vehicle

실차 환경에서 실행하기 전 [CAR 설정](src/dopamine-racing-stack/stack_master/config/CAR)의 센서 IP·포트, TF 및 VESC 보정값을 차량에 맞게 확인해야 합니다. 주행 시험은 통제된 트랙에서 비상정지 및 저속 동작을 먼저 확인한 후 실시해야 합니다.

```bash
ros2 launch stack_master race.launch.xml \
  sim:=false map:=cat5 localization:=pf virtual:=false \
  rviz:=false keyboard_teleop:=false
```

`cat5`는 Cartographer용 pbstream을 포함하지 않으므로 Particle Filter 위치 추정을 사용합니다.

## Configuration

| 설정 파일 | 역할 |
| --- | --- |
| [rolling_static_avoidance_params.yaml](src/dopamine-racing-stack/stack_master/config/rolling_static_avoidance_params.yaml) | 계획 구간, 회피 및 복귀 경로 설정 |
| [rolling_static_state_machine_params.yaml](src/dopamine-racing-stack/stack_master/config/rolling_static_state_machine_params.yaml) | Rolling Replan의 상태 전환 및 fallback |
| [static_score_params.yaml](src/dopamine-racing-stack/stack_master/config/static_score_params.yaml) | 회피 경로 후보 평가 기준 |
| [controller.yaml](src/dopamine-racing-stack/stack_master/config/controller.yaml) | 경로 추종 및 차량 제어 |
| [maps/](src/dopamine-racing-stack/stack_master/maps/) | 트랙 지도, 레이스라인, 구간별 속도 설정 |

## Verification

기존 워크스페이스 검증 기록에서 ROS 2 패키지 37개 빌드, 관련 테스트 92개 통과 및 F1TENTH 시뮬레이터 기동을 확인했습니다. 해당 검증은 이름 변경 전의 코드 스냅샷을 대상으로 했으며, 완주·회피 성능 평가 또는 실차 검증 결과를 의미하지 않습니다.

자세한 검증 범위와 제한 사항은 [Verification Notes](src/dopamine-racing-stack/docs/VERIFICATION.md)를 참고하세요.

## Acknowledgements

본 프로젝트는 [HMCL-UNIST / UNICORN Racing Stack](https://github.com/HMCL-UNIST/unicorn-racing-stack)을 기반으로 구성했으며, 다음 외부 프로젝트의 코드를 포함합니다.

- [UNICORN Gym](https://github.com/jeongsang-ryu/unicorn-gym) — F1TENTH 시뮬레이션
- [2D RayCaster](https://github.com/jeongsang-ryu/2D-RayCaster) — LiDAR 시뮬레이션 및 Raycasting
- [KISS-ICP Localization](https://github.com/freshleesh/kiss_icp_localization) — 위치 추정

기반 코드의 출처, 원본 커밋 및 외부 라이선스는 보존합니다. 소스별 출처는 [SOURCE_ORIGINS.json](src/dopamine-racing-stack/docs/SOURCE_ORIGINS.json), 상세 포함 범위는 [EXPORT_SCOPE.md](src/dopamine-racing-stack/docs/EXPORT_SCOPE.md)를 참고하세요.
