# Multimodal & Reinforcement Learning

이미지와 텍스트를 함께 다루는 모델과 강화학습 알고리즘을 실습했습니다. 미로 예제에서는 Q값을 표에 저장하는 방식과 신경망으로 추정하는 방식을 비교합니다.

## Contents

| 순서 | 주제 | 내용 |
| --- | --- | --- |
| 01 | [Multimodal](./01_multimodal.ipynb) | 이미지와 텍스트를 함께 처리하는 모델 |
| 02 | [Reinforcement Learning](./02_강화학습.ipynb) | 상태, 행동, 보상과 정책 |
| 03 | [Model-Free RL](./03_강화학습_모델프리.ipynb) | 환경과 상호작용하며 행동 가치 학습 |
| 04 | [Deep Reinforcement Learning](./04_딥강화학습.ipynb) | 신경망을 이용한 가치 추정 |
| 05 | [A2C · A3C · PPO](./05_A2C_A3C_PPO.ipynb) | Actor-Critic 기반 알고리즘과 [A3C 예제](./05_A3C_예제.py) |

## Implementations

| 파일 | 역할 |
| --- | --- |
| [maze_env.py](./maze_env.py) | 미로의 상태와 행동, 보상 규칙 정의 |
| [maze_game.py](./maze_game.py) | 미로 게임 실행과 화면 표시 |
| [Q_learning.py](./Q_learning.py) | 상태와 행동에 따른 Q값을 표로 관리 |
| [maze_DQN.py](./maze_DQN.py) | 신경망으로 행동별 Q값을 추정해 경로 학습 |

## Directories

- [game/](./game/) — 게임 예제의 패키지 목록을 담은 폴더입니다. 미로 실행 코드는 저장소 최상위에 있습니다.
- [images/](./images/) — 강화학습 예시 화면과 좌우 도착 확률 그림을 모았습니다.
