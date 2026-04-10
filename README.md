# 구조물 안정성 물리 추론 AI 경진대회

DACON 구조물 안정성 예측 대회용 학습/추론 코드입니다.  
입력은 `front.png`, `top.png` 2장이고, 출력은 구조물이 `10초 안에 unstable 상태가 될 확률`입니다.

- 평가 지표: `LogLoss`
- 제출 형식: `id, unstable_prob, stable_prob`
- 최종 목표: 낮은 `public/private LogLoss`

## 한눈에 보기

이 프로젝트는 아래 순서로 동작합니다.

1. `train + dev`를 사용해 5-Fold 학습
2. 각 fold 검증 logits에 대해 temperature scaling 적용
3. test 데이터에 대해 fold별 예측
4. fold 예측을 OOF 성능 기반 가중 평균
5. `submission.csv` 생성

멀티시드까지 하면 흐름은 이렇습니다.

1. `seed=42`
2. `seed=123`
3. `seed=777`
4. 세 run의 `submission.csv`를 앙상블

## 문제 설명

블록 구조물의 정면 사진과 상단 사진을 보고, 구조물이 안정 상태를 유지할지 무너질지를 예측합니다.

데이터 구성은 다음과 같습니다.

| split | 개수 | 정답 | 비고 |
|---|---:|---|---|
| `train` | 1,000 | 있음 | `simulation.mp4` 포함 |
| `dev` | 100 | 있음 | 실제 평가 환경과 유사 |
| `test` | 1,000 | 없음 | 제출 대상 |

중요한 점은 다음과 같습니다.

- `train`은 카메라와 광원이 고정된 비교적 깨끗한 환경입니다.
- `dev/test`는 카메라와 광원이 변동하는 환경입니다.
- 따라서 `train`에만 과적합되면 리더보드 점수가 잘 안 나옵니다.

## 디렉토리 구조

```text
.
├── model/
│   ├── run.py
│   ├── train.py
│   ├── ensemble.py
│   ├── camera_norm.py
│   ├── physics_feat.py
│   └── frozen_pipeline.py
├── open/
│   ├── train/
│   ├── dev/
│   ├── test/
│   ├── train.csv
│   ├── dev.csv
│   └── sample_submission.csv
├── motion_targets.csv
├── requirements.txt
└── README.md
```

핵심 파일은 아래 3개입니다.

- `model/run.py`: 학습 + 제출 생성 진입점
- `model/train.py`: 모델, 데이터셋, CV, temperature scaling
- `model/ensemble.py`: 여러 run 결과 앙상블

## 설치

```bash
pip install -r requirements.txt
```

가상환경을 쓰는 경우:

```bash
./venv/bin/pip install -r requirements.txt
```

## 빠른 시작

가장 먼저 아래 명령으로 코드가 정상 동작하는지 확인하는 것을 권장합니다.

```bash
RUN_MODE=fast \
OUT_DIR=./runs/fast_check \
SEED=42 \
NUM_WORKERS=4 \
./venv/bin/python model/run.py
```

`RUN_MODE=fast`는 빠른 점검용입니다.

- `2 folds`
- `10 epochs`
- 학습/추론 경로 확인용

점수를 노리는 실전 제출은 `RUN_MODE=full` 또는 기본값으로 돌리면 됩니다.

## 실전 실행 방법

### 1. 1시드 학습 + 제출 파일 생성

기본 명령:

```bash
OUT_DIR=./runs/s42 \
SEED=42 \
BACKBONE=efficientnet_v2_l \
IMAGE_SIZE=224 \
BATCH_SIZE=16 \
EPOCHS=30 \
NUM_FOLDS=5 \
NUM_WORKERS=4 \
TTA=true \
./venv/bin/python model/run.py

```

완료되면 아래 파일이 생성됩니다.

- `runs/s42/cv_summary.csv`
- `runs/s42/oof_all.csv`
- `runs/s42/submission.csv`

### 2. 멀티시드 학습

```bash
OUT_DIR=./runs/s42  SEED=42  NUM_WORKERS=4 ./venv/bin/python model/run.py
OUT_DIR=./runs/s123 SEED=123 NUM_WORKERS=4 ./venv/bin/python model/run.py
OUT_DIR=./runs/s777 SEED=777 NUM_WORKERS=4 ./venv/bin/python model/run.py
```

### 3. 앙상블 제출 파일 생성

```bash
./venv/bin/python model/ensemble.py \
  --runs runs/s42 runs/s123 runs/s777 \
  --out runs/ensemble_submission.csv
```

최종 제출 파일:

- `runs/ensemble_submission.csv`

## GPU별 권장 설정

현재 `model/run.py`는 GPU 종류에 따라 기본 백본을 자동 선택하지만, 실전에서는 명시적으로 설정하는 편이 낫습니다.

### 최고 점수 목표

24GB 이상 CUDA GPU라면:

```bash
OUT_DIR=./runs/s42 \
SEED=42 \
BACKBONE=dinov2_large \
IMAGE_SIZE=518 \
BATCH_SIZE=4 \
EPOCHS=30 \
NUM_FOLDS=5 \
NUM_WORKERS=4 \
TTA=true \
./venv/bin/python model/run.py
```

권장 GPU:

- `RTX 4090`
- `RTX 3090`
- `A5000 24GB`
- `A100`
- `L40S`

### 12GB~16GB GPU

메모리가 넉넉하지 않다면:

```bash
OUT_DIR=./runs/s42 \
SEED=42 \
BACKBONE=efficientnet_v2_l \
IMAGE_SIZE=224 \
BATCH_SIZE=16 \
EPOCHS=30 \
NUM_FOLDS=5 \
NUM_WORKERS=4 \
TTA=true \
./venv/bin/python model/run.py
```

권장 GPU:

- `RTX 3080`
- `RTX 4070 Ti`
- `T4`
- `V100 16GB`

### CPU

CPU도 실행은 되지만 실전 점수용으로는 비권장입니다.  
이 경우 학습 시간이 길고 성능도 떨어질 가능성이 큽니다.

## 예상 소요 시간

대략적인 기준입니다. 데이터 로딩 속도와 GPU 성능에 따라 달라질 수 있습니다.

| 환경 | 권장 백본 | 1시드 5-Fold 예상 시간 |
|---|---|---|
| 40GB급 CUDA | `dinov2_large` | 약 `4~8시간` |
| 24GB급 CUDA | `dinov2_large` | 약 `6~10시간` |
| 12~16GB CUDA | `efficientnet_v2_l` | 약 `2~4시간` |
| CPU only | `efficientnet_v2_s` | 비권장 |

멀티시드 3개를 모두 돌리면 총 소요 시간은 대략 3배로 보면 됩니다.

## 자주 바꾸는 옵션

`model/run.py`는 환경변수로 주요 설정을 바꿀 수 있게 되어 있습니다.

| 환경변수 | 설명 | 예시 |
|---|---|---|
| `OUT_DIR` | 결과 저장 폴더 | `./runs/s42` |
| `SEED` | 랜덤 시드 | `42` |
| `BACKBONE` | 백본 모델 | `dinov2_large` |
| `IMAGE_SIZE` | 입력 해상도 | `518` |
| `BATCH_SIZE` | 배치 크기 | `4` |
| `EPOCHS` | 학습 epoch 수 | `30` |
| `NUM_FOLDS` | CV fold 수 | `5` |
| `NUM_WORKERS` | DataLoader worker 수 | `4` |
| `TTA` | 추론 시 TTA 사용 여부 | `true` |
| `RUN_MODE` | `fast` 또는 `full` | `fast` |

예시:

```bash
OUT_DIR=./runs/exp1 \
SEED=42 \
BACKBONE=dinov2_large \
IMAGE_SIZE=518 \
BATCH_SIZE=4 \
EPOCHS=30 \
NUM_FOLDS=5 \
NUM_WORKERS=4 \
TTA=true \
./venv/bin/python model/run.py
```

## 이 코드의 핵심 전략

점수에 직접 영향 주는 포인트는 아래입니다.

- `train + dev`를 함께 사용한 5-Fold 학습
- hard label 사용
- EMA 기반 검증/저장
- temperature scaling
- TTA 후 logit 평균
- fold별 OOF 성능 기반 가중 앙상블

추가로 들어가는 보조 요소:

- top-view 카메라 정규화
- 기하학 기반 물리 특징 추출
- warmup + cosine scheduler
- gradient clipping

## 중단 후 재실행

중간에 학습이 끊겨도 같은 명령을 다시 실행하면 이어서 진행됩니다.

- fold 완료: `temperature.json`이 있으면 해당 fold는 건너뜀
- fold 진행 중: `checkpoint.pt`가 있으면 이어서 학습

즉, 아래처럼 같은 명령을 다시 치면 됩니다.

```bash
OUT_DIR=./runs/s42 \
SEED=42 \
NUM_WORKERS=4 \
./venv/bin/python model/run.py
```

## 결과 파일 설명

각 run 디렉토리에는 보통 아래 파일이 생깁니다.

- `fold_1/` ~ `fold_5/`
- `cv_summary.csv`
- `oof_all.csv`
- `submission.csv`

fold 내부 파일:

- `best_model.pt`: 해당 fold 최적 가중치
- `temperature.json`: temperature scaling 값과 검증 점수
- `oof_valid.csv`: 해당 fold 검증 예측
- `checkpoint.pt`: 학습 도중 저장되는 재시작용 파일

## 현재 포함된 보조 파이프라인

`model/frozen_pipeline.py`는 CPU 환경에서도 돌아가는 간단한 베이스라인입니다.  
실전 점수용 메인 파이프라인은 아닙니다.

권장 사용 순서:

1. 로컬 CPU에서 `frozen_pipeline.py`로 구조 확인
2. GPU 환경에서 `model/run.py`로 본 학습
3. 멀티시드 앙상블 후 제출

## 권장 실전 순서

가장 현실적인 순서는 아래입니다.

1. `RUN_MODE=fast`로 코드가 끝까지 도는지 확인
2. 1시드 full 학습
3. 점수 괜찮으면 시드 2개 추가
4. `ensemble.py`로 최종 제출 생성

## 참고

이 README의 목표는 “바로 실행할 수 있게 하는 것”입니다.  
코드 내부 구현은 아래 파일을 보면 됩니다.

- `model/run.py`
- `model/train.py`
- `model/ensemble.py`
