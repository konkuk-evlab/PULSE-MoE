# PULSE-MoE: Sparse Mixture-of-Experts for PPG-Based Heart Rate Estimation

정수흠(Suheum Jeong), 지서원(Seowon Ji) · 건국대학교 컴퓨터공학부

손목에서 측정한 광용적맥파(PPG)와 3축 가속도(ACC)로 8초 구간의 심박수(BPM)를 추정한다.
세 개의 교차 어텐션 전문가가 두 신호를 결합하고, 라우터가 구간마다 두 전문가의 가중치를 결정한다.

## 방법

PPG-DaLiA의 손목 BVP 신호를 64 Hz에서 32 Hz로 다운샘플링해 ACC와 맞춘다.
2초 간격으로 8초 윈도우를 만들고 훈련 세트에서 PPG와 ACC의 평균과 표준편차를 각각 구해 훈련·검증·테스트에 동일하게 적용한다.
기본 입력 크기는 PPG `[B, 1, 256]`, ACC `[B, 3, 256]`이다.

```mermaid
flowchart LR
    P["PPG"] --> CP["Conv 32 → 48 → 64"]
    A["ACC x, y, z"] --> CA["Conv 32 → 48 → 64"]
    CP --> F["PPG 및 ACC 특징"]
    CA --> F
    F --> E1["Cross-Attention 1 → LayerNorm"]
    F --> E2["Cross-Attention 2 → LayerNorm"]
    F --> E3["Cross-Attention 3 → LayerNorm"]
    F --> R["신호별 평균 풀링 → 연결<br/>Dense 64 → 3 → Top-2 Softmax"]
    E1 --> W["가중합"]
    E2 --> W
    E3 --> W
    R --> W
    W --> H["Flatten → Dense 32 → 1"] --> HR["HR"]
```

[모델 구현](src/models/modified_pulse_moe.py)의 기본 설정은 다음과 같다.

| 구성 | 연산 |
| --- | --- |
| 인코더 | PPG와 ACC 세 축에 동일한 인코더를 적용한다. 각 블록은 32, 48, 64채널 순으로 구성한다. |
| Conv Block | Conv1d(커널 5, 팽창률 2)와 ReLU를 세 번 반복한 뒤 평균 풀링(블록별 크기 4, 2, 2)과 Dropout(0.5)을 적용한다. |
| 전문가 3개 | PPG를 쿼리로, ACC를 키와 값으로 사용한다. 헤드 4개에 각 16차원을 배정하고 출력에 LayerNorm을 적용한다. |
| 라우터 | ACC 세 축의 특징을 먼저 평균 낸다. PPG와 ACC 각각의 시간 평균을 연결해 128차원 벡터를 만든다. Dense 64 → 3을 거쳐 가장 큰 점수 두 개에만 Softmax를 적용한다. |
| 회귀층 | 전문가 출력의 가중합을 16 × 64에서 1,024차원으로 펼친 뒤 Dense 32 → 1로 심박수를 구한다. |

세 전문가를 모두 계산하고 선택한 두 출력만 합산한다. 각 윈도우는 독립적으로 처리한다.
학습 시 각 폴드의 훈련 구간에서 구한 평균 심박수로 마지막 출력층의 편향을 초기화한다.
기본 손실은 심박수 MAE와 전문가 사용 균형 손실의 가중합이다. 균형 손실의 계수는 0.01이다.

## 결과

논문 표 I은 PPG-DaLiA 피험자 15명의 LOSO 평가 결과다. 세 모델 모두 Temporal Clipping을 적용한 뒤 MAE를 계산했다.
S1~S15는 피험자별 MAE(BPM), Mean은 15명의 MAE를 동일한 가중치로 평균한 값이다.
값이 낮을수록 좋으며, 각 열의 최솟값을 굵게 표시했다.

| 모델 | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | S10 | S11 | S12 | S13 | S14 | S15 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PULSE | **3.23** | 2.91 | 2.20 | 4.32 | 7.76 | 3.65 | 2.44 | 9.56 | 6.20 | 2.70 | 5.06 | 8.94 | 2.03 | 2.90 | 2.89 | 4.45 |
| Modified PULSE | 3.24 | 2.99 | 2.38 | 4.30 | 7.93 | 3.26 | **2.39** | 10.28 | **6.08** | 2.58 | **3.84** | 7.57 | 2.06 | **2.68** | 2.70 | 4.29 |
| PULSE-MoE (Ours) | 3.45 | **2.77** | **2.14** | **4.14** | **6.47** | **2.92** | **2.39** | **8.49** | 6.34 | **2.43** | 4.56 | **4.68** | **1.94** | 2.79 | **2.69** | **3.88** |

PULSE-MoE의 평균 MAE는 **3.88 BPM**으로, PULSE보다 0.57 BPM, Modified PULSE보다 0.41 BPM 낮았다.

### 전문가 수와 라우팅 분석

논문 표 II에서 Top-2를 고정했을 때 전문가 4개의 평균 MAE는 4.12 BPM, 3개는 **3.88 BPM**이었다.
표 III은 전체 LOSO 폴드에서 각 전문가가 받은 평균 가중치를 보여준다.

| Expert 1 | Expert 2 | Expert 3 |
| ---: | ---: | ---: |
| 0.199 | 0.387 | 0.414 |

## 구조

```text
scripts/
├── training/      # PPG-DaLiA LOSO 학습과 합성 데이터 예제
├── validation/    # 모델 구조, Top-2 가중치, 역전파 검증
├── evaluation/    # 저장된 예측의 후처리 및 지표 재계산
└── analysis/      # 체크포인트별 전문가 선택과 가중치 추출
src/
├── data/          # 피험자별 데이터 로딩, 윈도우 구성, 분할
├── models/        # 인코더, 교차 어텐션, 라우터, 회귀층
├── training/      # 학습 및 평가 루프, 손실 함수
└── evaluation/    # MAE, RMSE, 편향과 인과적 후처리
```

## 실행

Python 3.10 이상을 사용한다. 모든 명령은 이 README가 있는 디렉토리에서 실행한다.
Python 3.11, PyTorch 2.12.1 CPU, NumPy 2.4.6 환경에서 동작을 확인했다.

### 설치 및 모델 검증

```bash
python -m pip install -r requirements.txt
python scripts/validation/example_forward.py
python scripts/training/train_skeleton.py
```

두 예제는 데이터셋 없이 실행할 수 있다. 기본 모델의 학습 가능한 파라미터는 189,460개다.

### PPG-DaLiA 학습

데이터와 체크포인트는 배포 파일에서 제외했다. 신뢰할 수 있는 PPG-DaLiA 원본의
`S1/S1.pkl`부터 `S15/S15.pkl`까지 들어 있는 상위 폴더를 지정한다.
현재 작업 공간에서는 `../data/PPG_FieldStudy`를 사용한다. 별도로 배포할 때는 아래 경로만 변경하면 된다.

```bash
DATA_DIR=../data/PPG_FieldStudy

# 세 피험자로 한 폴드의 학습과 평가 확인
python scripts/training/train_dalia_loso.py --data-dir "$DATA_DIR" \
  --subjects 6,8,12 --test-subjects 6 --epochs 1 --device cpu --run-name smoke

# 15명 전체 LOSO 학습
python scripts/training/train_dalia_loso.py --data-dir "$DATA_DIR" \
  --subjects 1-15 --epochs 500 --batch-size 256 --num-experts 3 --top-k 2 \
  --seq-len 1 --post-process-mode clip --run-name PulseMoE
```

검증 MAE가 가장 낮은 에폭의 가중치를 저장한 뒤 제외한 피험자로 평가한다.
`outputs/PulseMoE/`에 설정(`config.json`)과 전체 지표(`aggregate_metrics.json`)를 기록한다.
피험자별 폴더에는 `best_model.pt`, `history.json`, `metrics.json`, `predictions.csv`가 생성된다.
`mean_raw_mae`는 후처리 전 Avg이고 `mean_post_mae`는 후처리 후 Avg다.

### 후처리와 라우팅 분석

```bash
python scripts/evaluation/post_process_predictions.py outputs/PulseMoE \
  --output-json outputs/PulseMoE/post_metrics.json
python scripts/analysis/export_top2_routing.py outputs/PulseMoE --data-dir "$DATA_DIR"
```

후처리 스크립트는 예측 CSV에서 Clip 전후의 지표를 계산한다.
피험자마다 첫 10개 예측은 그대로 두고 이후에는 직전 10개 보정값의 평균을 기준으로 현재 예측을 ±10% 범위로 제한한다.
라우팅 스크립트는 체크포인트의 예측이 저장된 값과 일치하는지 확인한 뒤 각 `predictions.csv`에
전문가 번호(0부터 시작), 순위별 가중치, 전체 게이트 값을 추가하고 `routing_eval_metrics.json`을 저장한다.

## 실험 설정

논문의 4개 그룹 분할에 따라 세 그룹을 훈련에 사용한다. 남은 그룹에서 한 명을 테스트하고 나머지 피험자로 검증한다.
논문에 그룹별 번호가 없어 기존 Modified PULSE 재현 코드의 S1–S4, S5–S8, S9–S12, S13–S15 구성을 사용했다.
각 폴드의 `split.json`에 분할과 정규화 통계를 저장한다.

Adam의 학습률은 0.0005, 배치 크기는 256이다. 최대 500 에폭 동안 학습하며 검증 MAE가 150 에폭 연속 개선되지 않으면 중단한다.
위 결과 표는 논문에 보고된 수치다.

## 사사

본 연구는 과학기술정보통신부 및 정보통신기획평가원의 AI최고급신진연구자지원(AI스타펠로우십지원) 사업의 지원을 받아 수행된 연구 결과임 (IITP-2026-25615817)

## 라이선스

[MIT 라이선스](LICENSE)를 따른다. 저작권자는 건국대학교 Efficient & Versatile AI Lab의 정수흠이다.
